#!/usr/bin/env python3
"""Measure both Flash Next recipes through the karspark text alias."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
from tempfile import NamedTemporaryFile
from threading import Barrier, Event
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from cases import (CODE_CASE, SCHEMA_CASE, SHORT_CASES, SPEED_CASES, TOOL_ARGS, TOOL_CASE, TOOL_NAME,
                   TOOL_RESULT, matches_json, retrieval_case, score)


TEMPERATURES = (0.0, 1.0)
SEED = 42
FORMAT_VERSION = 1
HERE = Path(__file__).resolve().parent
METRICS = ("ttft_s", "first_visible_s", "wall_s", "decode_tok_s", "wall_tok_s", "completion_tokens")


class NoRedirects(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class BenchError(Exception):
    pass


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def write_json(path: Path, data: dict, key: str = "") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)
    if key:
        payload = payload.replace(key, "[redacted]")
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as tmp:
        temporary = Path(tmp.name)
        try:
            tmp.write(payload + "\n")
            tmp.flush()
            os.fsync(tmp.fileno())
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def describe_error(error: Exception) -> str:
    if isinstance(error, HTTPError):
        error.close()
        return f"HTTP {error.code}"
    if isinstance(error, URLError):
        return type(error.reason).__name__
    return type(error).__name__


class Core:
    def __init__(self, base: str, key: str, timeout: int):
        parsed = urlsplit(base)
        if (parsed.scheme not in ("http", "https") or not parsed.hostname or parsed.username is not None
                or parsed.path not in ("", "/") or parsed.query or parsed.fragment):
            raise BenchError("KARSPARK_BASE must be the karspark-core origin without credentials or a path")
        self.base = base.rstrip("/")
        self.key = key
        self.timeout = timeout

    def open(self, path: str, body: dict | None = None):
        data = None if body is None else json.dumps(body, ensure_ascii=False).encode()
        request = Request(self.base + path, data=data, headers={"Content-Type": "application/json"})
        request.add_unredirected_header("Authorization", f"Bearer {self.key}")
        return build_opener(NoRedirects).open(request, timeout=self.timeout if body is not None else 15)

    def preflight(self, recipe: str) -> dict:
        try:
            with self.open("/v1/status") as raw:
                status = json.load(raw)
        except (OSError, ValueError) as error:
            raise BenchError(f"Could not read karspark-core status ({describe_error(error)})") from error
        mode = status.get("mode") or {}
        engine = next((e for e in status.get("engines", []) if e["recipe"] == recipe), {})
        if (mode.get("current") != "text" or mode.get("switching") or mode.get("pending")
                or engine.get("state") != "ready" or mode.get("text_model") not in engine.get("models", [])):
            raise BenchError(f"Expected {recipe} to be ready in the active text mode")
        if status.get("running_jobs") or status.get("text_streams") or status.get("queued", {}).get("total"):
            raise BenchError("Other work is active or queued in karspark-core")
        resources = status.get("resources") or {}
        return {"mode": mode["current"], "text_model": mode["text_model"], "ready_since": engine.get("since"),
                "load_s": engine.get("load_s"), "resources": resources}

    def stream(self, body: dict, first_output: Event | None = None, gate: Barrier | None = None) -> dict:
        if gate is not None:
            gate.wait()
        started = time.perf_counter()
        first = first_visible = last = None
        content, reasoning, calls = [], [], {}
        usage, finish_reason, error = {}, None, None
        done = False
        try:
            with self.open("/v1/chat/completions", body) as response:
                for line in response:
                    now = time.perf_counter()
                    if now - started > self.timeout:
                        error = "stream deadline exceeded"
                        break
                    if not line.startswith(b"data:"):
                        continue
                    data = line[5:].strip()
                    if data == b"[DONE]":
                        done = True
                        continue
                    event = json.loads(data)
                    if event.get("error"):
                        # Keep the code/type, never an error body that could echo request secrets.
                        details = event["error"]
                        error = {"kind": "SSE error", "code": details.get("code"), "type": details.get("type")}
                        break
                    if event.get("usage"):
                        usage.update(event["usage"])
                    for choice in event.get("choices", []):
                        finish_reason = choice.get("finish_reason") or finish_reason
                        delta = choice.get("delta") or {}
                        text = delta.get("content") or ""
                        think = delta.get("reasoning_content") or delta.get("reasoning") or ""
                        tools = delta.get("tool_calls") or []
                        content.append(text)
                        reasoning.append(think)
                        for chunk in tools:
                            merge_tool_call(calls, chunk)
                        if text and first_visible is None:
                            first_visible = now
                        if text or think or tools:
                            last = now
                            if first is None:
                                first = now
                                if first_output is not None:
                                    first_output.set()
        except (OSError, ValueError, TypeError, AttributeError, KeyError) as exc:
            error = describe_error(exc)
        finally:
            if first_output is not None:
                first_output.set()
        ended = time.perf_counter()
        if error is None and (not done or not finish_reason or first is None):
            error = "incomplete stream"
        tokens = usage.get("completion_tokens")
        return {
            "started": started, "first": first, "last": last, "ended": ended,
            "metrics": {
                "ttft_s": first - started if first is not None else None,
                "first_visible_s": first_visible - started if first_visible is not None else None,
                "wall_s": ended - started,
                "decode_tok_s": ((tokens - 1) / (last - first)
                                 if not error and tokens and tokens > 1 and first < last else None),
                "wall_tok_s": tokens / (ended - started) if tokens is not None and not error else None,
                "completion_tokens": tokens,
            },
            "error": error, "finish_reason": finish_reason, "usage": usage, "content": "".join(content),
            "reasoning": "".join(reasoning), "tool_calls": [calls[i] for i in sorted(calls)],
        }


def merge_tool_call(calls: dict, chunk: dict) -> None:
    call = calls.setdefault(chunk["index"], {"id": "", "type": "function",
                                              "function": {"name": "", "arguments": ""}})
    call["id"] += chunk.get("id") or ""
    function = chunk.get("function") or {}
    for field in ("name", "arguments"):
        call["function"][field] += function.get(field) or ""


def request_for(case, temperature: float, tag: str = "") -> dict:
    content = f"Benchmark request {tag}.\n{case.prompt}" if tag else case.prompt
    return {"model": "text", "messages": [{"role": "user", "content": content}], "stream": True,
            "stream_options": {"include_usage": True}, "temperature": temperature, "top_p": 1.0, "top_k": -1,
            "seed": SEED, "max_tokens": case.max_tokens,
            "chat_template_kwargs": {"enable_thinking": case.thinking}, **case.extra}


def run_case(client: Core, case, temperature: float, tag: str = "", **options) -> dict:
    body = request_for(case, temperature, tag)
    response = client.stream(body, **options)
    digest = hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    return {"case": case.name, "body_sha256": digest, "result": response, "checks": score(case, response)}


def run_tool(client: Core) -> dict:
    body = request_for(TOOL_CASE, 0.0)
    first = client.stream(body)
    calls = first["tool_calls"]
    valid_call = bool(not first["error"] and first["finish_reason"] == "tool_calls"
                      and len(calls) == 1 and calls[0]["id"] and calls[0]["function"]["name"] == TOOL_NAME
                      and matches_json(calls[0]["function"]["arguments"], TOOL_ARGS))
    second = None
    if valid_call:
        body["messages"] += [
            {"role": "assistant", "content": first["content"] or None, "tool_calls": calls},
            {"role": "tool", "tool_call_id": calls[0]["id"], "content": json.dumps(TOOL_RESULT)},
        ]
        second = client.stream(body)
    return {"case": TOOL_CASE.name, "turns": [first] if second is None else [first, second],
            "checks": {"tool_arguments": valid_call, "final_answer": bool(
                second and not second["error"] and second["finish_reason"] == "stop"
                and not second["tool_calls"] and second["content"].strip() == "PK-239")}}


def run_mixed(client: Core, long_case) -> dict:
    first_output = Event()
    with ThreadPoolExecutor(max_workers=4) as workers:
        long_call = workers.submit(run_case, client, long_case, 0.0, first_output=first_output)
        first_output.wait()
        short_calls = [workers.submit(run_case, client, case, 0.0) for case in SHORT_CASES]
        long_result = long_call.result()
        short_results = [call.result() for call in short_calls]
    long_stream = long_result["result"]
    overlapped = sum(1 for r in short_results if r["result"]["first"] is not None and long_stream["first"] is not None
                     and long_stream["first"] <= r["result"]["first"] < long_stream["last"])
    return {"case": "mixed_context", "long": long_result, "short": short_results,
            "checks": {"long_and_short_decode_overlap": overlapped > 0,
                       "long_answer": long_result["checks"]["answer"],
                       **{r["case"]: r["checks"]["answer"] for r in short_results}},
            "overlapping_short_streams": overlapped}


def run_speed(client: Core, trial: int, temperature: float, concurrency: int) -> dict:
    requests, waves = [], []
    for i in range(0, len(SPEED_CASES), concurrency):
        batch = SPEED_CASES[i:i + concurrency]
        gate = Barrier(len(batch))
        tag = f"{trial}-{temperature:g}-{concurrency}-{i}"
        with ThreadPoolExecutor(max_workers=len(batch)) as workers:
            futures = [workers.submit(run_case, client, case, temperature, tag, gate=gate) for case in batch]
            records = [future.result() for future in futures]
        requests.extend(records)
        streams = [r["result"] for r in records]
        span = max(s["ended"] for s in streams) - min(s["started"] for s in streams)
        complete = all(not s["error"] and s["metrics"]["completion_tokens"] is not None for s in streams)
        decode_span = max(s["last"] for s in streams) - min(s["first"] for s in streams) if complete else 0
        total = sum(s["metrics"]["completion_tokens"] for s in streams) if complete else None
        waves.append({"wall_s": span, "wall_tok_s": total / span if total is not None else None,
                      "decode_tok_s": (total - len(streams)) / decode_span if decode_span > 0 else None})
    return {"run": trial, "temperature": temperature, "concurrency": concurrency,
            "requests": requests, "waves": waves}


def median(values) -> float | None:
    numbers = [value for value in values if value is not None]
    return statistics.median(numbers) if numbers else None


def summarize(output: dict) -> dict:
    speed, quality = {}, {}
    for temperature in TEMPERATURES:
        for concurrency in (1, 4):
            cells = [c for c in output["speed"] if (c["temperature"], c["concurrency"]) == (temperature, concurrency)]
            if not cells:
                continue
            rows = [record for cell in cells for record in cell["requests"]]
            streams = [row["result"] for row in rows]
            speed[f"t{temperature:g}_c{concurrency}"] = {
                "requests": len(streams), "stream_errors": sum(bool(s["error"]) for s in streams),
                "missing_usage": sum(s["metrics"]["completion_tokens"] is None for s in streams),
                "length_limited": sum(s["finish_reason"] == "length" for s in streams),
                "per_request_median": {metric: median(s["metrics"][metric] for s in streams if not s["error"])
                                       for metric in METRICS},
                "batch_wall_tok_s_median": median(wave["wall_tok_s"] for c in cells for wave in c["waves"]),
                "batch_decode_tok_s_median": median(wave["decode_tok_s"] for c in cells for wave in c["waves"]),
                "by_prompt_decode_tok_s_median": {
                    case.name: median(row["result"]["metrics"]["decode_tok_s"] for row in rows if row["case"] == case.name)
                    for case in SPEED_CASES
                },
            }
    for trial in output["quality"]:
        for row in trial["cases"]:
            for name, ok in row["checks"].items():
                counts = quality.setdefault(f"{row['case']}.{name}", {"passed": 0, "total": 0})
                counts["passed"] += ok
                counts["total"] += 1
    long_context = {}
    for name in ("long_retrieval", "mixed_context"):
        rows = [r for t in output["quality"] for r in t["cases"] if r["case"] == name]
        streams = [r["long"]["result"] if name == "mixed_context" else r["result"] for r in rows]
        if streams:
            long_context[name] = {"ttft_s_median": median(s["metrics"]["ttft_s"] for s in streams if not s["error"]),
                                  "prompt_tokens_median": median(s["usage"].get("prompt_tokens") for s in streams),
                                  "wall_s_median": median(s["metrics"]["wall_s"] for s in streams if not s["error"])}
    return {"speed": speed, "quality": quality, "long_context": long_context}


def run(args) -> int:
    key = os.environ.get("KARSPARK_API_KEY")
    if not key:
        raise BenchError("Set KARSPARK_API_KEY to an authorized karspark key")
    if args.out.exists():
        raise BenchError("The result file already exists. Choose a new --out path")
    client = Core(args.base, key, args.timeout)
    signature = {name: hashlib.sha256((HERE / name).read_bytes()).hexdigest()
                 for name in ("bakeoff.py", "cases.py")}
    output = {"version": FORMAT_VERSION, "recipe": args.recipe, "started_at": utcnow(),
              "settings": {"files_sha256": signature, "model": "text", "runs": args.runs, "seed": SEED,
                           "temperatures": TEMPERATURES, "long_records": args.long_records,
                           "timeout_s": args.timeout},
              "status": [], "speed": [], "quality": [], "complete": False, "error": None}

    def save():
        output["summary"] = summarize(output)
        write_json(args.out, output, key)

    try:
        save()
        output["status"].append(client.preflight(args.recipe))
        warmup = run_case(client, SHORT_CASES[0], 0.0)
        output["warmup"] = warmup
        if warmup["result"]["error"]:
            raise BenchError("Warm-up request failed; see the result JSON")
        for trial in range(1, args.runs + 1):
            order = [(t, c) for t in TEMPERATURES for c in (1, 4)]
            if trial % 2 == 0:
                order.reverse()
            for temperature, concurrency in order:
                output["status"].append(client.preflight(args.recipe))
                output["speed"].append(run_speed(client, trial, temperature, concurrency))
                save()
            cases = []
            output["quality"].append({"run": trial, "cases": cases})
            for case in (SCHEMA_CASE, CODE_CASE, retrieval_case(args.long_records, f"{trial}-long", False)):
                output["status"].append(client.preflight(args.recipe))
                cases.append(run_case(client, case, 0.0))
                save()
            output["status"].append(client.preflight(args.recipe))
            cases.append(run_tool(client))
            save()
            output["status"].append(client.preflight(args.recipe))
            cases.append(run_mixed(client, retrieval_case(args.long_records, f"{trial}-mixed", True)))
            save()
        output["status"].append(client.preflight(args.recipe))
        output["complete"] = True
    except BenchError as exc:
        output["error"] = str(exc)
    finally:
        output["ended_at"] = utcnow()
        save()

    summary = output["summary"]
    incomplete_speed = any(row["stream_errors"] or row["missing_usage"] for row in summary["speed"].values())
    print(f"{args.recipe}: {'complete' if output['complete'] else 'incomplete'}; results in {args.out}")
    if output["error"]:
        print(output["error"], file=sys.stderr)
    if incomplete_speed:
        print("One or more speed requests failed or lacked token usage", file=sys.stderr)
    return int(not output["complete"] or incomplete_speed)


def compare(args) -> int:
    baseline, candidate = read_json(args.baseline), read_json(args.candidate)
    if baseline["version"] != candidate["version"] or baseline["settings"] != candidate["settings"]:
        raise BenchError("Results must use the same harness revision and settings")
    if baseline["recipe"] == candidate["recipe"]:
        raise BenchError("Baseline and candidate must identify different recipes")
    comparison = {"baseline": baseline["recipe"], "candidate": candidate["recipe"],
                  "complete": baseline["complete"] and candidate["complete"],
                  "speed": {}, "quality": {}, "long_context": {}}
    old, new = baseline["summary"], candidate["summary"]
    for cell in sorted(old["speed"].keys() & new["speed"].keys()):
        comparison["speed"][cell] = {}
        for metric in (*METRICS, "batch_wall_tok_s", "batch_decode_tok_s"):
            if metric.startswith("batch_"):
                before, after = (s["speed"][cell][f"{metric}_median"] for s in (old, new))
            else:
                before, after = (s["speed"][cell]["per_request_median"][metric] for s in (old, new))
            change = 100 * (after / before - 1) if before and after is not None else None
            comparison["speed"][cell][metric] = {"baseline": before, "candidate": after, "change_pct": change}
        for count in ("requests", "stream_errors", "missing_usage", "length_limited"):
            comparison["speed"][cell][count] = {"baseline": old["speed"][cell][count], "candidate": new["speed"][cell][count]}
    for name in sorted(old["quality"].keys() | new["quality"].keys()):
        comparison["quality"][name] = {"baseline": old["quality"].get(name), "candidate": new["quality"].get(name)}
    for name in sorted(old["long_context"].keys() | new["long_context"].keys()):
        comparison["long_context"][name] = {"baseline": old["long_context"].get(name),
                                             "candidate": new["long_context"].get(name)}
    if args.out:
        if args.out.exists():
            raise BenchError("The comparison file already exists. Choose a new --out path")
        write_json(args.out, comparison)
    print(json.dumps(comparison, indent=2, sort_keys=True))
    return int(not comparison["complete"])


def integer_between(low, high):
    def parse(raw):
        value = int(raw)
        if not low <= value <= high:
            raise argparse.ArgumentTypeError(f"expected an integer from {low} to {high}")
        return value
    return parse


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    bench = commands.add_parser("run", help="benchmark the expected recipe through the text alias")
    bench.add_argument("--recipe", required=True)
    bench.add_argument("--out", type=Path, required=True)
    bench.add_argument("--base", default=os.environ.get("KARSPARK_BASE", "http://127.0.0.1:8080"))
    bench.add_argument("--runs", type=integer_between(1, 20), default=2)
    bench.add_argument("--long-records", type=integer_between(128, 4000), default=2200)
    bench.add_argument("--timeout", type=integer_between(10, 1800), default=300)
    diff = commands.add_parser("compare", help="compare two result JSON files")
    diff.add_argument("baseline", type=Path)
    diff.add_argument("candidate", type=Path)
    diff.add_argument("--out", type=Path)
    args = parser.parse_args()
    try:
        return run(args) if args.command == "run" else compare(args)
    except BenchError as exc:
        print(str(exc), file=sys.stderr)
    except (OSError, ValueError, KeyError) as exc:
        print(f"Benchmark failed ({describe_error(exc)})", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
