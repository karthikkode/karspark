#!/usr/bin/env python3
"""Collect matched xhigh coding responses, then grade locally in an offline container."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import selectors
import statistics
import subprocess
import sys
import tempfile
import time
from uuid import uuid4

from bakeoff import BenchError, Core, describe_error, integer_between, read_json, utcnow, write_json
from coding_cases import CASES


ROOT = Path(__file__).resolve().parent
CASE_BY_ID = {case.id: case for case in CASES}
GRADE_IMAGE = "sha256:392307d22300de8b5986851a12d9176dfc0fc073e65bf6523ebd7dcbeb23564e"
DOCKER = ("docker", "--host", "unix:///var/run/docker.sock")
SUBSTANTIAL_TOKENS = 512
SETTINGS = {"model": "text", "stream": True, "stream_options": {"include_usage": True},
            "reasoning_effort": "xhigh", "chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": "xhigh"},
            "temperature": 0.7, "top_p": 0.9, "top_k": 20, "seed": 42, "trace": False}
INSTRUCTION = "Return one fenced Python code block containing the complete implementation. Use the Python standard library only."

# The worker receives inputs only. Test expectations and scoring live in the host process.
GRADER = r'''
import contextlib
import json
import os
import sys

payload = json.load(sys.stdin)
namespace = {"__name__": "submission"}
outcomes = []
try:
    with open(os.devnull, "w") as muted, contextlib.redirect_stdout(muted), contextlib.redirect_stderr(muted):
        exec(compile(payload["source"], "submission.py", "exec"), namespace)
        implementation = namespace[payload["function"]]
        for args in payload["inputs"]:
            before = json.dumps(args, sort_keys=True)
            try:
                outcome = {"value": implementation(*args)}
                encoded = json.dumps(outcome, allow_nan=False)
                outcome = json.loads(encoded) if len(encoded) < 16000 else {"error": "OversizeReturn"}
            except BaseException as exc:
                outcome = {"error": type(exc).__name__}
            outcomes.append({"outcome": outcome, "unchanged": json.dumps(args, sort_keys=True) == before})
except BaseException as exc:
    print(json.dumps({"submission_error": type(exc).__name__}))
else:
    print(json.dumps({"outcomes": outcomes}, allow_nan=False))
'''


def canonical(data) -> str:
    return json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def suite_hashes() -> dict:
    return {name: sha256((ROOT / name).read_bytes()).hexdigest()
            for name in ("coding.py", "coding_cases.py", "bakeoff.py", "cases.py")}


def fresh_path(path: Path) -> None:
    if path.exists() or path.is_symlink():
        raise BenchError("Choose a fresh output path")


class CodingCore(Core):
    request_id = None

    def open(self, path, body=None):
        response = super().open(path, body)
        if body is not None:
            self.request_id = response.headers.get("X-Request-ID")
        return response

    def current(self, recipe: str, ready_since) -> dict:
        # New media requests may queue during a short text-mode run.
        with self.open("/v1/status") as response:
            status = json.load(response)
        mode = status.get("mode") or {}
        engine = next((row for row in status.get("engines", []) if row.get("recipe") == recipe), {})
        if (mode.get("current") != "text" or mode.get("switching") or mode.get("pending")
                or engine.get("state") != "ready" or mode.get("text_model") not in engine.get("models", [])
                or engine.get("since") != ready_since):
            raise BenchError("The recipe or text mode changed during the benchmark")
        if status.get("running_jobs") or status.get("text_streams"):
            raise BenchError("Another request is running in karspark-core")
        queues = (status.get("queued") or {}).get("by_engine_priority") or {}
        if any(n for label, n in queues.items() if label.partition("/")[0] == recipe):
            raise BenchError("Another text request is queued in karspark-core")
        return {"ready_since": ready_since, "resources": status.get("resources") or {}}


def body_for(case, max_tokens: int) -> dict:
    return {**SETTINGS, "max_tokens": max_tokens, "messages": [
        {"role": "system", "content": INSTRUCTION}, {"role": "user", "content": case.prompt}
    ]}


def collect(args) -> int:
    key = os.environ.get("KARSPARK_API_KEY")
    if not key:
        raise BenchError("Set KARSPARK_API_KEY to an authorized gateway key")
    fresh_path(args.out)
    client = CodingCore(args.base, key, args.timeout)
    output = {"version": 1, "recipe": args.recipe, "started_at": utcnow(), "settings": SETTINGS,
              "max_tokens": args.max_tokens, "timeout_s": args.timeout, "source_hashes": suite_hashes(),
              "rows": [], "complete": False, "error": None}
    try:
        output["engine"] = client.preflight(args.recipe)
        for case in CASES:
            ready = client.current(args.recipe, output["engine"]["ready_since"])
            body = body_for(case, args.max_tokens)
            client.request_id = None
            started_unix = time.time()
            result = client.stream(body)
            ended_unix = time.time()
            row = {"case": case.id, "body_sha256": sha256(canonical(body).encode()).hexdigest(),
                   "started_unix": started_unix, "ended_unix": ended_unix, "request_id": client.request_id,
                   "status_before": ready, "result": result}
            output["rows"].append(row)
            write_json(args.out, output, key)
            metrics = result["metrics"]
            print(f"{args.recipe} {case.id} {result['finish_reason'] or 'error'} "
                  f"{metrics['completion_tokens']} output tokens in {metrics['wall_s']:.2f} s", flush=True)
        client.current(args.recipe, output["engine"]["ready_since"])
        output["complete"] = True
    except (BenchError, OSError, ValueError, KeyboardInterrupt) as exc:
        output["error"] = str(exc) if isinstance(exc, BenchError) else describe_error(exc)
    finally:
        output["ended_at"] = utcnow()
        write_json(args.out, output, key)
    if output["error"]:
        print(output["error"], file=sys.stderr)
    return int(not output["complete"] or any(r["result"]["error"] for r in output["rows"]))


def code_only(text: str) -> str:
    fence = re.fullmatch(r"\s*```(?:python|py)?[ \t]*\r?\n(.+?)\r?\n```\s*", text, flags=re.S | re.I)
    return fence[1] if fence else text.strip()


def grade_in_container(image: str, payload: dict, timeout: int) -> dict:
    name = "karspark-code-grade-" + uuid4().hex
    cmd = (*DOCKER, "run", "--rm", "--pull", "never", "--name", name, "--network", "none", "--ipc", "none",
           "--read-only", "--cap-drop", "ALL", "--security-opt", "no-new-privileges", "--user", "65534:65534",
           "--pids-limit", "20", "--memory", "128m", "--memory-swap", "128m", "--cpus", "1", "--log-driver", "none",
           "--entrypoint", "python3", "-i", image, "-I", "-B", "-c", GRADER)
    with tempfile.TemporaryFile() as input_file:
        input_file.write(canonical(payload).encode())
        input_file.seek(0)
        with subprocess.Popen(cmd, stdin=input_file, stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as process:
            assert process.stdout is not None
            deadline = time.monotonic() + timeout
            captured = bytearray()
            try:
                with selectors.DefaultSelector() as selector:
                    selector.register(process.stdout, selectors.EVENT_READ)
                    while selector.select(max(0, deadline - time.monotonic())):
                        chunk = os.read(process.stdout.fileno(), 16384)
                        if not chunk:
                            break
                        captured.extend(chunk)
                        if len(captured) > 128 * 1024:
                            raise BenchError("Grader exceeded its output limit")
                        if time.monotonic() >= deadline:
                            raise BenchError("Grader timed out")
                    else:
                        raise BenchError("Grader timed out")
                if process.wait(timeout=max(0.1, deadline - time.monotonic())):
                    raise BenchError("Grader container or generated code exited unsuccessfully")
            except (BenchError, subprocess.TimeoutExpired, KeyboardInterrupt):
                process.kill()
                subprocess.run((*DOCKER, "rm", "-f", name), stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL, timeout=10, check=False)
                raise
    try:
        return json.loads(captured)
    except (UnicodeError, ValueError) as exc:
        raise BenchError("Grader output was invalid") from exc


def score(case, outcome: dict) -> dict:
    outputs = outcome.get("outcomes") or []
    if len(outputs) != len(case.tests):
        return {"passed": 0, "total": len(case.tests), "error": outcome.get("submission_error", "incomplete results")}
    tests = [{"name": test["name"], "pass": got.get("unchanged") is True
              and canonical(got.get("outcome")) == canonical(test["expect"]), "result": got}
             for test, got in zip(case.tests, outputs)]
    return {"passed": sum(test["pass"] for test in tests), "total": len(tests), "tests": tests}


def grade(args) -> int:
    fresh_path(args.out)
    output = read_json(args.input)
    if output["source_hashes"] != suite_hashes():
        raise BenchError("Use the same harness revision that produced the input")
    inspect = subprocess.run((*DOCKER, "image", "inspect", GRADE_IMAGE), timeout=15,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
    if inspect.returncode:
        raise BenchError("The pinned Python grader image is unavailable in local Docker")
    for row in output["rows"]:
        case = CASE_BY_ID[row["case"]]
        result = row["result"]
        if result["error"]:
            row["grade"] = {"passed": 0, "total": len(case.tests), "error": "generation failed"}
            continue
        payload = {"source": code_only(result["content"]), "function": case.function,
                   "inputs": [test["args"] for test in case.tests]}
        try:
            row["grade"] = score(case, grade_in_container(GRADE_IMAGE, payload, args.timeout))
        except (BenchError, subprocess.TimeoutExpired, ValueError, TypeError, AttributeError) as exc:
            row["grade"] = {"passed": 0, "total": len(case.tests),
                            "error": str(exc) if isinstance(exc, BenchError) else type(exc).__name__}
    output["grade_image"] = GRADE_IMAGE
    write_json(args.out, output)
    print(canonical({r["case"]: [r["grade"]["passed"], r["grade"]["total"]] for r in output["rows"]}))
    return 0


def stats(rows: list[dict]) -> dict:
    data = {}
    for metric in ("decode_tok_s", "wall_tok_s", "ttft_s", "first_visible_s", "wall_s"):
        values = [r["result"]["metrics"].get(metric) for r in rows if not r["result"]["error"]]
        values = [n for n in values if n is not None]
        data[metric] = {"min": min(values), "median": statistics.median(values), "max": max(values),
                        "at_least_100": sum(n >= 100 for n in values) if metric.endswith("tok_s") else None,
                        "measured": len(values)} if values else None
    return data


def timing_slices(rows: list[dict]) -> dict:
    substantial = [r for r in rows if (r["result"]["metrics"]["completion_tokens"] or 0) >= SUBSTANTIAL_TOKENS]
    return {"all": stats(rows), "substantial": stats(substantial), "substantial_output_tokens_min": SUBSTANTIAL_TOKENS}


def compare(args) -> int:
    fresh_path(args.out)
    before, after = read_json(args.baseline), read_json(args.candidate)
    keys = ("version", "source_hashes", "settings", "max_tokens", "timeout_s", "grade_image")
    if any(before.get(key) != after.get(key) for key in keys) or before["recipe"] == after["recipe"]:
        raise BenchError("Compare distinct recipes with the same suite, sampling settings, and grader")
    old = {r["case"]: r for r in before["rows"]}
    new = {r["case"]: r for r in after["rows"]}
    cases = []
    for case in CASES:
        prior, trial = old.get(case.id), new.get(case.id)
        if prior and trial and prior["body_sha256"] != trial["body_sha256"]:
            raise BenchError("Request bodies differ for a matched task")
        fields = {}
        for label, row in (("baseline", prior), ("candidate", trial)):
            result = row["result"] if row else None
            fields[label] = ({"timing": result["metrics"], "usage": result["usage"],
                              "finish_reason": result["finish_reason"], "error": result["error"],
                              "grade": row.get("grade")} if result else None)
        cases.append({"case": case.id, **fields})
    report = {"baseline": before["recipe"], "candidate": after["recipe"], "settings": before["settings"],
              "complete": before["complete"] and after["complete"], "cases": cases,
              "baseline_stats": timing_slices(before["rows"]), "candidate_stats": timing_slices(after["rows"])}
    write_json(args.out, report)
    return int(not report["complete"])


def self_check() -> int:
    for case in CASES:
        body = body_for(case, 4096)
        assert body["reasoning_effort"] == "xhigh" and body["chat_template_kwargs"]["enable_thinking"]
        values = [{"outcome": test["expect"], "unchanged": True} for test in case.tests]
        assert score(case, {"outcomes": values})["passed"] == len(case.tests)
        values[0]["unchanged"] = False
        assert score(case, {"outcomes": values})["passed"] == len(case.tests) - 1
    assert code_only("```python\nprint(1)\n```") == "print(1)"
    print("Offline prompt, output extraction and grading checks passed")
    return 0


def main(argv) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run")
    run.add_argument("--recipe", required=True)
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--base", default=os.environ.get("KARSPARK_BASE", "http://127.0.0.1:8080"))
    run.add_argument("--max-tokens", type=integer_between(512, 16384), default=6144)
    run.add_argument("--timeout", type=integer_between(10, 600), default=240)
    grading = commands.add_parser("grade")
    grading.add_argument("input", type=Path)
    grading.add_argument("--out", type=Path, required=True)
    grading.add_argument("--timeout", type=integer_between(5, 60), default=20)
    compare_parser = commands.add_parser("compare")
    compare_parser.add_argument("baseline", type=Path)
    compare_parser.add_argument("candidate", type=Path)
    compare_parser.add_argument("--out", type=Path, required=True)
    commands.add_parser("self-check")
    args = parser.parse_args(argv)
    try:
        if args.command == "self-check":
            return self_check()
        return {"run": collect, "grade": grade, "compare": compare}[args.command](args)
    except (BenchError, OSError, ValueError, KeyError, subprocess.TimeoutExpired) as exc:
        print(str(exc) if isinstance(exc, BenchError) else describe_error(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
