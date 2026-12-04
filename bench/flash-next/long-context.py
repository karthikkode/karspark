#!/usr/bin/env python3
"""Measure long-context waves through karspark-core."""

from __future__ import annotations

import argparse
import ast
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from hashlib import sha256
import json
import os
from pathlib import Path
from random import Random
import re
import sys
from threading import Barrier
import time
from urllib.error import HTTPError
from urllib.parse import urlencode

from bakeoff import BenchError, describe_error, integer_between, median, read_json, utcnow, write_json
from cases import retrieval_case
from coding import CodingCore, SETTINGS, canonical, fresh_path
from long_context_policy import SYSTEM as POLICY_SYSTEM, check_policy, policy_fixture


HERE = Path(__file__).resolve().parent
SOURCES = ("long-context.py", "long_context_policy.py", "bakeoff.py", "cases.py", "coding.py", "coding_cases.py")
CONTEXT_LIMIT = 262_144
TARGETS = (131_072, 235_930)
DEFAULT_CELLS = ((131_072, 1), (235_930, 1))
FIXTURE_DENSITY = 49.65
FIXTURE_OVERHEAD = 180
CHAT_ROUTE = "/v1/chat/completions"
EXACT_ROUTE = "/v1/completions"
SYSTEM = "Return one JSON object with keys approval and python, with no other text."
TASK = """Retrieve the approval value for Record {record:06d}. Put it in the JSON `approval` field.
The `python` field must contain a small Python function named matches_approval, accepting one parameter
named candidate and returning whether it equals the retrieved approval value. Embed the value as a
string literal in the equality expression. Keep the function short, and do not use Markdown fences."""
PROBE_SYSTEM = "Return one JSON object with keys early and late, with no other text."
PROBE_TASK = ("Find the two exact lookup keys in the archive. Copy the approval on the same line as {early} "
              "into `early` and the approval on the same line as {late} into `late`. "
              "Return only the two-field JSON object.")
PROBE_SETTINGS = {"reasoning_effort": "none", "chat_template_kwargs": {"enable_thinking": False}, "temperature": 0}


class LongCore(CodingCore):
    def open(self, path, body=None):
        try:
            return super().open(path, body)
        except HTTPError as error:
            if body is not None:
                self.request_id = error.headers.get("X-Request-ID")
            raise


def sources() -> dict:
    return {name: sha256((HERE / name).read_bytes()).hexdigest() for name in SOURCES}


def build_input(target: int, level: int, trial: int, client: int, tag: str, cap: int, kind: str,
                density: float = FIXTURE_DENSITY, preceding: dict | None = None) -> tuple[dict, str | dict, dict]:
    # The earlier 2,200-record fixture measured 109,293 input tokens. Stagger
    # neighboring client lengths by about 100 tokens to aid telemetry matching.
    count = round((target - FIXTURE_OVERHEAD) / density) + 2 * client - (level - 1)
    probe = kind == "capacity_probe"
    batch = f"{tag}-{target}-{level}-{trial}-{client}" + ("-probe" if probe else "")
    fixture = retrieval_case(count, batch, False)
    archive, _ = fixture.prompt.rsplit("\n", 1)
    if kind == "policy_coding":
        archive, task, approval, records = policy_fixture(archive, count, batch, trial)
        instruction = POLICY_SYSTEM
    elif probe:
        records = {"early": count // 20, "late": count - count // 20}
        approval = {key: sha256(f"{batch}:{record}".encode()).hexdigest()[10:22]
                    for key, record in records.items()}
        keys = {key: "lookup-" + sha256(f"{batch}:{key}".encode()).hexdigest()[:8] for key in records}
        for key, record in records.items():
            label = f"Record {record:06d} |"
            archive = archive.replace(label, f"{label} lookup key {keys[key]} |", 1)
        instruction, task = PROBE_SYSTEM, PROBE_TASK.format(**keys)
    else:
        record = count // 2 + (7 if kind == "warm_followup" else 0)
        records = {"approval": record}
        approval = sha256(f"{batch}:{record}".encode()).hexdigest()[10:22]
        instruction, task = SYSTEM, TASK.format(record=record)
    prompt = f"{archive}\n{task}"
    messages = [{"role": "system", "content": instruction}]
    if kind == "warm_followup":
        first_task = TASK.format(record=count // 2)
        messages.extend([
            {"role": "user", "content": f"{archive}\n{first_task}"},
            {"role": "assistant", "content": (preceding or {}).get("content", ""),
             "reasoning_content": (preceding or {}).get("reasoning", "")},
        ])
        prompt = task
    messages.append({"role": "user", "content": prompt})
    body = {**SETTINGS, "max_tokens": cap, "messages": messages}
    if probe:
        body.update(PROBE_SETTINGS)
    details = {"records": count, "lookup_records": records, "prefix_id": batch,
               "prompt_utf8_bytes": sum(len(message["content"].encode()) + len(message.get("reasoning_content", "").encode())
                                        for message in messages),
               "estimated_prompt_tokens": round(count * density + FIXTURE_OVERHEAD),
               "prefix_sha256": sha256(archive.encode()).hexdigest(),
               "request_sha256": sha256(canonical(body).encode()).hexdigest()}
    return body, approval, details


def check_answer(result: dict, approval: str | dict) -> dict:
    finished = not result["error"] and result["finish_reason"] == "stop"
    if isinstance(approval, dict):
        if "policy" in approval:
            return check_policy(result, approval)
        try:
            payload = json.loads(result["content"])
        except ValueError:
            payload = None
        return {"both_approvals": payload == approval, "finished": finished}
    checks = {"approval": False, "code_equality": False, "finished": finished}
    try:
        payload = json.loads(result["content"])
        if not isinstance(payload, dict) or payload.keys() != {"approval", "python"}:
            return checks
        checks["approval"] = payload["approval"] == approval
        module = ast.parse(payload["python"])
    except (ValueError, TypeError, RecursionError):
        return checks
    if len(module.body) != 1 or not isinstance(fn := module.body[0], ast.FunctionDef):
        return checks
    args = fn.args
    if (fn.name != "matches_approval" or len(args.args) != 1 or args.args[0].arg != "candidate"
            or args.defaults or args.vararg or args.kwarg or args.kwonlyargs or args.posonlyargs or fn.decorator_list):
        return checks
    statements = fn.body[1:] if ast.get_docstring(fn) is not None else fn.body
    if len(statements) != 1 or not isinstance(statements[0], ast.Return):
        return checks
    value = statements[0].value
    if not isinstance(value, ast.Compare) or len(value.ops) != 1 or not isinstance(value.ops[0], ast.Eq):
        return checks
    left, right = value.left, value.comparators[0]
    if isinstance(left, ast.Constant):
        left, right = right, left
    checks["code_equality"] = (isinstance(left, ast.Name) and left.id == "candidate"
                               and isinstance(right, ast.Constant) and right.value == approval)
    return checks


def cached_tokens(usage: dict) -> int | None:
    details = usage.get("prompt_tokens_details") or {}
    return details.get("cached_tokens", usage.get("cached_tokens"))


def client_request(client: CodingCore, gate: Barrier, body: dict, approval: str | dict, details: dict, index: int) -> dict:
    gate.wait()
    started_unix = time.time()
    result = client.stream(body)
    return {"client": index + 1, "request_id": client.request_id, "expected": approval,
            "started_unix": started_unix, "ended_unix": time.time(), "input": details,
            "checks": check_answer(result, approval), "result": result}


def timing_ranges(rows: list[dict]) -> dict:
    results = [r["result"] for r in rows]
    ok = [r for r in results if not r["error"] and r["usage"].get("completion_tokens") is not None]
    span = max(r["ended"] for r in results) - min(r["started"] for r in results)
    intervals = [(r["first"], r["last"]) for r in ok if r["first"] is not None and r["first"] < r["last"]]
    active = peak = 0
    points = [(t, delta) for left, right in intervals for t, delta in ((left, 1), (right, -1))]
    for _, delta in sorted(points):
        active += delta
        peak = max(peak, active)
    seen_decode = max((r for _, r in intervals), default=0) - min((l for l, _ in intervals), default=0)
    total = sum(r["usage"]["completion_tokens"] for r in ok)
    all_overlap = (max(0.0, min(r for _, r in intervals) - max(l for l, _ in intervals))
                   if len(intervals) == len(rows) else 0.0)
    return {"wall_s": span, "output_tokens_successful": total, "wall_tok_s_successful": total / span,
            "aggregate_wall_tok_s": total / span if len(ok) == len(rows) else None,
            "aggregate_decode_tok_s_estimate": ((total - len(ok)) / seen_decode
                                                  if len(intervals) == len(rows) and seen_decode > 0 else None),
            "peak_overlapping_decode_streams": peak, "all_decode_overlap_s": all_overlap,
            "clients_with_usage_and_no_error": len(ok)}


def get_audit(client: CodingCore, rows: list[dict], path: str = CHAT_ROUTE) -> str | None:
    expected = {r["request_id"]: r for r in rows if r["request_id"]}
    if not expected:
        return "no gateway request IDs"
    since = min(r["started_unix"] for r in rows) - 2
    route = "/admin/logs/requests?" + urlencode({"path": path, "since": since, "limit": 100})
    fields = ("status", "t", "queue_ms", "ttft_ms", "gen_ms", "total_ms", "tokens_in", "tokens_out")
    try:
        for attempt in range(3):
            with client.open(route) as response:
                logs = json.load(response)["data"]
            for item in logs:
                row = expected.pop(item.get("request_id"), None)
                if row is not None:
                    row["core_audit"] = {k: item.get(k) for k in fields}
            if not expected:
                return None
            if attempt < 2:
                time.sleep(0.25)
    except (OSError, ValueError, KeyError) as error:
        return describe_error(error)
    return f"missing audit entries for {len(expected)} requests"


def number_range(values) -> dict | None:
    known = [v for v in values if v is not None]
    return {"min": min(known), "median": median(known), "max": max(known), "n": len(known)} if known else None


def summarize_wave(wave: dict) -> dict:
    rows = wave["requests"]
    out = timing_ranges(rows)
    out.update({"checks_passed": sum(all(r["checks"].values()) for r in rows),
                "requested_clients": len(rows), "stream_errors": sum(bool(r["result"]["error"]) for r in rows),
                "length_stops": sum(r["result"]["finish_reason"] == "length" for r in rows),
                "prompt_tokens": number_range(r["result"]["usage"].get("prompt_tokens") for r in rows),
                "context_fraction": number_range(n / wave["context_limit_tokens"] for r in rows
                                                 if (n := r["result"]["usage"].get("prompt_tokens")) is not None),
                "cached_tokens": number_range(cached_tokens(r["result"]["usage"]) for r in rows),
                "engine_cached_tokens": number_range(r.get("engine", {}).get("cached_tokens") for r in rows),
                "cached_prompt_fraction": number_range(cached / prompt for r in rows
                                                       if (prompt := r["result"]["usage"].get("prompt_tokens"))
                                                       and (cached := cached_tokens(r["result"]["usage"])) is not None),
                "completion_tokens": number_range(r["result"]["usage"].get("completion_tokens") for r in rows),
                "core_queue_ms": number_range(r.get("core_audit", {}).get("queue_ms") for r in rows),
                "engine_decode_tok_s": number_range(r.get("engine", {}).get("decode_tok_s") for r in rows),
                "usage_in_limit": sum(prompt + completed <= wave["context_limit_tokens"] for r in rows
                                      if (prompt := r["result"]["usage"].get("prompt_tokens")) is not None
                                      and (completed := r["result"]["usage"].get("completion_tokens")) is not None)})
    out["per_request"] = {name: number_range(r["result"]["metrics"].get(name) for r in rows if not r["result"]["error"])
                          for name in ("ttft_s", "first_visible_s", "wall_s", "decode_tok_s", "wall_tok_s")}
    out["near_requested_prompt"] = sum(abs(n - wave["requested_prompt_tokens"]) <= wave["prompt_tolerance_tokens"]
                                       for r in rows if (n := r["result"]["usage"].get("prompt_tokens")) is not None)
    if wave["kind"] == "policy_coding":
        out["quality"] = {}
        for category, prefix in (("retrieval_fields", "retrieval_"), ("coding_tests", "code_test_")):
            checks = [ok for row in rows for name, ok in row["checks"].items() if name.startswith(prefix)]
            out["quality"][category] = {"passed": sum(checks), "total": len(checks)}
    return out


def run_wave(args, observer: CodingCore, target: int, level: int, trial: int, kind: str,
             preceding: dict | None = None) -> dict:
    inputs = [build_input(target, level, trial, i, args.tag, args.max_tokens, kind, args.fixture_density,
                          preceding["requests"][i]["result"] if preceding else None)
              for i in range(level)]
    gate = Barrier(level)
    with ThreadPoolExecutor(max_workers=level) as workers:
        pending = [workers.submit(client_request, LongCore(args.base, observer.key, args.timeout), gate,
                                  *fixture, i) for i, fixture in enumerate(inputs)]
        rows = [future.result() for future in pending]
    audit_error = get_audit(observer, rows)
    wave = {"requested_prompt_tokens": target, "prompt_tolerance_tokens": max(512, round(target * 0.01)),
            "context_limit_tokens": args.context_limit,
            "clients": level, "repetition": trial, "kind": kind,
            "requests": rows, "audit_error": audit_error}
    wave["summary"] = summarize_wave(wave)
    return wave


def run_exact_boundary(args, observer: LongCore, trial: int) -> dict:
    # Stay inside Qwen's ordinary vocabulary. Varied IDs avoid long runs of the
    # same token and a separate seed for each tag/repetition avoids prefix hits.
    seed = f"{args.tag}-{args.context_limit}-{trial}"
    rng = Random(seed)
    ids = [rng.randrange(1_000, 10_000) for _ in range(args.context_limit - 1)]
    body = {"model": "text", "prompt": ids, "max_tokens": 1, "temperature": 0, "seed": 42, "trace": False}
    body_hash = sha256(canonical(body).encode()).hexdigest()
    observer.request_id = None
    started_unix = time.time()
    started = time.perf_counter()
    text, usage, finish, error = "", {}, None, None
    try:
        with observer.open(EXACT_ROUTE, body) as response:
            returned = json.load(response)
        usage = returned.get("usage") or {}
        choice = returned["choices"][0]
        text, finish = choice["text"], choice["finish_reason"]
    except (OSError, ValueError, TypeError, AttributeError, KeyError, IndexError) as exc:
        error = describe_error(exc)
    ended = time.perf_counter()
    used = usage.get("prompt_tokens"), usage.get("completion_tokens"), usage.get("total_tokens")
    row = {"repetition": trial, "request_id": observer.request_id, "started_unix": started_unix,
           "ended_unix": time.time(), "prompt_id_seed": seed, "input_ids_count": len(ids),
           "request_sha256": body_hash, "wall_s": ended - started,
           "checks": {"exact_usage": used == (len(ids), 1, args.context_limit), "nonempty": bool(text),
                      "finished": not error and finish in {"stop", "length"}},
           "result": {"usage": usage, "content": text, "finish_reason": finish, "error": error}}
    row["audit_error"] = get_audit(observer, [row], EXACT_ROUTE)
    return row


def run(args) -> int:
    key = os.environ.get("KARSPARK_API_KEY")
    if not key:
        raise BenchError("Set KARSPARK_API_KEY to an authorized gateway key")
    fresh_path(args.out)
    if args.cells is not None and (args.levels is not None or args.targets is not None):
        raise BenchError("Use --cells or the --levels and --targets product")
    if args.cells is not None:
        cold_cells = args.cells
    elif args.levels is not None or args.targets is not None:
        cold_cells = tuple((target, level) for target in (args.targets or TARGETS) for level in (args.levels or (1,)))
    else:
        cold_cells = () if (args.probe_cells or args.exact_boundary) else DEFAULT_CELLS
    if not set(args.warm_cells) <= set(cold_cells):
        raise BenchError("Every warm cell needs a matching independent cold cell")
    if (args.policy_coding or args.solo_repeats != 1) and any(level == 1 for _, level in args.warm_cells):
        raise BenchError("Solo policy coding and solo repeats require independent cold prompts")
    if any(target + args.max_tokens >= args.context_limit for target, _ in (*cold_cells, *args.probe_cells)):
        raise BenchError("Each estimated prompt and its output cap must fit within --context-limit")
    observer = LongCore(args.base, key, args.timeout)
    output = {"version": 1, "recipe": args.recipe, "started_at": utcnow(), "source_hashes": sources(),
              "settings": {**SETTINGS, "cold_cells": cold_cells, "warm_cells": args.warm_cells,
                           "probe_cells": args.probe_cells, "probe_settings": PROBE_SETTINGS,
                           "context_limit_tokens": args.context_limit,
                           "fixture_tokens_per_record": args.fixture_density, "repetitions": args.runs,
                           "solo_repeats": args.solo_repeats, "policy_coding": args.policy_coding,
                           "exact_boundary": args.exact_boundary, "tag": args.tag,
                           "max_tokens": args.max_tokens, "timeout_s": args.timeout},
              "waves": [], "exact_boundary": [], "complete": False, "error": None}
    write_json(args.out, output, key)
    try:
        output["engine"] = observer.preflight(args.recipe)
        plan = []
        for target, level in cold_cells:
            repeats = args.solo_repeats if level == 1 else 1
            kind = "policy_coding" if args.policy_coding and level == 1 else "independent_cold"
            plan.extend((target, level, kind, repeats, i) for i in range(1, repeats + 1))
            if (target, level) in args.warm_cells:
                plan.append((target, level, "warm_followup", 1, 1))
        plan.extend((target, level, "capacity_probe", 1, 1) for target, level in args.probe_cells)
        for trial in range(1, args.runs + 1):
            for target, level, kind, repeats, offset in plan:
                observer.current(args.recipe, output["engine"]["ready_since"])
                preceding = output["waves"][-1] if kind == "warm_followup" else None
                repetition = (trial - 1) * repeats + offset
                wave = run_wave(args, observer, target, level, repetition, kind, preceding)
                output["waves"].append(wave)
                write_json(args.out, output, key)
                summary = wave["summary"]
                print(f"{target} input c{level} {kind} repetition {repetition}: "
                      f"{summary['checks_passed']}/{level} passed, {summary['stream_errors']} errors, "
                      f"peak decode overlap {summary['peak_overlapping_decode_streams']}, "
                      f"{summary['wall_s']:.1f} s wall", flush=True)
            if args.exact_boundary:
                observer.current(args.recipe, output["engine"]["ready_since"])
                row = run_exact_boundary(args, observer, trial)
                output["exact_boundary"].append(row)
                write_json(args.out, output, key)
                print(f"{args.context_limit} total-token boundary repetition {trial}: "
                      f"{'passed' if all(row['checks'].values()) else 'failed'}, {row['wall_s']:.1f} s wall", flush=True)
        output["end_engine"] = observer.current(args.recipe, output["engine"]["ready_since"])
        output["complete"] = True
    except (BenchError, OSError, ValueError, KeyboardInterrupt) as exc:
        output["error"] = str(exc) if isinstance(exc, BenchError) else describe_error(exc)
    finally:
        output["ended_at"] = utcnow()
        write_json(args.out, output, key)
    if output["error"]:
        print(output["error"], file=sys.stderr)
    # Measured capacity errors remain in raw evidence and don't block a paired arm.
    return int(not output["complete"])


def records_from(path: Path) -> list[dict]:
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line[line.index("{"):])
            if row.get("path") in (CHAT_ROUTE, EXACT_ROUTE) and row.get("method") == "POST":
                row["epoch_s"] = datetime.fromisoformat(row["ts"].replace("Z", "+00:00")).timestamp()
                records.append(row)
        except (ValueError, KeyError, TypeError, AttributeError):
            continue
    return records


def correlate(args) -> int:
    fresh_path(args.out)
    output, records = read_json(args.input), records_from(args.engine_log)
    fields = ("rid", "status", "ts", "ms", "prompt_tokens", "completion_tokens", "cached_tokens",
              "ttft_ms", "prefill_ms", "decode_tok_s", "finish_reason", "spec_rounds", "spec_accept_rate", "spec_emitted")
    all_rows = [(CHAT_ROUTE, row) for wave in output["waves"] for row in wave["requests"]]
    all_rows.extend((EXACT_ROUTE, row) for row in output.get("exact_boundary", []))
    # Native timestamps are millisecond UTC finish times from the same host.
    # Match counts and cache usage when available, and refuse ambiguous joins.
    matches = []
    for route, row in all_rows:
        usage = row["result"]["usage"]
        cached = cached_tokens(usage)
        indices = [i for i, item in enumerate(records)
                   if item.get("path") == route
                   and row["started_unix"] - 0.002 <= item["epoch_s"] <= row["ended_unix"] + 0.25
                   and usage.get("prompt_tokens") is not None and usage.get("completion_tokens") is not None
                   and item.get("prompt_tokens") == usage["prompt_tokens"]
                   and item.get("completion_tokens") == usage["completion_tokens"]
                   and (cached is None or item.get("cached_tokens") == cached)]
        matches.append(indices)
    counts = {i: sum(i in indices for indices in matches) for indices in matches for i in indices}
    matched = 0
    for (_, row), indices in zip(all_rows, matches):
        row["engine_log_candidates"] = len(indices)
        if len(indices) == 1 and counts[indices[0]] == 1:
            item = records[indices[0]]
            row["engine"] = {k: item[k] for k in fields if k in item}
            matched += 1
    for wave in output["waves"]:
        wave["summary"] = summarize_wave(wave)
    output["engine_log_join"] = {"matched": matched, "requests": len(all_rows),
                                 "method": "unique exact route and token/cache counts within same-host client request interval"}
    write_json(args.out, output)
    print(f"Matched {matched}/{len(all_rows)} engine request log entries")
    return int(not matched)


def compare(args) -> int:
    fresh_path(args.out)
    old, new = read_json(args.baseline), read_json(args.candidate)
    if any(old.get(k) != new.get(k) for k in ("version", "source_hashes", "settings")):
        raise BenchError("Use identical harness versions, settings, and tags for both arms")

    def key(wave):
        return wave["repetition"], wave["requested_prompt_tokens"], wave["clients"], wave["kind"]

    before, after = ({key(wave): wave for wave in run["waves"]} for run in (old, new))
    comparisons = []
    for cell in sorted(before.keys() | after.keys()):
        a, b = before.get(cell), after.get(cell)
        if a and b and [r["input"]["request_sha256"] for r in a["requests"]] != [r["input"]["request_sha256"] for r in b["requests"]]:
            raise BenchError("The matched wave request bodies differ")
        comparisons.append({"repetition": cell[0], "target": cell[1], "clients": cell[2], "kind": cell[3],
                            "baseline": a["summary"] if a else None, "candidate": b["summary"] if b else None})
    report = {"baseline": old["recipe"], "candidate": new["recipe"], "settings": old["settings"],
              "complete": old["complete"] and new["complete"], "comparisons": comparisons,
              "exact_boundary": {"baseline": old.get("exact_boundary", []), "candidate": new.get("exact_boundary", [])}}
    for a, b in zip(report["exact_boundary"]["baseline"], report["exact_boundary"]["candidate"]):
        if a["request_sha256"] != b["request_sha256"]:
            raise BenchError("The exact-boundary request bodies differ")
    write_json(args.out, report)
    return int(not report["complete"])


def values(lower, upper):
    def parse(raw):
        numbers = tuple(integer_between(lower, upper)(value) for value in raw.split(","))
        if len(numbers) != len(set(numbers)):
            raise argparse.ArgumentTypeError("use unique comma-separated integers")
        return numbers
    return parse


def cells(raw):
    output = []
    for cell in raw.split(","):
        match = re.fullmatch(r"([0-9]+)x([0-9]+)", cell)
        if match is None:
            raise argparse.ArgumentTypeError("use prompt_tokensxclients cells separated by commas")
        output.append((integer_between(4_096, 1_048_576)(match[1]), integer_between(1, 8)(match[2])))
    if len(output) != len(set(output)):
        raise argparse.ArgumentTypeError("use unique cells")
    return tuple(output)


def fixture_density(raw):
    density = float(raw)
    if not 30 <= density <= 70:
        raise argparse.ArgumentTypeError("use 30 to 70 expected tokens per fixture record")
    return density


def self_check() -> int:
    cold, code, one = build_input(235_930, 8, 1, 0, "check", 384, "independent_cold")
    previous = {"content": "Recorded approval.", "reasoning": "Read the archive."}
    warm, alternate, two = build_input(235_930, 8, 1, 0, "check", 384, "warm_followup", preceding=previous)
    assert code != alternate and one["prefix_sha256"] == two["prefix_sha256"] and cold != warm
    assert warm["messages"][:2] == cold["messages"]
    assert warm["messages"][2] == {"role": "assistant", "content": previous["content"],
                                   "reasoning_content": previous["reasoning"]}
    assert one["prefix_sha256"] != build_input(235_930, 8, 1, 1, "check", 384, "independent_cold")[2]["prefix_sha256"]
    output = {"error": None, "finish_reason": "stop", "content": json.dumps({
        "approval": code, "python": f"def matches_approval(candidate: str) -> bool:\n    return candidate == {code!r}"})}
    assert all(check_answer(output, code).values()) and not check_answer(output, alternate)["approval"]
    _, wanted, probe = build_input(260_000, 1, 1, 0, "check", 512, "capacity_probe")
    output["content"] = json.dumps(wanted)
    assert probe["lookup_records"]["late"] > .94 * probe["records"]
    assert all(check_answer(output, wanted).values())
    assert cells("131072x4,235930x2") == ((131_072, 4), (235_930, 2))
    print("Offline long-context fixture, independent prefixes, warm tails, scoring and cell checks passed")
    return 0


def main(argv) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    bench = commands.add_parser("run")
    bench.add_argument("--recipe", required=True)
    bench.add_argument("--base", default=os.environ.get("KARSPARK_BASE", "http://127.0.0.1:8080"))
    bench.add_argument("--out", type=Path, required=True)
    bench.add_argument("--cells", type=cells, help="cold cells as comma-separated prompt_tokensxclients")
    bench.add_argument("--levels", type=values(1, 8), help="client counts for the Cartesian grid")
    bench.add_argument("--targets", type=values(4_096, 1_048_576), help="prompt sizes for the Cartesian grid")
    bench.add_argument("--runs", type=integer_between(1, 5), default=1)
    bench.add_argument("--max-tokens", type=integer_between(256, 2048), default=512)
    bench.add_argument("--solo-repeats", type=integer_between(1, 5), default=1,
                       help="independent solo requests per cold cell without repeating concurrency or exact checks")
    bench.add_argument("--policy-coding", action="store_true",
                       help="grade solo cold requests on widely spaced retrieval fields and policy function behavior")
    bench.add_argument("--timeout", type=integer_between(10, 2400), default=900)
    bench.add_argument("--warm-cells", type=cells, default=(), help="repeat these cold cells immediately with new suffixes")
    bench.add_argument("--probe-cells", type=cells, default=(), help="separate two-needle context capability probes")
    bench.add_argument("--exact-boundary", action="store_true", help="also test context limit exactly with prompt IDs and one output token")
    bench.add_argument("--context-limit", type=integer_between(4_096, 1_048_576), default=CONTEXT_LIMIT)
    bench.add_argument("--fixture-density", type=fixture_density, default=FIXTURE_DENSITY)
    bench.add_argument("--tag", default="ctx-v1")
    join = commands.add_parser("correlate")
    join.add_argument("input", type=Path)
    join.add_argument("--engine-log", type=Path, required=True)
    join.add_argument("--out", type=Path, required=True)
    diff = commands.add_parser("compare")
    diff.add_argument("baseline", type=Path)
    diff.add_argument("candidate", type=Path)
    diff.add_argument("--out", type=Path, required=True)
    commands.add_parser("self-check")
    args = parser.parse_args(argv)
    try:
        if args.command == "self-check":
            return self_check()
        if args.command == "run" and not re.fullmatch(r"[a-zA-Z0-9_-]{1,48}", args.tag):
            raise BenchError("Use a 1–48 character alphanumeric pairing tag, with dash or underscore allowed")
        return {"run": run, "compare": compare, "correlate": correlate}[args.command](args)
    except (BenchError, OSError, ValueError, KeyError) as exc:
        print(str(exc) if isinstance(exc, BenchError) else describe_error(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
