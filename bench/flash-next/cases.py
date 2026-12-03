"""Fixed inputs and deterministic checks for the Flash Next bake-off."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Case:
    name: str
    prompt: str
    max_tokens: int
    thinking: bool = False
    extra: dict = field(default_factory=dict)
    expected: str | dict | None = None


SPEED_CASES = (
    Case("prose", "Write a 600-word scene in which a museum conservator discovers a note hidden in a frame. "
         "Use dialogue and a clear ending. Begin the scene directly.", 512),
    Case("code", "Write a Python implementation of a bounded LRU cache with type hints, usage examples, "
         "and tests for eviction and updates. Return the code and a brief explanation.", 512),
    Case("technical_prose", "Draft a 600-word incident review for a service whose in-memory queue filled during "
         "a deploy. Explain detection, customer impact, mitigation, and three concrete follow-ups.", 512),
    Case("structured_code", "Write a Python program that parses newline-delimited JSON and produces a report "
         "grouped by account. Include input validation, a command-line entry point, and three tests.", 512),
)

SCHEMA_CASE = Case(
    "json_schema",
    "Extract this incident into the requested JSON schema: Team atlas recorded three failures and completed the retry. "
    "After the JSON, add a sentence explaining the result.",
    256,
    extra={"response_format": {"type": "json_schema", "json_schema": {
        "name": "incident", "strict": True,
        "schema": {"type": "object", "additionalProperties": False,
                   "properties": {"team": {"type": "string"}, "failures": {"type": "integer"},
                                  "retry_completed": {"type": "boolean"}},
                   "required": ["team", "failures", "retry_completed"]},
    }}},
    expected={"team": "atlas", "failures": 3, "retry_completed": True},
)

CODE_CASE = Case(
    "code_trace",
    "Review this Python function without changing it.\n"
    "```python\ndef total(values):\n    result = 0\n    for i, x in enumerate(values):\n"
    "        if x < 0:\n            continue\n        result += x * (i + 1)\n    return result\n```\n"
    "Return only one JSON object with integer fields a, b and c. Give the actual return values for "
    "a = total([4, -3, 5]), b = total([-2, 7, 0, 3]), and c = total([]).",
    768,
    thinking=True,
    expected={"a": 19, "b": 26, "c": 0},
)

TOOL_NAME = "lookup_shipments"
TOOL_ARGS = {"warehouse": "BLR-4", "shipment_ids": ["PK-118", "PK-239"], "include_delayed": True}
TOOL_RESULT = {"PK-118": "on time", "PK-239": "delayed"}
TOOL_CASE = Case(
    "tool_round_trip",
    "Look up shipments PK-118 and PK-239 at warehouse BLR-4, including delayed shipments. "
    "Use the provided tool first. When it responds, answer only with the delayed shipment ID.",
    256,
    extra={"tool_choice": "auto", "tools": [{"type": "function", "function": {
        "name": TOOL_NAME, "description": "Look up shipment statuses in a particular warehouse.",
        "parameters": {"type": "object", "additionalProperties": False,
                       "properties": {"warehouse": {"type": "string"},
                                      "shipment_ids": {"anyOf": [{"type": "array", "items": {"type": "string"}},
                                                                 {"type": "null"}]},
                                      "include_delayed": {"type": "boolean"}},
                       "required": ["warehouse", "shipment_ids", "include_delayed"]},
    }}]},
)

SHORT_CASES = tuple(
    Case(f"short_{word}", f"Reply with only this exact text, without quotes or punctuation:\n{word}", 32, expected=word)
    for word in ("maple-ready", "cedar-ready", "birch-ready")
)


def retrieval_case(records: int, trial: str, mixed: bool) -> Case:
    """Use distinct deterministic prefixes for standalone and mixed prefill."""
    needle = records // 2
    rows = []
    for i in range(records):
        digest = hashlib.sha256(f"{trial}:{i}".encode()).hexdigest()
        rows.append(f"Record {i:06d} | batch {digest[:10]} | approval {digest[10:22]} | "
                    f"inventory item {digest[22:30]} is awaiting scheduled inspection.\n")
    answer = hashlib.sha256(f"{trial}:{needle}".encode()).hexdigest()[10:22]
    task = (f"Find the approval value for Record {needle:06d}. Return the approval value alone on the first line. "
            "Then write a 220-word plain-language report on reconciling a long inventory list."
            if mixed else f"Find the approval value for Record {needle:06d}. Reply only with the exact value.")
    prompt = f"Inventory export {trial}. Each record has exactly one approval value.\n{''.join(rows)}\n{task}"
    return Case("mixed_retrieval" if mixed else "long_retrieval", prompt, 512 if mixed else 64,
                expected=answer)


def matches_json(raw: str, expected: dict) -> bool:
    try:
        got = json.loads(raw)
    except (TypeError, ValueError):
        return False
    # Canonical JSON preserves the distinction between e.g. true and 1, unlike Python equality.
    return json.dumps(got, sort_keys=True) == json.dumps(expected, sort_keys=True)


def score(case: Case, response: dict) -> dict[str, bool]:
    if case.expected is None:
        return {}
    if response["error"] or response["finish_reason"] != "stop":
        return {"answer": False}
    content = response["content"].strip()
    if case.name == "mixed_retrieval":
        content = content.partition("\n")[0].strip()
    ok = (matches_json(content, case.expected) if isinstance(case.expected, dict)
          else content == case.expected)
    return {"answer": ok}
