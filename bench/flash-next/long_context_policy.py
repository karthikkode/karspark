"""Long-context policy fixtures and their bounded, expression-only grader."""

import ast
from hashlib import sha256
from itertools import product
import json


POSITIONS = ("early", "middle", "late")
SYSTEM = "Return one JSON object with keys early, middle, late and python, with no other text."
RULES = (
    "Allow the early override code regardless of tier or units. Otherwise allow only the middle tier "
    "and a positive number of units no greater than the late limit.",
    "Always block the early tier, even with an override. For every other tier, allow the middle "
    "override code or at least the late minimum number of units.",
    "Always block negative units, even with an override. Otherwise allow a true override or the "
    "early tier with units between the middle minimum and late maximum, inclusive.",
)
ALLOWED_NODES = (ast.Name, ast.Load, ast.Constant, ast.BoolOp, ast.And, ast.Or, ast.UnaryOp, ast.Not, ast.USub,
                 ast.Compare, ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.In, ast.NotIn,
                 ast.Is, ast.IsNot, ast.Tuple, ast.List, ast.Set, ast.IfExp)
ARGUMENTS = ("tier", "units", "override")


def policy_fixture(archive: str, count: int, batch: str, trial: int) -> tuple[str, str, dict, dict]:
    variant = (trial - 1) % len(RULES)
    records = dict(zip(POSITIONS, (count // 20, count // 2, count - count // 20)))
    keys = {key: "policy-" + sha256(f"{batch}:{key}".encode()).hexdigest()[:12] for key in POSITIONS}
    first, second, third = [sha256(f"{batch}:value:{key}".encode()).hexdigest() for key in POSITIONS]
    early = "code-" + first[:10] if variant == 0 else "tier-" + first[:10]
    middle = ("tier-" + second[:10] if variant == 0 else "code-" + second[:10] if variant == 1
              else 15 + int(second[:4], 16) % 32)
    late = 75 + int(third[:4], 16) % 80
    values = dict(zip(POSITIONS, (early, middle, late)))
    for key, row in records.items():
        label = f"Record {row:06d} |"
        archive = archive.replace(label, f"{label} lookup key {keys[key]} | policy value {values[key]} |", 1)
    lookups = ", ".join(f"{key} = {keys[key]}" for key in POSITIONS)
    task = (
        f"Find the exact lookup keys {lookups}. Copy the policy value on the same line for each into the "
        "matching JSON field, preserving strings and integers. Write Python source in `python` as a JSON "
        "string. Implement `allow(tier, units, override)` as a single return expression that returns a bool "
        "with the retrieved values embedded as literals. Use comparisons, boolean logic or a conditional "
        f"expression, with no function calls. No Markdown. Policy: {RULES[variant]}"
    )
    return archive, task, {"policy": variant, "values": values}, records


def cases(expected: dict):
    early, middle, late = (expected["values"][key] for key in POSITIONS)
    variant = expected["policy"]
    if variant == 0:
        for tier, units, override in product((middle, "other"), (-1, 0, 1, late, late + 1), (early, "wrong")):
            yield (tier, units, override), override == early or (tier == middle and 0 < units <= late)
    elif variant == 1:
        for tier, units, override in product((early, "other"), (0, late - 1, late, late + 1), (middle, "wrong")):
            yield (tier, units, override), tier != early and (override == middle or units >= late)
    else:
        for tier, units, override in product((early, "other"), (-1, 0, middle - 1, middle, late, late + 1), (True, False)):
            yield (tier, units, override), units >= 0 and (override or (tier == early and middle <= units <= late))


def expression(source):
    if not isinstance(source, str) or len(source) > 2048:
        return None
    try:
        module = ast.parse(source)
        if len(module.body) != 1 or not isinstance(fn := module.body[0], ast.FunctionDef):
            return None
        args = fn.args
        body = fn.body[1:] if ast.get_docstring(fn) is not None else fn.body
        if (fn.name != "allow" or tuple(arg.arg for arg in args.args) != ARGUMENTS or fn.decorator_list
                or args.defaults or args.vararg or args.kwarg or args.kwonlyargs or args.posonlyargs
                or len(body) != 1 or not isinstance(body[0], ast.Return) or body[0].value is None):
            return None
        nodes = list(ast.walk(body[0].value))
        if len(nodes) > 128 or any(not isinstance(node, ALLOWED_NODES)
                                  or isinstance(node, ast.Name) and node.id not in ARGUMENTS
                                  or isinstance(node, ast.Constant) and type(node.value) not in (str, int, bool, type(None))
                                  for node in nodes):
            return None
        # Compile only the bounded, validated return expression. Names are the fixture's primitive inputs.
        return compile(ast.Expression(body[0].value), "<policy expression>", "eval")
    except (ValueError, SyntaxError, TypeError, RecursionError):
        return None


def check_policy(result: dict, expected: dict) -> dict:
    try:
        payload = json.loads(result["content"])
    except (ValueError, TypeError):
        payload = None
    payload = payload if isinstance(payload, dict) else {}
    checks = {f"retrieval_{key}": type(payload.get(key)) is type(value) and payload[key] == value
              for key, value in expected["values"].items()}
    compiled = expression(payload.get("python"))
    checks.update({"json_shape": payload.keys() == {*POSITIONS, "python"},
                   "finished": not result["error"] and result["finish_reason"] == "stop",
                   "python_expression": compiled is not None})
    for index, (values, want) in enumerate(cases(expected), 1):
        try:
            actual = eval(compiled, {"__builtins__": {}}, dict(zip(ARGUMENTS, values))) if compiled else None
        except (TypeError, ValueError):
            actual = None
        checks[f"code_test_{index:02d}"] = actual is want
    return checks
