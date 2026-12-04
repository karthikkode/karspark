"""Fixed prompts and independent test cases for the short coding benchmark."""

from dataclasses import dataclass
import hashlib


@dataclass(frozen=True)
class Case:
    id: str
    function: str
    prompt: str
    tests: tuple


def test(name, args, value=None, *, error=None):
    return {"name": name, "args": args, "expect": {"value": value} if error is None else {"error": error}}


ROLLING = Case("rolling_activity", "rolling_activity", """Implement rolling_activity(events, window) for a rate-limit dashboard.

events is a list of (timestamp, account) pairs in nondecreasing timestamp order. Timestamps and window
are integers. For each event, return the number of events from the same account seen so far, including
this event, with a timestamp at least timestamp - window. Keep equal-timestamp events in their input
order as they arrive. Return the counts as a list of integers. Raise ValueError on a negative window.
Other inputs follow the stated contract. Do not mutate events. Target linear time in the number of events.
""", (
    test("empty", [[], 10], []),
    test("one", [[[5, "a"]], 0], [1]),
    test("inclusive_boundary", [[[1, "a"], [5, "a"], [6, "a"], [9, "a"]], 4], [1, 2, 2, 3]),
    test("multiple_accounts", [[[0, "a"], [0, "b"], [1, "b"], [2, "a"], [2, "b"], [5, "a"]], 2],
         [1, 1, 2, 2, 3, 1]),
    test("same_time", [[[4, "a"], [4, "a"], [4, "b"], [4, "a"], [5, "a"]], 0], [1, 2, 1, 3, 1]),
    test("negative_time", [[[-4, "a"], [-2, "a"], [-1, "a"], [3, "a"]], 2], [1, 2, 2, 1]),
    test("invalid_window", [[], -1], error="ValueError"),
))

INTERVALS = Case("free_intervals", "free_intervals", """Our maintenance service reports spurious free slots when busy intervals overlap or
extend outside the reporting window. Replace the implementation of free_intervals(busy, bounds).

```python
def free_intervals(busy, bounds):
    lower, upper = bounds
    cursor = lower
    free = []
    for start, end in sorted(busy):
        if start > cursor:
            free.append([cursor, start])
        cursor = end
    if cursor < upper:
        free.append([cursor, upper])
    return free
```

Inputs are integer endpoints and all intervals are half-open. Return maximal nonempty free intervals
within [lower, upper), sorted, as a list of [start, end] lists. Busy spans can overlap, abut, be empty
or be outside the reporting bounds. Empty busy spans consume no time. Clip busy spans to bounds, and
never mutate the inputs. Raise ValueError if lower > upper or any busy span starts after it ends,
including reversed busy spans entirely outside the window. Empty bounds otherwise give an empty result.
""", (
    test("empty_busy", [[], [0, 10]], [[0, 10]]),
    test("nested", [[[2, 8], [3, 4], [5, 6]], [0, 10]], [[0, 2], [8, 10]]),
    test("adjacent", [[[5, 8], [2, 5]], [0, 10]], [[0, 2], [8, 10]]),
    test("clipped", [[[-40, 10], [80, 120], [130, 170]], [0, 100]], [[10, 80]]),
    test("ignore_empty", [[[1, 1], [5, 5], [10, 10]], [0, 10]], [[0, 10]]),
    test("multiple_gaps", [[[3, 4], [0, 1], [7, 8], [4, 5]], [0, 9]], [[1, 3], [5, 7], [8, 9]]),
    test("bounds_empty", [[[0, 20]], [8, 8]], []),
    test("reversed_hidden", [[[20, 15]], [0, 10]], error="ValueError"),
    test("reversed_bounds", [[], [10, 0]], error="ValueError"),
))


def job(name, *after):
    return {"id": name, "after": list(after)}


def dispatch_context():
    # Fixed synthetic journal gives the integration case a larger, cache-independent input.
    # Relevant interface and scheduling rules bracket the unrelated historical rows.
    rows = []
    for index in range(420):
        digest = hashlib.sha256(f"dispatch-coding-v1:{index}".encode()).hexdigest()
        rows.append(f"event={index:04d} queue={digest[:8]} worker={digest[8:16]} previous_release={1 + index % 9} "
                    f"lag_ms={25 + index % 230} note=legacy_dispatch_observation")
    return "\n".join(rows)


DISPATCH = Case("ordered_dispatch", "ordered_dispatch", """Implement the missing Python function ordered_dispatch(jobs) for a build dispatcher.

Input is the manifest in original declaration order. Each entry is a dict with a string `id` and a
list `after` containing prerequisite job IDs. Return only the dispatch order as a list of job IDs.
Repeated prerequisite IDs refer to the same edge. An unknown prerequisite and a duplicate job ID are
manifest errors and must raise ValueError. The caller's input is immutable. The issue also includes
the historical journal below. Its diagnostic rows do not define new scheduling rules.

<release_journal>
""" + dispatch_context() + """
</release_journal>

Release note: at each step choose the earliest declared job among *all currently ready jobs*.
A job becomes ready when all its distinct prerequisites were dispatched. If no job is ready while
any jobs remain, raise ValueError. Do not write to disk or print. The ordering must scale to manifests
with tens of thousands of jobs, so do not rescan all jobs after every dispatch. Empty manifests
produce an empty list. Submit the full replacement function and any needed stdlib imports.
""", (
    test("empty", [[]], []),
    test("already_ready", [[job("c"), job("a"), job("b")]], ["c", "a", "b"]),
    test("new_ready_precedes_old", [[job("a", "b"), job("b"), job("c")]], ["b", "a", "c"]),
    test("diamond", [[job("final", "lint", "pack"), job("pack", "fetch"), job("lint", "fetch"), job("fetch")]],
         ["fetch", "pack", "lint", "final"]),
    test("duplicate_edge", [[job("consume", "fetch", "fetch"), job("fetch"), job("other")]],
         ["fetch", "consume", "other"]),
    test("cycle", [[job("a", "b"), job("b", "a"), job("free")]], error="ValueError"),
    test("self_cycle", [[job("a", "a")]], error="ValueError"),
    test("unknown_dependency", [[job("build", "fetch")]], error="ValueError"),
    test("duplicate_id", [[job("same"), job("same")]], error="ValueError"),
))


CASES = (ROLLING, INTERVALS, DISPATCH)
