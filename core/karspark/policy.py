"""Pure scheduling decisions: priority/aging/fair share, shared media family planning and two-mode policy.
Generic pick/order helpers also serve text slots. plan_media applies time-bounded family affinity across
all resident media engines; decide_mode applies the owner's text grace and idle hold.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Item:
    """What the policy needs to know about one waiting unit of work (a job or a text request)."""
    id: str
    key_id: str
    weight: int
    priority: int            # effective priority when it (re)entered the queue
    enqueued: float
    created: float
    model: str = ""
    skipped: int = 0
    engine: str = ""
    preempted: bool = False  # paused by the system: resumes first within its key


def family(model: str) -> str | None:
    """ComfyUI model families: switching family costs a 30-60 s weight load; None = negligible."""
    if model.startswith("flux2"):
        return "flux2"
    if model in ("esrgan-anime", "esrgan-animevideo", "birefnet", "da3-mono-large", "lama", "ecapa-voxceleb"):
        return None         # small models that stay loaded next to the big ones (the speaker worker exits per job)
    return model or None


def aged_class(item: Item, now: float, age_after_s: dict[int, int]) -> int:
    p, waited = item.priority, now - item.enqueued
    while p > 1 and p in age_after_s and waited >= age_after_s[p]:
        waited -= age_after_s[p]
        p -= 1
    return p


@dataclass
class FairShare:
    """Start-time fair queuing between keys. vt[key] advances by 1/weight each dispatch; a key that was
    idle restarts at the current virtual time instead of spending credit it banked while idle."""
    vt: dict[str, float] = field(default_factory=dict)
    now_vt: float = 0.0

    def tag(self, key_id: str) -> float:
        return max(self.vt.get(key_id, 0.0), self.now_vt)

    def charge(self, key_id: str, weight: int):
        start = self.tag(key_id)
        self.now_vt = start
        self.vt[key_id] = start + 1.0 / max(1, weight)


def order(items: list[Item], now: float, age_after_s: dict[int, int], fair: FairShare) -> list[Item]:
    """Full dispatch order (for the `queue` view and ETAs). Simulates fair-share charging as it goes."""
    sim = FairShare(dict(fair.vt), fair.now_vt)
    left = list(items)
    out = []
    while left:
        best = _best(left, now, age_after_s, sim)
        out.append(best)
        left.remove(best)
        sim.charge(best.key_id, best.weight)
    return out


def _best(items, now, age_after_s, fair):
    return min(items, key=lambda i: (aged_class(i, now, age_after_s), fair.tag(i.key_id), not i.preempted,
                                     i.created, i.id))


@dataclass
class Pick:
    item: Item
    reason: str
    bypassed: Item | None = None  # passed over for affinity (its skip count goes up)


def pick(items: list[Item], now: float, age_after_s: dict[int, int], fair: FairShare,
         loaded_family: str | None = None, skip_budget: int = 0) -> Pick | None:
    if not items:
        return None
    best = _best(items, now, age_after_s, fair)
    cls = aged_class(best, now, age_after_s)
    reason = f"P{cls}" + (f" (aged from P{best.priority})" if cls < best.priority else "")
    fam = family(best.model)
    if loaded_family and fam not in (None, loaded_family) and best.skipped < skip_budget:
        same = [i for i in items if aged_class(i, now, age_after_s) == cls and family(i.model) in (None, loaded_family)]
        if same:
            alt = _best(same, now, age_after_s, fair)
            return Pick(alt, f"P{cls}, {loaded_family} already loaded", bypassed=best)
    return Pick(best, reason)


def should_preempt(running_priority: int, running_preemptions: int, head_class: int, head_can_preempt: bool,
                   preempt_class: int, max_preemptions: int) -> bool:
    """P0/P1 work from a tier allowed to preempt may pause a running P3 job (progress kept), at most
    max_preemptions times per job. Text streams are never preempted (they aren't jobs)."""
    return (head_can_preempt and head_class <= 1 and running_priority >= preempt_class
            and running_preemptions < max_preemptions)


# ---------------------------------------------------------------- shared media planning
@dataclass
class MediaPlan:
    pick: Pick | None
    wait_until: float | None = None


def plan_media(items: list[Item], now: float, age_after_s: dict[int, int], fair: FairShare,
               cache_engine: str | None, loaded: str | None, since: float, last_used: float,
               settle_s: int, min_stay_s: int, max_wait_s: dict[int, int]) -> MediaPlan:
    """One shared GPU queue. Affinity is bounded by original waiting time, including across classes.

    P0 is never delayed for affinity. Once a family is overdue, ordinary new arrivals cannot extend the
    current batch. Family residence only delays a replacement while compatible work is available.
    """
    if not items:
        return MediaPlan(None)
    best = _best(items, now, age_after_s, fair)
    if aged_class(best, now, age_after_s) == 0:
        return MediaPlan(Pick(best, "P0"))
    cached = [i for i in items if i.engine == cache_engine and family(i.model)]
    overdue = [i for i in cached if now - i.enqueued >= max_wait_s.get(i.priority, float("inf"))]
    if overdue:
        winner = min(overdue, key=lambda i: (i.enqueued + max_wait_s[i.priority], i.created, i.id))
        return MediaPlan(Pick(winner, "family maximum wait reached"))
    compatible = [i for i in items if i.engine != cache_engine or family(i.model) in (None, loaded)]
    same_class = [i for i in compatible if aged_class(i, now, age_after_s) == aged_class(best, now, age_after_s)]
    replacement = best.engine == cache_engine and loaded and family(best.model) not in (None, loaded)
    if replacement:
        if same_class:
            return MediaPlan(Pick(_best(same_class, now, age_after_s, fair), "resident family / engine affinity"))
        if now < since + min_stay_s and compatible:
            return MediaPlan(Pick(_best(compatible, now, age_after_s, fair), "minimum family residence"))
        deadline = min(last_used + settle_s, best.enqueued + max_wait_s.get(best.priority, float("inf")))
        if now < deadline:
            return MediaPlan(None, deadline)
    return MediaPlan(Pick(best, f"P{aged_class(best, now, age_after_s)}; fair share"))


# ---------------------------------------------------------------- modes
@dataclass
class ModeState:
    current: str
    since: float
    last_coding: float = 0.0  # retained on disk for upgrade compatibility; last text completion
    last_activity: float = 0.0
    pinned_until: float = 0.0
    pending: dict | None = None
    text_requested_at: float | None = None


@dataclass
class Demand:
    waiting: dict[str, list[int]]
    running_here: int
    coding_waiting: bool


def decide_mode(st: ModeState, d: Demand, now: float, coding_mode: str | None, default_mode: str,
                coding_hold_s: int, idle_return_s: int, sticky: bool = False,
                text_grace_s: int = 300) -> tuple[str, str] | None:
    """Honor owner control and text grace before idle transitions.

    The runtime maintains text_requested_at while actual demand exists. Queued/running text keeps its
    mode; content priority never overrides the text hold. A pin does not defeat an automatic text request.
    """
    cur = st.current
    if st.pending and st.pending["mode"] != cur and st.pending.get("immediate"):
        return st.pending["mode"], f"requested by {st.pending.get('project')}"
    if sticky:
        return None
    if coding_mode and d.coding_waiting and cur != coding_mode:
        if st.text_requested_at is not None and now >= st.text_requested_at + text_grace_s:
            return coding_mode, "text request grace expired"
        return None
    if cur == coding_mode:
        if d.coding_waiting or d.running_here or now < st.pinned_until:
            return None
        if now - st.last_coding < coding_hold_s:
            return None
        if default_mode == coding_mode:
            if st.pending and st.pending["mode"] != cur:
                return st.pending["mode"], "deferred mode request"
            if d.waiting.get("content"):
                return "content", "media waiting after text hold"
            return None
        return default_mode, "text idle hold expired"
    if st.pending and st.pending["mode"] != cur and not d.running_here and now >= st.pinned_until:
        return st.pending["mode"], f"requested by {st.pending.get('project')}"
    if (default_mode == coding_mode and cur != default_mode
            and not d.running_here and not d.waiting.get(cur) and now >= st.pinned_until
            and now - st.last_activity >= idle_return_s):
        return default_mode, "content idle timeout"
    return None
