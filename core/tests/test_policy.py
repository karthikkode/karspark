from karspark.policy import (Demand, FairShare, Item, ModeState, aged_class, decide_mode, family, order, pick,
                             should_preempt)

AGE = {3: 1800, 2: 600, 1: 180}


def it(i, key="a", p=2, enq=0.0, w=2, model="flux2-dev", **kw):
    return Item(id=i, key_id=key, weight=w, priority=p, enqueued=enq, created=enq, model=model, **kw)


def test_strict_priority_then_fifo():
    items = [it("late-p2", p=2, enq=5), it("p3", p=3, enq=0), it("early-p2", p=2, enq=1), it("p1", p=1, enq=9)]
    assert [i.id for i in order(items, 10, AGE, FairShare())] == ["p1", "early-p2", "late-p2", "p3"]


def test_aging_promotes_but_never_to_p0():
    assert aged_class(it("x", p=3, enq=0), 1799, AGE) == 3
    assert aged_class(it("x", p=3, enq=0), 1800, AGE) == 2
    assert aged_class(it("x", p=3, enq=0), 1800 + 600, AGE) == 1
    assert aged_class(it("x", p=3, enq=0), 10**6, AGE) == 1


def test_fair_share_between_keys_by_weight():
    # key a (weight 4) floods 8 jobs first, key b (weight 1) has 4: a gets ~4x the turns, b is never starved.
    items = [it(f"a{n}", key="a", w=4, enq=n) for n in range(8)] + [it(f"b{n}", key="b", w=1, enq=100 + n) for n in range(4)]
    seq = [i.key_id for i in order(items, 1000, AGE, FairShare())]
    assert seq[:5].count("b") == 1 and "b" in seq[:2]
    assert seq.index("b") < 2


def test_preempted_job_resumes_first_within_key():
    items = [it("old", enq=0), it("victim", enq=5, preempted=True)]
    assert pick(items, 10, AGE, FairShare()).item.id == "victim"


def test_affinity_skip_budget():
    winner = it("ltx", model="ltx-2.5", enq=0)
    alt = it("flux", model="flux2-dev", enq=1)
    p = pick([winner, alt], 10, AGE, FairShare(), loaded_family="flux2", skip_budget=3)
    assert p.item.id == "flux" and p.bypassed.id == "ltx"
    winner.skipped = 3
    assert pick([winner, alt], 10, AGE, FairShare(), loaded_family="flux2", skip_budget=3).item.id == "ltx"
    # affinity never crosses a priority class
    urgent = it("ltx-p1", model="ltx-2.5", p=1, enq=5)
    assert pick([urgent, alt], 10, AGE, FairShare(), loaded_family="flux2", skip_budget=3).item.id == "ltx-p1"


def test_family():
    assert family("flux2-refine") == family("flux2-dev") == "flux2"
    assert family("esrgan-anime") is None
    assert family("seedvr2-7b") != family("seedvr2-3b")


def test_preempt_rules():
    assert should_preempt(3, 0, 1, True, 3, 3)
    assert not should_preempt(3, 3, 0, True, 3, 3)      # preempted enough
    assert not should_preempt(2, 0, 0, True, 3, 3)      # only batch is preemptible
    assert not should_preempt(3, 0, 1, False, 3, 3)     # tier can't preempt
    assert not should_preempt(3, 0, 2, True, 3, 3)      # P2 never preempts


def D(waiting=None, running=0, coding=False):
    return Demand(waiting=waiting or {}, running_here=running, coding_waiting=coding)


def kw(**o):
    return dict(coding_mode="text", default_mode="content", coding_hold_s=1800,
                idle_return_s=1800, text_grace_s=300, **o)


def test_text_grace_boundary_overrides_content_work_and_pin():
    st = ModeState("content", 0, text_requested_at=10, pinned_until=9999)
    d = D({"content": [0]}, running=1, coding=True)
    assert decide_mode(st, d, 309, **kw()) is None
    assert decide_mode(st, d, 310, **kw()) == ("text", "text request grace expired")


def test_cancelled_text_demand_does_not_switch():
    st = ModeState("content", 0, text_requested_at=0)
    assert decide_mode(st, D(), 1000, **kw()) is None


def test_idle_text_returns_to_content_even_without_media_demand():
    st = ModeState("text", 0, last_coding=100)
    assert decide_mode(st, D(), 1899, **kw()) is None
    assert decide_mode(st, D(), 1900, **kw())[0] == "content"
    assert decide_mode(st, D(running=1), 9999, **kw()) is None
    assert decide_mode(st, D(coding=True), 9999, **kw()) is None


def test_explicit_owner_request_skips_grace():
    st = ModeState("content", 0, pending={"mode": "text", "immediate": True, "project": "owner"})
    assert decide_mode(st, D(running=1), 1, **kw())[0] == "text"


def media(items, now=10, loaded="flux2", since=0, last=0):
    from karspark.policy import plan_media
    return plan_media(items, now, AGE, FairShare(), "comfy", loaded, since, last, 60, 120,
                      {1: 300, 2: 900, 3: 2700})


def test_shared_affinity_keeps_family_and_can_dispatch_fish():
    video = it("video", model="ltx-2.5", engine="comfy")
    image = it("image", model="flux2-dev", engine="comfy", enq=1)
    fish = it("fish", model="fish-drama-3", engine="fish", enq=2)
    assert media([video, image]).pick.item.id == "image"
    assert media([video, fish]).pick.item.id == "fish"


def test_family_settle_and_overdue_work_cross_priority():
    video = it("video", model="ltx-2.5", engine="comfy", p=3)
    assert media([video], now=10, last=0).wait_until == 60
    assert media([video], now=60, last=0).pick.item.id == "video"
    urgent = it("fresh", model="flux2-dev", engine="comfy", p=1, enq=2700)
    assert media([video, urgent], now=2700).pick.item.id == "video"
    urgent.priority = 0
    assert media([video, urgent], now=2700).pick.item.id == "fresh"


def test_minimum_residence_yields_to_p0_and_deadlines():
    video = it("video", model="ltx-2.5", engine="comfy", p=1)
    fish = it("fish", engine="fish", p=2)
    assert media([video, fish], now=50).pick.item.id == "fish"
    assert media([video, fish], now=300).pick.item.id == "video"


def test_coding_default_preserves_idle_text_and_waiting_media():
    settings = {**kw(), "default_mode": "text"}
    text = ModeState("text", 0, last_coding=100)
    assert decide_mode(text, D(), 10000, **settings) is None
    media = D({"content": [2]})
    assert decide_mode(text, media, 1899, **settings) is None
    assert decide_mode(text, media, 1900, **settings)[0] == "content"
    content = ModeState("content", 0, last_activity=100)
    assert decide_mode(content, media, 10000, **settings) is None
    assert decide_mode(content, D(running=1), 10000, **settings) is None
    assert decide_mode(content, D(), 1900, **settings)[0] == "text"
    content.pinned_until = 2000
    assert decide_mode(content, D(), 1900, **settings) is None


def test_kardata_default_yields_to_media_already_queued_after_deepseek():
    settings = {**kw(), "default_mode": "kardata"}
    text = ModeState("text", 0, last_coding=100)
    content = ModeState("content", 0, last_activity=100)
    media = D({"content": [2]})
    assert decide_mode(text, D(), 1899, **settings) is None
    assert decide_mode(text, D(), 1900, **settings)[0] == "kardata"
    assert decide_mode(text, media, 1900, **settings)[0] == "content"
    assert decide_mode(content, media, 1900, **settings) is None
    assert decide_mode(content, D(), 1900, **settings)[0] == "kardata"
