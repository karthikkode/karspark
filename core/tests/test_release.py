"""No Spark or Docker access. Exercise the safety boundaries around one release."""
from contextlib import nullcontext
from copy import deepcopy
import shutil
import subprocess
from types import SimpleNamespace

import pytest

from conftest import REPO


@pytest.fixture
def r(monkeypatch):
    monkeypatch.syspath_prepend(str(REPO / "scripts"))
    monkeypatch.chdir(REPO)
    import release
    return release


@pytest.fixture
def live(r, cfg, monkeypatch):
    tags = r.image_tags(cfg)
    # Use synthetic IDs so this suite still works after the next image bump.
    images = {tag: ["sha256:" + str(i) * 64, ""] for i, tag in enumerate(tags.values())}
    monkeypatch.setattr(r.image_inputs, "verify", lambda *args: "inputs")
    validated = r.yaml.safe_load((REPO / "config/modes.yaml").read_text())["content_memory_validated"]
    plan = r.manifest(r.release_files(), tags, images, validated)
    state = dict(images=images, ready=sorted(cfg.modes["content"].engines), mode="content",
                 blocked=False, busy=False, switching=False, cron_active=True, cron=[r.CRON],
                 files=plan["files"].copy(), core=plan["core"].copy(), containers={},
                 mounted={p: h for p, h in plan["files"].items() if p.startswith("core/config/")},
                 receipt=dict(manifest=deepcopy(plan), verified_commit="a" * 40,
                              verified_at="2026-12-15", action="verified", passed=["core", *r.CHECKS]))
    for rid in ["core", *state["ready"]]:
        identity = [tags[rid], images[tags[rid]][0], "true"]
        if rid == "core":
            state["containers"]["karspark-core"] = identity
        else:
            recipe = cfg.recipes[rid]
            state["containers"][recipe.container] = identity + [rid, r.recipe_hash(recipe)]
    monkeypatch.setattr(r, "snapshot", lambda *args: state)
    return state, plan


def test_live_comparison_ignores_work_but_detects_drift(r, cfg, live):
    state, plan = live
    state["busy"] = True
    r.audit(cfg, plan, state, True)
    for field, value in [
        ("switching", True), ("blocked", True), ("ready", []), ("mode", "unknown"),
        ("cron", [r.CRON, r.CRON]), ("cron_active", False),
        ("files", {**state["files"], r.UNIT: "wrong"}),
        ("files", {**state["files"], "core/config/untracked": "extra"}),
        ("core", {**state["core"], "/app/karspark/untracked.py": "extra"}),
        ("mounted", {**state["mounted"], "core/config/config/modes.yaml": "old"}),
        ("receipt", None), ("receipt", {**state["receipt"], "passed": []}),
        ("receipt", {**state["receipt"], "manifest": {}}),
    ]:
        with pytest.raises(SystemExit):
            r.audit(cfg, plan, {**state, field: value}, True)
    for name, identity in state["containers"].items():
        for index in range(len(identity)):
            wrong = deepcopy(state)
            wrong["containers"][name][index] = "drift"
            with pytest.raises(SystemExit, match="container"):
                r.audit(cfg, plan, wrong)


def test_preflight_stops_before_install(r, cfg, live):
    state, plan = live
    args = r.arguments([".", "--allow-restart"])
    check = lambda: r.idle(args, cfg, plan, r.image_tags(cfg), r.release_files())
    assert not check()
    for key in ("busy", "blocked", "switching"):
        state[key] = True
        with pytest.raises(SystemExit):
            check()
        state[key] = False
    state["files"][r.UNIT] = "old"
    assert check()
    comfy = state["containers"]["ks-comfyui-comfy"]
    original = comfy[1]
    comfy[1] = "wrong"
    with pytest.raises(SystemExit, match="stale image"):
        check()
    comfy[1] = original
    comfy[-1] = "changed"
    with pytest.raises(SystemExit, match="reload"):
        check()
    args.allow_reload = True
    assert check()
    next(iter(state["images"].values()))[0] = "swapped"
    with pytest.raises(SystemExit, match="changed after validation"):
        check()


def test_no_implicit_approval_or_staged_config(r):
    for flags in [["--config-root", "/tmp"], ["--verify", "--allow-restart"],
                  ["--cleanup-only", "--validate-content"], ["--record-current", "--wait-idle"]]:
        with pytest.raises(SystemExit):
            r.arguments([".", *flags])
    with pytest.raises(SystemExit, match="pending"):
        r.release_gate(r.arguments([".", "--allow-restart"]), False)
    for flags, validated in [([], True), (["--validate-content"], False)]:
        with pytest.raises(SystemExit, match="approval"):
            r.release_gate(r.arguments([".", *flags]), validated)
    r.release_gate(r.arguments([".", "--allow-restart", "--validate-content", "spark"]), False)
    r.release_gate(r.arguments([".", "--allow-restart"]), True)


def test_record_current_only_after_successful_tests_and_match(r, cfg, live, monkeypatch, tmp_path):
    state, plan = live
    args = r.arguments([str(tmp_path), "--record-current"])
    monkeypatch.setenv("KARSPARK_RELEASE_COMMIT", "a" * 40)
    monkeypatch.setattr(r, "ROOT", tmp_path)
    monkeypatch.setattr(r.Path, "cwd", lambda: tmp_path)
    monkeypatch.setattr(r.config, "load", lambda _: cfg)
    monkeypatch.setattr(r, "require_published", lambda *args: None)
    monkeypatch.setattr(r, "locked", lambda _: nullcontext(SimpleNamespace(poll=lambda: None)))
    monkeypatch.setattr(r, "remote", lambda *args: pytest.fail("unexpected remote mutation"))
    calls = []
    tags = r.image_tags(cfg)
    monkeypatch.setattr(r, "image_tags", lambda _: tags)
    monkeypatch.setattr(r, "record", lambda *args: calls.append("record"))
    monkeypatch.setattr(r.subprocess, "run", lambda args, **kwargs: calls.append(args[0]))
    monkeypatch.setattr(r, "verify_images", lambda *args: plan)
    state["files"][r.UNIT] = "old"
    with pytest.raises(SystemExit, match="Drift"):
        r.main(args)
    assert calls == [r.sys.executable]
    state["files"][r.UNIT] = plan["files"][r.UNIT]
    r.main(args)
    assert calls == [r.sys.executable, r.sys.executable, "record"]


def test_deploy_shell_refuses_dirty_main_and_other_branches(tmp_path):
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    deploy = scripts / "deploy.sh"
    shutil.copy2(REPO / "scripts/deploy.sh", deploy)

    def git(*args):
        subprocess.run(["git", "-C", tmp_path, *args], check=True, capture_output=True)

    def refused(reason):
        result = subprocess.run([deploy, "--record-current"], text=True, capture_output=True)
        assert result.returncode and reason in result.stderr

    git("init", "-b", "main")
    git("add", "scripts")
    git("-c", "user.name=Test", "-c", "user.email=test@example.org", "commit", "-m", "release")
    draft = tmp_path / "draft"
    draft.write_text("untracked")
    refused("clean main")
    git("add", "draft")
    refused("clean main")
    git("switch", "-c", "feature")
    refused("main checkout")
