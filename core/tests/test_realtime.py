from pathlib import Path

from karspark import config as cfgmod

REPO = Path(__file__).resolve().parents[2]


def test_coldcall_mode_and_tier_validate():
    cfg = cfgmod.load(REPO)
    assert "coldcall" in cfg.modes
    assert cfg.modes["coldcall"].engines == ("voice:voice",)
    recipe = cfg.recipes["voice:voice"]
    assert recipe.kind == "media"
    assert "asr" in recipe.capabilities
    tier = cfg.tiers["coldcall"]
    assert tier.mode_change == "immediate"
    assert tier.preempt is True
    total = sum(cfg.recipes[r].memory_gib for r in cfg.modes["coldcall"].engines)
    assert total <= 115


def test_realtime_module_imports():
    from karspark.api_realtime import voice_ready

    assert callable(voice_ready)
