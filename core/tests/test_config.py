import shutil

import pytest

from karspark import config as cfgmod
from conftest import REPO


def test_repo_config_loads(cfg):
    assert cfg.sched.default_mode == "kardata"
    assert cfg.engine_for("kardata", "mistral-5-nano").slots == 32
    assert cfg.modes["text"].coding
    assert cfg.engine_for("content", "flux2-dev").id == "comfyui:comfy"
    assert cfg.mode_of_model("deepseek-v4.1-flash") == ["text"]
    assert cfg.media_engines("text") == []
    assert "seedvr2-7b" in cfg.capability_models("upscale_image")


def _copy(tmp_path):
    for d in ("recipes", "config"):
        shutil.copytree(REPO / d, tmp_path / d, ignore=shutil.ignore_patterns("bench", "*.md"))
    return tmp_path


def test_rejects_public_port_and_unpinned_image(tmp_path):
    root = _copy(tmp_path)
    p = root / "recipes/qwen3-0.6b/vllm.yaml"
    s = p.read_text().replace("-p 127.0.0.1:${PORT}:8000", "-p ${PORT}:8000")
    s = s.replace("vllm/vllm-openai@sha256:6ff5ff0ddf3658d2c2d677dac5ca2d4726ce0156b4371166d918181b210bd4bc", "vllm/vllm-openai:latest")
    p.write_text(s)
    with pytest.raises(cfgmod.ConfigError) as e:
        cfgmod.load(root)
    assert "127.0.0.1" in str(e.value) and "pin the image" in str(e.value)


def test_rejects_mode_over_memory(tmp_path):
    root = _copy(tmp_path)
    p = root / "config/modes.yaml"
    p.write_text(p.read_text().replace('"comfyui:comfy"]', '"comfyui:comfy", "qwen3-0.6b:vllm"]'))
    with pytest.raises(cfgmod.ConfigError, match="limit 115"):
        cfgmod.load(root)


def test_why_keeps_the_root_cause_ahead_of_the_tail():
    from karspark.engines import _why
    log = "\n".join(["    raise ValueError(", "(EngineCore pid=1) ERROR [core.py:9] ValueError: draft model needs 9 GiB"] +
                    [f"noise {i}" for i in range(300)] + ["RuntimeError: Engine core initialization failed"])
    out = _why(log)
    assert out.startswith("causes: ValueError: draft model needs 9 GiB | RuntimeError: Engine core")
    assert out.endswith("initialization failed")


def test_mia_coding_mode(cfg):
    from karspark.engines import render_run
    recipe = cfg.engine_for("text", "deepseek-v4.1-flash")
    assert tuple(cfg.modes["text"].engines) == (recipe.id,)
    assert recipe.slots == 4 and recipe.health == "/v1/models"
    assert cfg.mode_of_model("qwen3.8-flash") == []
    args = render_run(recipe, {"models": "/models", "engines": "/engines"})
    assert {"PARALLEL=4", "CONTEXT=1048576", "POOL_TOKENS=1048576", "HF_HUB_OFFLINE=1",
            "127.0.0.1:10024:8000", "DRAFTS=1", "ATTIC=0", "MEMORY_GUARD=1",
            "VISION=1", "MAX_TOKENS=131072"} <= set(args)
    for mount in ("assets", "sessions", "cache"):
        assert f"/engines/tensorfold-mia/r1-dspark/{mount}:/{mount}" in args
    assert "/models/llm/deepseek-v4.1-flash-prepared-r1-dspark:/prepared" in args
    assert not any("spark-attic" in arg or "TF_CUDA_CARVEOUT" in arg for arg in args)
    assert args[-1] == "karspark/tensorfold-mia:1214-r1"
    assert not any("docker.sock" in arg or "unconfined" in arg for arg in args)
