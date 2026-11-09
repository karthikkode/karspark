"""CPU regression: repeated pause/resume makes progress and matches upstream Euler output exactly."""
from pathlib import Path
from types import SimpleNamespace
import tempfile
import torch
from comfy.k_diffusion import sampling
import comfy.model_management
import comfy.model_sampling
from karspark_nodes import _sample_euler_steps, _load


def check_sampler():
    class Model:
        inner_model = SimpleNamespace(inner_model=SimpleNamespace(model_sampling=object()))

        def __call__(self, x, sigma, **kwargs):
            return x * 0.25

    model = Model()
    rf_model = Model()
    rf_model.inner_model = SimpleNamespace(
        inner_model=SimpleNamespace(model_sampling=object.__new__(comfy.model_sampling.CONST)),
        model_patcher=SimpleNamespace(get_model_object=lambda _: SimpleNamespace(noise_scale=1.0)))
    sigmas = torch.tensor([0.99, 0.75, 0.5, 0.25, 0.0])
    for fn, model in ((sampling.sample_euler, model), (sampling.sample_euler_ancestral, model),
                      (sampling.sample_euler_ancestral, rf_model)):
        x = torch.arange(8, dtype=torch.float32).reshape(1, 2, 2, 2)
        expected = fn(model, x.clone(), sigmas, extra_args={"seed": 42}, disable=True)
        with tempfile.TemporaryDirectory() as d:
            flag, state = Path(d) / "PAUSE", Path(d) / "state.pt"
            # Pause on every step: the old callback checkpoint could repeat the same step forever.
            flag.touch()
            start = 0
            while start < len(sigmas) - 1:
                try:
                    result = _sample_euler_steps(fn, model, x, sigmas, {"seed": 42}, None, {},
                                                 start, flag, state, lambda *_: None)
                    break
                except comfy.model_management.InterruptProcessingException:
                    saved = _load(state)
                    assert saved["step"] == start + 1
                    start, x = saved["step"], saved["x"]
            torch.testing.assert_close(result, expected, rtol=0, atol=0)
        print(f"OK   {fn.__name__} pause progress and exact output")
