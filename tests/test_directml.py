"""Ensure the two modes of a single file remain independent on CPU and DirectML."""

import sys
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from hercules.agent import DEFAULT_MODEL, MODES, evaluate
from hercules.agent.__main__ import main
from hercules.agent.gpu import DirectML, Graph
from hercules.agent.policy import Controller, History
from hercules.agent.temporal import HISTORY


def test_play_defaults_to_classic_and_supports_adaptive(monkeypatch):
    calls = []

    def record(*args, **kwargs):
        calls.append((args, kwargs))

    monkeypatch.setattr(evaluate, "evaluate", record)
    main(["play"])
    main(["play", "--mode", "adaptive", "--gpu", "--headless"])
    (args, kwargs), (other, opts) = calls
    assert args[0] == other[0] == "checkpoints/adapt.pt"
    assert args[2] == other[2] == 3244
    assert kwargs["speed"] == 1 and not kwargs["gpu"] and kwargs["mode"] == "classic"
    assert opts["gpu"] and opts["speed"] is None and opts["mode"] == "adaptive"
    with pytest.raises(ValueError, match="mode"):
        Controller(DEFAULT_MODEL, mode="unknown")


def test_cpu_does_not_need_onnx_and_gpu_rejects_fallback(monkeypatch):
    monkeypatch.setitem(sys.modules, "onnxruntime", None)
    policy = Controller(DEFAULT_MODEL)
    assert policy.backend is None and policy.session is None
    with pytest.raises(RuntimeError, match="--extra gpu"):
        DirectML(policy)
    monkeypatch.setitem(
        sys.modules,
        "onnxruntime",
        SimpleNamespace(get_available_providers=lambda: ["CPUExecutionProvider"]),
    )
    with pytest.raises(RuntimeError, match="unavailable"):
        DirectML(policy)


@pytest.mark.parametrize("mode", MODES)
@torch.inference_mode()
def test_exportable_graph_matches_regular_policy_with_history(mode):
    policy = Controller(DEFAULT_MODEL, mode=mode)
    graph = Graph(policy).eval()
    history = History()
    earlier = torch.zeros(1, HISTORY, 128)
    views = np.random.default_rng(813).integers(0, 256, (12, 80, 112, 3), dtype=np.uint8)
    for step, im in enumerate(views):
        stack = torch.from_numpy(history.state(im)[None])
        feature, scores = graph(stack, earlier, torch.tensor([[[step == 0]]]))
        assert torch.allclose(policy.observe(im), scores, atol=1e-5)
        if mode == "adaptive":
            if step == 0:
                earlier = feature[:, None].expand(-1, HISTORY, -1)
            earlier = torch.cat((earlier[:, 1:], feature[:, None]), dim=1)
            assert torch.equal(policy.history[:, 1:], earlier)
        else:
            assert policy.history is None and policy.head is None


@pytest.mark.live
def test_directml_shares_only_the_graph_for_the_same_mode():
    ort = pytest.importorskip("onnxruntime")
    if "DmlExecutionProvider" not in ort.get_available_providers():
        pytest.skip("Requires Windows DirectML")
    images = np.random.default_rng(723).integers(0, 256, (18, 80, 112, 3), dtype=np.uint8)

    def run(mode):
        cpu = Controller(DEFAULT_MODEL, mode=mode)
        gpu = Controller(DEFAULT_MODEL, mode=mode, gpu=True)
        assert gpu.backend["provider"] == "DmlExecutionProvider" and not gpu.backend["cpu_fallback"]
        assert gpu.history is None
        for im in images[:8]:
            cpu.observe(im)
            gpu.observe(im)
        for im in images[8:]:
            assert cpu.choose(im) == gpu.choose(im)
            if gpu.head:
                assert np.allclose(cpu.history.numpy(), gpu.history.numpy(), atol=1e-5)
        return gpu

    with ThreadPoolExecutor(4) as pool:
        classic, adaptive, other_classic, other_adaptive = pool.map(run, MODES * 2)
    assert classic.session is not adaptive.session
    assert classic.session is other_classic.session and classic.hist is not other_classic.hist
    assert adaptive.session is other_adaptive.session
    assert adaptive.history is not other_adaptive.history
