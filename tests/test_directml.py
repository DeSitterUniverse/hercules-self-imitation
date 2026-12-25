"""Check the default controller and optional Windows execution independently."""

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from hercules.agent import evaluate
from hercules.agent.__main__ import main
from hercules.agent.durations import extend
from hercules.agent.gpu import DirectML, Graph
from hercules.agent.moves import Move
from hercules.agent.policy import Controller, History
from hercules.agent.temporal import HISTORY
from hercules.agent.world_model import rgb
from hercules.experiments.rescue import collect, options, windows
from hercules.experiments.routes import split_press
from hercules.sim import LEFT, RIGHT

MODELS = ("campaign", "adapt", "latent")


def test_play_still_defaults_to_the_cpu_campaign(monkeypatch):
    calls = []

    def record(*args, **kwargs):
        calls.append((args, kwargs))

    monkeypatch.setattr(evaluate, "evaluate", record)
    main(["play"])
    main(["play", "--model", "checkpoints/latent.pt", "--gpu", "--headless"])
    (args, kwargs), (other, opts) = calls
    assert args[0] == "checkpoints/campaign.pt" and args[2] == 3244
    assert kwargs["speed"] == 1 and not kwargs["gpu"] and not kwargs["memory"]
    assert other[0] == "checkpoints/latent.pt" and opts["gpu"] and opts["speed"] is None


def test_cpu_does_not_need_onnx_and_gpu_rejects_fallback(monkeypatch):
    monkeypatch.setitem(sys.modules, "onnxruntime", None)
    policy = Controller("checkpoints/campaign.pt")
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


@pytest.mark.parametrize("model,search", [(m, True) for m in MODELS] + [("latent", False)])
@torch.inference_mode()
def test_exportable_graph_matches_regular_policy_with_history(model, search):
    policy = Controller(f"checkpoints/{model}.pt", lookahead=search)
    graph = Graph(policy).eval()
    history = History()
    earlier = torch.zeros(1, HISTORY, 128)
    views = np.random.default_rng(813).integers(0, 256, (12, 80, 112, 3), dtype=np.uint8)
    for step, im in enumerate(views):
        stack = torch.from_numpy(history.state(im)[None])
        result = graph(
            stack,
            earlier,
            torch.tensor([[[step == 0]]]),
            torch.from_numpy(rgb(im))[None],
            torch.tensor([policy.hist.recent[0]]),
        )
        if step < 8:
            _, features, scores = policy.observe(im)
            assert torch.allclose(features, result[0]) and torch.allclose(scores, result[1])
            assert policy.hist.recent == (-1, -1, -1)
        else:
            move = policy.choose(im)
            label = int(result[2].item()) if policy.planner else int(result[1].argmax())
            assert move == policy.actions[label]
        if policy.head is not None:
            earlier = policy.history[:, 1:]


def test_interrupted_press_preserves_the_release_and_training_split():
    move = Move("jump", RIGHT, 28)
    original = [move, Move("button", LEFT, 10), Move("move", LEFT, 12)]
    actions = extend(original)
    assert actions[: len(original)] == original and len(set(actions)) == len(actions)
    exact = Move("jump", RIGHT, 12)
    for greedy in (move, exact, original[1]):
        choices = options(move, 16, greedy)
        assert choices[0] == greedy and exact in choices
        assert len(set(choices)) == 3 and set(choices) <= set(actions)
    first, rest = split_press(move.inputs())
    assert first[0][1] == 12 and rest[1:] == move.inputs()[1:]
    assert first[0][0] == rest[0][0] == move.inputs()[0][0]
    assert sum(t for _, t in first + rest) == move.frames
    with pytest.raises(ValueError):
        split_press(((LEFT, 1),))
    anchors = [dict(stage=i, split=split) for i in range(1, 11) for split in ("train", "test")]
    allowed = windows(SimpleNamespace(meta=dict(anchors=anchors)))
    assert [a["stage"] for a in allowed] == [2, 3, 4, 5, 6, 7, 8, 10]
    assert all(a["split"] == "train" for a in allowed)


@pytest.mark.parametrize("teacher", ["latent", "branches"])
def test_practice_rejects_incompatible_teachers_before_emulation(tmp_path, teacher):
    ref = SimpleNamespace(meta={"seed": 115}, controller=Controller("checkpoints/campaign.pt"))
    with pytest.raises(ValueError, match="reference actions"):
        collect(ref, Path("checkpoints", f"{teacher}.pt"), tmp_path / "data", 1)
    assert not (tmp_path / "data").exists()


@pytest.mark.live
def test_parallel_directml_models_match_cpu_and_keep_history_private():
    ort = pytest.importorskip("onnxruntime")
    if "DmlExecutionProvider" not in ort.get_available_providers():
        pytest.skip("Requires Windows DirectML")
    images = np.random.default_rng(723).integers(0, 256, (18, 80, 112, 3), dtype=np.uint8)

    def run(name):
        path = f"checkpoints/{name}.pt"
        cpu = Controller(path)
        gpu = Controller(path, gpu=True)
        assert gpu.backend["provider"] == "DmlExecutionProvider" and not gpu.backend["cpu_fallback"]
        assert gpu.history is None
        for im in images[:8]:
            cpu.observe(im)
            gpu.observe(im)
        assert gpu.hist.recent == cpu.hist.recent == (-1, -1, -1)
        for i, im in enumerate(images[8:]):
            if name == "latent":
                cpu.lookahead = gpu.lookahead = i != 3
            assert cpu.choose(im) == gpu.choose(im)
            if gpu.head:
                assert np.allclose(cpu.history.numpy(), gpu.history.numpy(), atol=1e-5)
        return gpu

    with ThreadPoolExecutor(6) as pool:
        agents = list(pool.map(run, MODELS * 2))
    for a, b in zip(agents[:3], agents[3:], strict=True):
        assert a.session is b.session and a.hist is not b.hist
        assert a.hist.recent == b.hist.recent
