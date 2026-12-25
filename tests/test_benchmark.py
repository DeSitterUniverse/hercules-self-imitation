"""Check handoff isolation, mode-specific auditing and CLI constraints without a ROM."""

import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest

from hercules.agent import DEFAULT_MODEL
from hercules.agent.__main__ import main
from hercules.agent.audit import audit
from hercules.agent.dataset import file_hash
from hercules.experiments import routes, stages
from hercules.experiments.benchmark import summarize_routes
from hercules.sim import LEFT, RIGHT


def test_route_fixture_has_unique_and_reachable_interruptions():
    fixture = json.loads(routes.FIXTURE.read_text())
    ref = SimpleNamespace(meta=dict(trace=fixture["reference"], seed=115))
    points = []
    for route in routes.routes(ref):
        offsets = set()
        for p in route["starts"]:
            assert p["offset"] not in offsets
            offsets.add(p["offset"])
            if p["elapsed"]:
                command = route["actions"][p["offset"]]
                first, rest = routes.split_press(command, p["elapsed"])
                assert first[0][0] == rest[0][0] == command[0][0]
                assert sum(t for _, t in first + rest) == sum(t for _, t in command)
            points.append(dict(p, stop="death"))
    assert len({p["name"] for p in points}) == len(points) == 55
    counts = summarize_routes(points)
    assert {k: v["starts"] for k, v in counts.items()} == {
        "old": 19,
        "fresh": 12,
        "mid": 12,
        "extra": 12,
        "total": 55,
    }
    ref.meta["seed"] = 42
    with pytest.raises(ValueError, match="reference seed"):
        routes.routes(ref)
    with pytest.raises(ValueError, match="inside"):
        routes.split_press(((LEFT, 6), (RIGHT, 12)), 6)


def test_handoff_validates_all_nine_images_and_state(monkeypatch):
    world = SimpleNamespace(summary=lambda: {"t": 42}, engine=lambda: {"level": 1})
    monkeypatch.setattr(routes, "measure", lambda _: world)
    images = np.zeros((9, 80, 112, 3), dtype=np.uint8)
    h = hashlib.sha256(images.tobytes())
    h.update(json.dumps({"level": 1, "t": 42}, sort_keys=True).encode())
    point = dict(name="case", state=h.hexdigest())
    routes.check_start(None, point, images)
    images[0, 0, 0, 0] = 3
    with pytest.raises(ValueError, match="Changed handoff"):
        routes.check_start(None, point, images)
    images.fill(0)
    world.summary = lambda: {"t": 43}
    with pytest.raises(ValueError, match="Changed handoff"):
        routes.check_start(None, point, images)


def test_restored_controller_sees_verified_view_then_new_emulator_output(monkeypatch):
    seen = []
    first = np.zeros((80, 112, 3), np.uint8)
    second = np.full_like(first, 42)
    world = SimpleNamespace(frame=30, lives=3, health=80, level=1, mode=1)
    game = SimpleNamespace(last_image=None)

    def step(action):
        world.frame += action[0][1]
        return SimpleNamespace(health=world.frame < 42), None

    def choose(image):
        seen.append(image)
        return SimpleNamespace(frames=6, inputs=lambda: ((RIGHT, 6),))

    monkeypatch.setattr(stages, "measure", lambda _: world)
    monkeypatch.setattr(stages, "picture", lambda _: second)
    game.step = step
    row, _ = stages.continuation(game, {"test": SimpleNamespace(choose=choose)}, 1, image=first)
    assert row["stop"] == "death" and row["frames"] == 12
    assert len(seen) == 2 and seen[0] is first and seen[1] is second


def test_one_checkpoint_does_not_allow_mixing_mode_reports(tmp_path):
    from pathlib import Path

    stamp = file_hash(Path(DEFAULT_MODEL))
    meta = dict(checkpoint=stamp, forward_only=True, memory=False)
    (tmp_path / "summary.json").write_text(json.dumps(dict(meta, mode="classic", trials=1)))
    trial = tmp_path / "trial-000"
    trial.mkdir()
    (trial / "report.json").write_text(json.dumps(dict(meta, mode="adaptive", trial=0)))
    with pytest.raises(ValueError, match="Policy mode differs"):
        audit(DEFAULT_MODEL, tmp_path, [])


@pytest.mark.parametrize("flag", ["--boot-point", "--boot-step"])
def test_power_on_checks_require_an_explicit_compatible_suite(flag, tmp_path):
    with pytest.raises(SystemExit):
        main(["benchmark", str(tmp_path / "unused"), flag, "270"])
    assert not (tmp_path / "unused").exists()
