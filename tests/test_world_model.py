"""Contracts for counterfactual training, latent search and route comparisons."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from hercules.agent.dataset import file_hash
from hercules.agent.moves import Move
from hercules.agent.policy import Controller
from hercules.agent.world_model import DEPTH, FORMAT, WIDTH, WorldModel, decide, discount, select
from hercules.experiments.branches import RESERVED, practice, proposals, timing_practice
from hercules.experiments.routes import ROUTES
from hercules.experiments.world_training import (
    Replay,
    calibrate,
    contrasts,
    features,
    rank_moves,
    returns,
    unroll,
    validate,
)
from hercules.sim import LEFT, RIGHT


@pytest.fixture
def world():
    torch.manual_seed(107)
    torch.set_num_threads(1)
    actions = [Move("move", RIGHT, n) for n in (12, 16, 20, 32, 40, 44, 48)]
    actions.extend([Move("jump", LEFT, 22), Move("button", LEFT, 8)])
    return WorldModel(actions), actions


def test_held_out_stages_are_not_used_for_counterfactual_training(tmp_path):
    ref = SimpleNamespace(
        meta=dict(
            trace="test",
            seed=1,
            anchors=[
                dict(
                    step=10 * i,
                    stage=i,
                    kind="delay",
                    split="train" if i != 2 else "test",
                    sha256="x",
                )
                for i in range(1, 11)
            ],
        )
    )
    assert {r.stage for r in ROUTES} == set(RESERVED)
    jobs = practice(ref)
    assert {j.stage for j in jobs} == {3, 4, 5, 6, 7, 8, 10}
    assert all(c.ticks == 9 for c in jobs)
    teacher = tmp_path / "test.pt"
    teacher.write_bytes(b"prior")
    report = dict(
        protocol="branch-outcomes-v1",
        reference="test",
        seed=1,
        prior=file_hash(teacher),
        reserved=[1, 9],
        width=4,
        trials=[
            dict(step=c.step, kind=c.kind, stage=c.stage, ticks=c.ticks, rank=k)
            for c in jobs
            for k in range(4)
        ],
    )
    validate(ref, teacher, report)
    report["trials"][0].update(stage=9, step=90)
    with pytest.raises(ValueError, match="held-out"):
        validate(ref, teacher, report)


def test_branch_teacher_and_search_include_a_distinct_timing_variant(world):
    model, actions = world
    scores = torch.tensor([[12.0, -8.0, 2.0, 6.0, 5.0, 3.0, 1.0, 4.0, 7.0]])
    assert proposals(actions, scores[0]) == [0, 1, 8, 3]
    root = model.candidates(scores)[0].tolist()
    assert root[0] == 0 and root[-1] == 1
    assert len(set(root)) == WIDTH
    assert actions[root[-1]].direction == actions[0].direction


def test_timing_practice_only_shortens_the_first_press(monkeypatch):
    from hercules.experiments import branches
    from hercules.experiments.trials import Case

    actions = [
        Move("jump", RIGHT, 42),
        Move("jump", RIGHT, 28),
        Move("jump", LEFT, 30),
        Move("jump", RIGHT, 10),
    ]
    cases = [Case(step, 2, "wrong", 9, "") for step in (10, 20)]
    ref = SimpleNamespace(
        controller=SimpleNamespace(actions=actions),
        labels=[0] * 21,
        meta={"trace": "test"},
    )
    audit = dict(trace="test", clear_screens=[{"step": 1}, {"step": 100}])
    monkeypatch.setattr(branches, "practice", lambda ref: cases)
    monkeypatch.setattr(branches, "clean_trial", lambda ref: audit)
    ((case, label),) = timing_practice(ref)
    assert (case.step, case.kind, case.ticks, label) == (20, "partial", 14, 1)
    before = actions[0].inputs()
    remaining = actions[label].inputs()
    assert remaining[1:] == before[1:]
    assert remaining[0] == (before[0][0], before[0][1] - case.ticks)


def test_returns_use_elapsed_time_and_confirmed_outcome():
    actions = [Move("move", RIGHT, 30), Move("move", LEFT, 120)]
    reward, values = returns(actions, [0, 10], "clear")
    assert reward.tolist() == [0, 1]
    assert values.tolist() == pytest.approx([discount(30), 1])
    assert discount(120) == pytest.approx(discount(30) ** 4)
    assert returns(actions, [0, 0], "death")[1].tolist() == pytest.approx([-discount(30), -1])
    assert returns(actions, [0, 0], "limit")[0].tolist() == [0.0, 0.0]


def test_search_uses_counterfactual_values_and_halves_the_frontier(world):
    model, actions = world
    sizes = []

    def count_inputs(module, args):
        sizes.append(args[0].size(0))

    model.cell.register_forward_pre_hook(count_inputs)
    with torch.no_grad():
        latent = torch.randn(2, 384)
        prior = torch.randn(2, len(actions))
        plan = model.imagine(latent, prior)
        assert sizes == [12, 6, 4] and DEPTH == 3
        assert torch.equal(select(plan, 0, 0), prior.argmax(1))
        assert torch.isfinite(plan[-1]).all()
        assert torch.all(plan[-1].std(dim=1) > 0)
    supplied = (
        torch.tensor([[5, 1]]),
        torch.tensor([[0.7, 0.6]]),
        torch.tensor([[0.1, 0.1]]),
        torch.tensor([[-0.4, 0.3]]),
    )
    assert select(supplied, 0, 1).item() == 1
    assert select(supplied, *calibrate(supplied, torch.tensor([5]))).item() == 5


def test_no_search_always_bypasses_latent_transitions(world, monkeypatch):
    model, actions = world

    def invalid(*args):
        raise AssertionError("Search disabled")

    monkeypatch.setattr(model, "transition", invalid)
    move = decide(
        model,
        np.zeros((80, 112, 3), np.uint8),
        torch.zeros(1, 7, 128),
        -1,
        torch.arange(len(actions)).float()[None],
        (0.0, 9.0),
        lookahead=False,
    )
    assert move == len(actions) - 1


def test_branch_inputs_match_streaming_history_and_exclude_future_views():
    policy = Controller("checkpoints/adapt.pt")
    views = np.random.default_rng(115).integers(0, 256, (14, 80, 112, 3), dtype=np.uint8)
    ref = SimpleNamespace(images=views[:10], network=policy.network)
    ctx = features(ref, 9, views[10:])
    assert ctx.shape == (4, 7, 128)
    for i, im in enumerate(views):
        policy.observe(im)
        if i >= 10:
            assert torch.allclose(ctx[i - 10], policy.history[0], atol=1e-5)
    assert policy.hist.recent == (-1, -1, -1)


def test_multistep_losses_stop_at_terminal_and_reject_unpaired_inputs(world):
    model, _ = world
    data = Replay(
        pixels=torch.zeros(4, 72, 96, 3, dtype=torch.uint8),
        context=torch.zeros(4, 7, 128),
        previous=torch.full((4,), -1),
        actions=torch.arange(4),
        rewards=torch.tensor([-1.0, 1.0, 0.0, -1.0]),
        returns=torch.tensor([-1.0, 1.0, 0.0, -1.0]),
        success=torch.tensor([False, True, False, False]),
        settled=torch.tensor([True, True, False, True]),
        future=torch.randn(4, 128),
        remaining=torch.ones(4, dtype=torch.long),
    )
    ids = torch.arange(4)
    groups = contrasts(data, ids)
    assert groups.tolist() == [[0, 1, 2, 3]]
    loss = unroll(model, data, ids) + rank_moves(model, data, groups)
    loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is not None for p in model.parameters())
    with pytest.raises(ValueError, match="differ"):
        contrasts(replace(data, previous=ids), ids)


def test_checkpoint_uses_the_full_model_from_pixels_only(tmp_path):
    path = Path("checkpoints/adapt.pt")
    prior = Controller(path)
    model = WorldModel(prior.actions)
    trainable = sum(p.numel() for p in model.parameters())
    frozen = sum(p.numel() for m in (prior.network, prior.head) for p in m.parameters())
    assert 3_000_000 <= trainable < trainable + frozen <= 5_000_000
    pack = torch.load(path, map_location="cpu", weights_only=True)
    pack.update(format=FORMAT, world_model=model.state_dict(), planning_weights=(0.0, 0.0))
    target = tmp_path / "plan.pt"
    torch.save(pack, target)
    agent = Controller(target)
    rng = np.random.default_rng(7)
    for _ in range(4):
        picture = rng.integers(0, 256, (80, 112, 3), dtype=np.uint8)
        assert agent.choose(picture) == prior.choose(picture)
    assert agent.overrides == 0
    with pytest.raises(ValueError, match="planning checkpoint"):
        Controller(path, lookahead=False)


@pytest.mark.parametrize("default", [False, True])
def test_power_on_intervention_changes_only_one_decision(tmp_path, monkeypatch, default):
    from hercules.experiments import routes

    views = np.zeros((9, 80, 112, 3), dtype=np.uint8)
    path = tmp_path / "test.npz"
    # No saved state in this archive. Only live observations can be used.
    np.savez(path, images=views)
    point = dict(name="test", sha256=file_hash(path), start={"t": 100})
    game = SimpleNamespace(forward_only=True, last_image=views[-1], frame=100)
    executed = []

    def step(action):
        executed.append(action)
        game.frame += action[0][1]
        return SimpleNamespace(health=100), None

    def measure(game):
        return SimpleNamespace(
            frame=game.frame,
            level=1,
            health=100,
            lives=3,
            summary=lambda: {"t": game.frame},
            engine=lambda: {},
        )

    game.step = step
    controller = SimpleNamespace(
        observe=lambda image: None,
        planner=True,
        overrides=0,
        choose=lambda image: Move("move", RIGHT if controller.lookahead else LEFT, 20),
    )
    monkeypatch.setattr(routes, "Controller", lambda model, lookahead, gpu: controller)
    monkeypatch.setattr(routes, "measure", measure)
    monkeypatch.setattr(routes, "outcome", lambda *args: "death" if len(executed) == 3 else None)
    row = routes.assess(
        game, tmp_path, Path("test.pt"), point, tmp_path, 1, default, live_views=views, swap_at=1
    )
    usual, swapped = (RIGHT, LEFT) if default else (LEFT, RIGHT)
    assert [action[0][0] for action in executed] == [usual, swapped, usual]
    assert row["lookahead"] == default and row["intervention"]["lookahead"] != default
    assert row["intervention"]["frame"] == 120 and row["frames"] == 60
    assert row["intervention"]["action"] == executed[1]
    with pytest.raises(ValueError, match="Power-on views"):
        routes.assess(
            game, tmp_path, Path("test.pt"), point, tmp_path, 1, default, live_views=views + 1
        )
