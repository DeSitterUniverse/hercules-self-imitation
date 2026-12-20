"""Regression and protocol checks that need no BIOS, ROM or local training archive."""

import hashlib
import json
import random
import zlib
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from hercules.agent.moves import Move
from hercules.agent.policy import Controller, History, Vision
from hercules.agent.recover import follow_through, options
from hercules.agent.search import interaction_offsets
from hercules.agent.temporal import HISTORY, TemporalHead, advance, windows
from hercules.agent.world import World
from hercules.experiments.disturb import disturb
from hercules.experiments.diversify import choose_sites, ram_difference
from hercules.experiments.learning import Reference, fit
from hercules.experiments.ppo import advantages, clipped
from hercules.experiments.reference import KINDS
from hercules.experiments.reference import windows as sites
from hercules.experiments.transfer import first_split
from hercules.experiments.trials import Case, Episode, aggregate, cases, compare, logits
from hercules.sim import JUMP, LEFT, RIGHT


def test_recovery_budget_exercises_all_continuations():
    plans = list(options(random.Random(79)))
    assert len(plans) == len(set(plans)) == 44
    assert len({p[0] for p in plans[:11]}) == 11
    assert len({p[1:] for p in plans[:11]}) == 4
    assert len({p[1:] for p in plans}) == 4
    assert plans == list(options(random.Random(79)))
    assert plans != list(options(random.Random(37)))


def test_follow_through_measures_progress_after_the_interaction(tmp_path, monkeypatch):
    actor = SimpleNamespace(x=500, z=0, flag=0)
    objects = [actor, actor, SimpleNamespace(x=580, z=300, flag=0)]
    w = SimpleNamespace(x=700, z=0, finished=False, entities=objects)
    assert interaction_offsets(w) == [-200]
    start = SimpleNamespace(world=w, history=[])
    passed = SimpleNamespace(x=820, finished=False, health=80)

    def trial(job):
        i, source, plan = job
        assert source is start and plan[0].direction == LEFT
        assert plan[-1].direction == RIGHT and plan[-1].frames > plan[0].frames
        return [(w, plan[0], w), (w, plan[-1], passed)] if i == 1 else None

    search = SimpleNamespace(
        games=["a", "b"],
        pool=SimpleNamespace(map=map),
        folder=tmp_path,
        rng=random.Random(5),
        round=0,
        frames=0,
        expand=lambda *args: start,
        trial=trial,
    )
    monkeypatch.setattr("hercules.agent.recover.extend", lambda h, s: s)
    monkeypatch.setattr("hercules.agent.recover.snapshot", lambda g, end, h: (g, end))
    assert follow_through(search, start) == ("b", passed)
    assert search.round == 1 and search.frames > 0
    search.trial = lambda job: [(w, job[-1][-1], w)]
    assert follow_through(search, start) is None
    w.entities = []
    search.expand = None
    assert follow_through(search, start) is None


def test_variations_keep_one_valid_training_case_per_site():
    meta = dict(
        trace="trace",
        seed=4,
        anchors=[
            dict(step=i, split=split, stage=1, sha256="h", kind="wrong")
            for i, split in [(20, "train"), (40, "test"), (60, "train")]
        ],
    )
    ref = SimpleNamespace(meta=meta)
    candidate = dict(step=20, kind="delay", ticks=3, new_move=False, aligned=True)
    report = dict(
        trace="trace",
        reference_seed=4,
        cases=[
            candidate,
            dict(candidate, kind="wrong", ticks=9),
            dict(candidate, step=60, aligned=False),
            dict(candidate, step=60, new_move=True),
        ],
    )
    selected = choose_sites(ref, report, 57)
    assert len(selected) == 1 and selected[0].step == 20
    assert selected == choose_sites(ref, report, 57)
    with pytest.raises(ValueError, match="Mismatched"):
        choose_sites(ref, dict(report, reference_seed=5), 57)
    report["cases"].append(dict(candidate, step=40, ticks=6))
    with pytest.raises(ValueError, match="training"):
        choose_sites(ref, report, 57)


def test_ram_filter_replays_the_unmodified_branch_from_the_same_snapshot(tmp_path):
    case = Case(1, 1, "delay", 3, "hash")
    (tmp_path / "1.z").write_bytes(zlib.compress(b"start"))
    move = Move("move", RIGHT, 32)
    ref = SimpleNamespace(
        folder=tmp_path,
        meta=dict(horizon=2),
        controller=SimpleNamespace(actions=[move]),
        labels=[0] * 4,
    )
    actions = []
    states = iter([b"abcd", b"axcy", b"abcd", b"abcd"])
    game = SimpleNamespace(peek=lambda: next(states), resume=actions.append, step=actions.append)
    assert ram_difference(game, ref, case) == 2
    assert actions == [b"start", *[move.inputs()] * 3]
    assert ram_difference(game, ref, case) == 0


def test_handoff_finds_the_first_different_pad_command():
    left = Move("move", LEFT, 24)
    right = Move("move", RIGHT, 24)
    ref = SimpleNamespace(
        images=[0, 1, 2, 3],
        controller=SimpleNamespace(actions=[left]),
        labels=[0] * 4,
    )
    moves = iter([left, left, right, left])
    donor = SimpleNamespace(choose=lambda _: next(moves))
    assert first_split(ref, donor) == (2, right)
    assert next(moves) == left
    with pytest.raises(ValueError, match="no alternate"):
        first_split(ref, SimpleNamespace(choose=lambda _: left))


def test_controller_faults_preserve_ticks_and_trailing_release():
    original = ((RIGHT, 12), (JUMP, 10), (0, 13))
    assert disturb(original, "delay", 6) == ((0, 6), (RIGHT, 12), (JUMP, 10), (0, 7))
    assert disturb(original, "release", 6) == ((RIGHT, 12), (JUMP, 4), (0, 19))
    assert disturb(original, "wrong", 6) == ((LEFT, 6), (RIGHT, 6), (JUMP, 10), (0, 13))
    for kind in KINDS:
        for duration in (1, 3, 6, 9):
            fault = disturb(((LEFT, 6), (RIGHT, 6)), kind, duration)
            assert sum(n for _, n in fault) == 12
            assert all(n > 0 for _, n in fault)
    for kind, n in [("delay", 0), ("wrong", 35), ("other", 6)]:
        with pytest.raises(ValueError):
            disturb(original, kind, n)
    with pytest.raises(ValueError):
        disturb(((0, 12),), "release", 6)


def test_windows_are_seeded_and_disjoint_across_the_campaign():
    audit = json.loads(Path("results/campaign.json").read_text())
    screens = audit["trials"][0]["clear_screens"]
    plan = list(sites(screens, 115))
    assert plan == list(sites(screens, 115)) and plan != list(sites(screens, 999))
    assert all(a["stop"] - 1 + 8 < b["start"] for a, b in zip(plan, plan[1:], strict=False))
    anchors = [dict(**p, step=p["start"], sha256="hash") for p in plan]
    ref = SimpleNamespace(meta=dict(anchors=anchors))
    a, b = list(cases(ref, "train")), list(cases(ref, "test"))
    assert {c.stage for c in b} == {c.stage for c in a} == set(range(1, 11))
    assert {c.ticks for c in a} == {3, 9} and {c.ticks for c in b} == {6}
    assert not {c.step for c in a} & {c.step for c in b}
    assert len(list(cases(ref, "control"))) == len(anchors)


def test_recurrent_history_is_causal_and_padded_like_the_player():
    x = torch.arange(12 * 128).view(12, 128)
    batched = windows(x)
    history = None
    for i, feature in enumerate(x):
        history = advance(history, feature[None])
        assert torch.equal(history[0], batched[i])
        assert torch.equal(batched[i, -1], feature)
        assert torch.equal(batched[i, 0], x[max(0, i - HISTORY)])


def test_ppo_resets_advantages_and_clips_both_sides():
    rewards = torch.tensor([2.0, 1.0, 100.0])
    values = torch.tensor([0.5, 0.0, 1.0])
    assert torch.equal(
        advantages(rewards, values, [False, True, True], 1.0, 1.0), torch.tensor([2.5, 1.0, 99.0])
    )
    new = torch.tensor([1.6, 0.4]).log()
    assert clipped(new, torch.zeros(2), torch.tensor([1.0, -1.0])).item() == pytest.approx(-0.2)


def test_recovery_excludes_no_effect_death_and_transient_matches():
    case = Case(1, 1, "delay", 6, "hash")
    good = Episode(case, True, True, [False] * 5 + [True] * 3)
    data = aggregate(
        [
            good,
            replace(good, changed=False),
            replace(good, survived=False),
            replace(good, overrun=True),
            replace(good, matched=[True] * 7 + [False]),
        ]
    )
    assert data["trials"] == 5 and data["changed"] == 4
    assert data["aligned"] == 2 and data["recovered"] == 1
    assert data["survived"] == 3 and data["changed_survived"] == 2
    delayed = replace(good, changed=False, first_late_change=2)
    data = aggregate([delayed])
    assert not data["changed"] and not data["recovered"]
    assert data["delayed_changes"] == data["delayed_recoveries"] == 1


def test_identical_pixels_do_not_prove_unchanged_game_state():
    w = World(100, 9, 80, 3, None, (), (), bytes(12))
    row = {**w.engine(), **w.summary()}
    ref = SimpleNamespace(
        meta={"rows": [row]}, pixels=torch.zeros((2, 3, 48, 64), dtype=torch.uint8)
    )
    image = np.zeros((48, 64), np.uint8)
    assert compare(ref, 0, image, w) == (True, True, 3.0)
    assert compare(ref, 0, image, replace(w, health=20))[:2] == (True, False)
    assert compare(ref, 0, image + 1, w)[:2] == (False, False)


def test_exported_recurrent_player_matches_batched_inference(tmp_path):
    torch.manual_seed(1)
    net = Vision(2)
    head = TemporalHead(2)
    vocab = [("move", RIGHT, 40, 0), ("move", LEFT, 32, 0)]
    checkpoint = tmp_path / "recurrent.pt"
    torch.save(
        dict(
            format="vision-gru-v1",
            vocab=vocab,
            weights=net.state_dict(),
            temporal=head.state_dict(),
            scale=0.8,
        ),
        checkpoint,
    )
    controller = Controller(checkpoint)
    rng = np.random.default_rng(1989)
    pictures = rng.integers(0, 256, size=(20, 80, 112, 3), dtype=np.uint8)
    inputs = History()
    with torch.no_grad():
        x = torch.from_numpy(np.stack([inputs.state(image) for image in pictures]))
        z, _ = net.eval()(x)
        labels = logits(net, head, 0.8, windows(z)).argmax(1)
    assert [controller.choose(im) for im in pictures] == [controller.actions[i] for i in labels]
    with pytest.raises(ValueError, match="memory"):
        Controller(checkpoint, neural_only=False)


def test_recurrent_fit_rejects_test_site_and_preserves_clean_actions(tmp_path):
    net = Vision(2)
    with torch.no_grad():
        net.classify.weight.zero_()
        net.classify.bias.copy_(torch.tensor([0.02, 0.0]))
    source = tmp_path / "campaign.pt"
    torch.save(
        dict(
            format="vision-v1",
            vocab=[("move", 1, 20, 0), ("move", 2, 22, 0)],
            weights=net.state_dict(),
        ),
        source,
    )
    path = tmp_path / "reference.npz"
    meta = dict(
        model=hashlib.sha256(source.read_bytes()).hexdigest(),
        trace="trace",
        seed=42,
        anchors=[dict(step=1, split="test")],
        rows=[dict(move=dict(key="move", direction=1, hold=20))] * 12,
    )
    np.savez(path, images=np.zeros((12, 80, 112, 3), np.uint8), metadata=json.dumps(meta))
    reference = Reference(path, source)
    corrections = tmp_path / "corrections.pt"
    torch.save(dict(steps=[1], reference_seed=42, trace="trace"), corrections)
    saved = tmp_path / "head.pt"
    with pytest.raises(ValueError, match="held-out"):
        fit(reference, saved, corrections=corrections, epochs=1, threads=1)
    fit(reference, saved, epochs=1, threads=1)
    player = Controller(saved)
    assert all(player.choose(im).direction == 1 for im in reference.images)
