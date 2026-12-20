"""Tests for campaign-specific accounting, exploration and deployment."""

import json
import random
import struct
from dataclasses import replace

import numpy as np
import pytest

from hercules.agent.arena import Skills
from hercules.agent.evaluate import progress
from hercules.agent.moves import JUMP, LEFT, RIGHT, Move
from hercules.agent.world import BASE, Object, World, decode


def test_effect_pointer_does_not_lose_player_and_display_is_separate():
    ram = bytearray(2**21)
    ram[0x34F1A] = 1
    struct.pack_into("<HH", ram, 0x74718, 37, 255)
    for addr, pointer in [(0x748F0, 0x2000), (0x74930, 0x2000), (0x2000 + 104, 0x2300)]:
        struct.pack_into("<I", ram, addr, BASE + pointer)
    for addr, kind in [(0x2000, 9), (0x2300, 1)]:
        struct.pack_into("<H", ram, addr + 46, kind)
    w = decode(ram, 110)
    assert w.hero and w.hero.addr == 0x2300
    assert w.gauge == 255 and w.displayed == 37
    ram[0x34F1A] = 4
    assert decode(ram, 120).gauge == 0


def test_delayed_credit_reuses_relative_approach_and_reflects_inputs():
    agent = Skills()
    agent.learn(
        [
            dict(context=[13, 2, 0, 0], move=["jump", RIGHT, 36, 0], meters=[50, 50]),
            dict(context=[13, 0, 2, 0], move=["move", JUMP, 42, 0], meters=[50, 30]),
            dict(context=[13, 0, 0, 0], move=["move", 0, 54, 0], meters=[30, 25]),
        ]
    )
    assert len(agent.examples) == 2
    hero = Object(12, 1, 100, 100, 0, 0, 0, 0, 0)
    foe = replace(hero, addr=24, kind=13, x=0)
    w = World(10, 4, 128, 3, hero, (foe,), (foe,), bytes(12))
    assert agent.proposal(w, random.Random(3)) == (Move("jump", LEFT, 36), Move("move", JUMP, 42))
    assert agent.proposal(replace(w, targets=(replace(foe, kind=12),)), random.Random(3)) is None


def test_completion_requires_consecutive_score_then_live_next_stage():
    base = dict(step=0, level=1, hp=128, mode=1, scene=4, loading=0, lives=3)
    result = dict(base, step=10, mode=4, scene=1)
    loaded = dict(base, step=11, level=2, mode=3)
    assert progress([base, loaded])["advanced"] == []
    partial = progress([base, result, dict(loaded, loading=1)])
    assert partial["advanced"] == [] and partial["unconfirmed_result"] == 1
    assert progress([base, result, loaded, dict(loaded, step=12, lives=2)]) == dict(
        advanced=[1], unconfirmed_result=None, life_drops=[12]
    )


def test_export_does_not_depend_on_training_images_or_sequences(tmp_path):
    import torch

    from hercules.agent.policy import Controller, export, train

    data = tmp_path / "x.npz"
    image = np.full((80, 112, 3), 90, dtype=np.uint8)
    np.savez(data, images=np.stack([image] * 4), actions=json.dumps([["jump", LEFT, 36, 0]] * 4))
    source = tmp_path / "x.pt"
    deployed = tmp_path / "deploy.pt"
    train([data], source, epochs=1, threads=1)
    export(source, deployed)
    model = torch.load(deployed, weights_only=True)
    assert not set(model) & {"pixels", "visual", "recent", "labels", "runs"}
    assert Controller(deployed).choose(image) == Move("jump", LEFT, 36)
    with pytest.raises(ValueError, match="memory"):
        Controller(deployed, neural_only=False)


def test_new_game_waits_for_playability_after_scene_transition(monkeypatch):
    from types import SimpleNamespace

    from hercules.agent.world import new_game
    from hercules.sim import START

    class Console:
        frame = 0
        inputs = []

        def step(self, action):
            self.inputs.append(action)
            self.frame += sum(n for _, n in action)
            return SimpleNamespace(scene=252), None

    g = Console()
    monkeypatch.setattr(
        "hercules.agent.world.measure", lambda g: SimpleNamespace(hero=g.frame >= 300, health=128)
    )
    assert new_game(g).hero
    assert g.inputs == [((START, 6), (0, 114)), ((0, 180),)]
    with pytest.raises(ValueError):
        new_game(g)


def test_nonconsecutive_engine_numbers_and_scene_zero_are_valid():
    base = dict(step=-1, level=1, hp=128, mode=1, scene=252, loading=0, lives=3)
    events = [base]
    for a, b in [(1, 2), (2, 3), (3, 5), (5, 4)]:
        events.append(dict(base, step=len(events), level=a, mode=4, scene=1))
        events.append(dict(base, step=len(events), level=b, mode=1, scene=0))
    assert progress(events)["advanced"] == [1, 2, 3, 5]


def test_health_retry_stays_on_current_lane_after_encounters():
    from hercules.agent.repair import vulnerable_section

    path = [
        dict(x=i * 70, z=128, t=i * 30, hp=h, lives=3)
        for i, h in enumerate([100, 100, 85, 84, 25, 20])
    ]
    assert vulnerable_section(path) == 1
    path[-2]["meters"] = [10, 0]
    assert vulnerable_section(path) is None
    del path[-2]["meters"]
    path[-2]["z"] = 0
    assert vulnerable_section(path) is None


def test_skill_learning_starts_at_measured_damage():
    from hercules.agent.practice import combinations, successes
    from hercules.sim import SWORD

    rows = [dict(x=25, z=0, move=["move", 0, 12, 0])]
    for button in [RIGHT | JUMP, SWORD, 0]:
        rows.append(dict(x=30, z=0, move=["move", button, 30, 0], meters=[50, 50]))
    assert successes(rows) == []
    rows[-1]["meters"] = [50, 39]
    assert (Move("move", JUMP, 30), Move("move", SWORD, 30)) in combinations(rows)
    rows.append(dict(x=31, z=0, move=["move", 0, 32, 0], meters=[39, 20]))
    assert successes(rows)[0].moves[-1].hold == 30


def test_alternate_score_scene_still_needs_new_playable_stage():
    initial = dict(step=-1, level=1, hp=80, mode=1, scene=5, loading=0, lives=4)
    loading = dict(initial, mode=4, scene=64, step=1)
    score = dict(loading, scene=0, step=2)
    next_game = dict(initial, level=2, step=3)
    assert not progress([initial, loading, next_game])["advanced"]
    assert progress([initial, loading, score, next_game])["advanced"] == [1]


def test_reward_spacing_is_fitted_from_observations():
    from hercules.agent.regularity import fit_sites, pattern

    assert fit_sites([70, 80, 90, 100]) is None
    assert fit_sites([120, 590]) is None
    assert fit_sites([100, 500, 1300, 1700]) == (400, 100)
    history = []
    for x in [100, 500, 1300, 1700]:
        for i in range(7):
            history.append(
                dict(x=x, anim=8, move=["jump", LEFT, 10, 0], meters=[100, 80 if i == 6 else 100])
            )
    grid = pattern(history)
    assert grid.target(810, 0) == 900
    assert all(site not in grid.occupied for site in grid.candidates(1400))
    assert grid.propose(880, 900, random.Random(1)) == Move("jump", LEFT, 10)
    history.append(dict(x=1700))
    assert pattern(history) is None


def test_spacing_in_a_loop_uses_short_direction():
    from hercules.agent.regularity import Pattern

    grid = Pattern(250, 70, (320, 570, 820), (), (), circumference=1000)
    goal = grid.target(975, 0)
    assert grid.difference(goal, 975) == 95
    assert grid.difference(975, goal) == -95


def test_scroll_learner_shortens_repeatedly_fatal_options(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from hercules.agent.endurance import endurance
    from hercules.agent.search import Node

    durations = []

    def advance(search, node, horizon):
        durations.append(horizon)
        if node.world.frame + horizon > 120 and horizon >= 96:
            return None
        return Node(replace(node.world, frame=node.world.frame + horizon), b"", [], None)

    monkeypatch.setattr("hercules.agent.endurance.step", advance)
    runner = SimpleNamespace(
        folder=tmp_path, round=1, rng=random.Random(53), checkpoint=lambda n: None
    )
    start = Node(World(0, 0, 100, 3, None, (), (), bytes(12), mode=3), b"", [], None)
    final = endurance(runner, start, limit=7)
    assert durations[:2] == [96, 96] and max(durations[2:]) < 96
    assert final.world.frame > 120


def test_victory_requires_ten_results_and_both_cards_in_order():
    base = dict(step=-1, level=1, hp=128, mode=1, scene=252, loading=0, lives=3)
    events = [base]
    for i in range(1, 10):
        events.append(dict(base, step=len(events), level=i, mode=4, scene=0))
        events.append(dict(base, step=len(events), level=i + 1, mode=1))
    result = dict(base, step=20, level=10, mode=4, scene=0)
    credits = dict(result, step=21, card="credits")
    ending = dict(result, step=22, card="the_end")
    for suffix in [
        [credits, ending],
        [result, ending],
        [result, credits],
        [result, ending, credits],
    ]:
        assert "the_end" not in progress(events + suffix)
    account = progress(events + [result, credits, ending])
    assert account["advanced"] == list(range(1, 11))
    assert account["the_end"] == 22 and account["credits"] == 21
    assert "the_end" not in progress(events[2:] + [result, credits, ending])


def test_end_card_is_not_inferred_from_color_or_engine_mode():
    from types import SimpleNamespace

    from hercules.agent.ending import card

    w = SimpleNamespace(mode=4)
    for value in [0, 190, 255]:
        assert card(w, np.full((240, 350, 3), value, np.uint8)) is None


def test_multi_action_targets_depend_on_views_and_not_labels_from_other_states():
    import torch

    from hercules.agent.policy import alternatives, separation

    images = torch.tensor([[1], [1], [2], [2]])
    targets = torch.tensor([0, 1, 2, 2])
    soft = alternatives(images, targets, 3)
    assert soft.tolist() == [[0.5, 0.5, 0], [0.5, 0.5, 0], [0, 0, 1], [0, 0, 1]]
    logits = torch.tensor([[7.0, 6.9, 1], [7.0, 6.9, 1], [1.0, 0, 5], [1.0, 0, 5]])
    margin = separation(logits, soft > 0)
    assert 0.1 < margin < 4
    assert torch.equal(logits >= logits.amax(1, keepdim=True) - margin, soft > 0)
    logits[-1, 0] = 8
    assert separation(logits, soft > 0) == 0


def test_audit_checks_elapsed_frames_and_rejects_retrieval(tmp_path):
    from hercules.agent.audit import check_trace

    boot = dict(t=4500, step=-1, level=1, hp=128, mode=1, scene=252, loading=0, lives=3)
    move = dict(key="move", direction=RIGHT, hold=64, lead=0)
    row = dict(boot, t=4564, step=0, move=move)
    report = dict(
        memory=False,
        forward_only=True,
        events=[boot],
        actions=1,
        frames=4564,
        last=dict(t=4564),
        progress=progress([boot, row]),
        won=False,
    )
    assert check_trace(report, [row], tmp_path) == [["move", RIGHT, 64, 0]]
    with pytest.raises(ValueError, match="Discontinuity"):
        check_trace(report, [dict(row, t=4565)], tmp_path)
    with pytest.raises(ValueError, match="neural-only"):
        check_trace(dict(report, memory=True), [row], tmp_path)


def test_audit_waits_for_visible_score_and_counts_it_once(tmp_path, monkeypatch):
    from hashlib import sha256

    import cv2

    from hercules.agent import ending
    from hercules.agent.audit import clear_screens

    image = np.zeros((240, 350, 3), dtype=np.uint8)
    rows = [dict(step=i, t=8 * i, level=2, mode=4) for i in range(4)]
    assert cv2.imwrite(str(tmp_path / "event-0.png"), image)
    assert clear_screens(rows, tmp_path) == []
    image[12:38, 88:276] = (255, 110, 0)
    digest = sha256(image[12:38, 88:276].tobytes()).hexdigest()
    monkeypatch.setattr(ending, "LEVEL_COMPLETE", digest)
    for step in (2, 3):
        assert cv2.imwrite(str(tmp_path / f"event-{step}.png"), image[:, :, ::-1])
    assert clear_screens(rows, tmp_path) == [dict(level=2, step=2, frame=16)]


def test_seed_only_changes_choices_inside_learned_margin(tmp_path):
    import torch

    from hercules.agent.policy import Controller, Vision

    actions = [Move("move", LEFT, 24), Move("move", RIGHT, 24), Move("move", JUMP, 12)]
    net = Vision(3)
    with torch.no_grad():
        net.classify.weight.zero_()
        net.classify.bias.copy_(torch.tensor([3.0, 2.9, -1.0]))
    model = tmp_path / "choices.pt"
    from dataclasses import astuple

    torch.save(
        dict(
            format="vision-v1",
            margin=0.2,
            vocab=[astuple(m) for m in actions],
            weights=net.state_dict(),
        ),
        model,
    )
    image = np.zeros((80, 112, 3), dtype=np.uint8)
    assert Controller(model).choose(image) == actions[0]
    assert {Controller(model, sample_seed=seed).choose(image) for seed in (0, 1)} == set(
        actions[:2]
    )


def test_unattended_search_revisits_and_rewinds_when_blocked(tmp_path, monkeypatch):
    from hercules.agent import learn

    calls = []

    def search(folder, workers, rounds, seed, revisit, rewind):
        calls.append((revisit, rewind))
        (folder / "latest").write_text("save-000001")
        (folder / "save-000001.json").write_text(
            json.dumps(
                dict(round=1, engine=dict(level=1, mode=1), world=dict(x=80, y=70, hp=90), path=[])
            )
        )

    monkeypatch.setattr(learn, "explore", search)
    learn.learn(tmp_path, batches=4)
    assert calls == [(False, 0), (False, 0), (True, 0), (False, 900)]
    (tmp_path / "stop").touch()
    learn.learn(tmp_path, batches=4)
    assert len(calls) == 4
