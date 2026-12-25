"""Behavioral checks for held-out stage trials and recovery training."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch

from hercules.agent.evaluate import progress
from hercules.agent.moves import Move
from hercules.agent.world import World
from hercules.experiments.adapt import shifted_contexts, translate
from hercules.experiments.disturb import disturb
from hercules.experiments.finish import differences, verify_replay
from hercules.experiments.learning import Reference, correction_examples
from hercules.experiments.stages import (
    agree,
    assessment_cases,
    nearby_cases,
    outcome,
    reversals,
    summarize,
)
from hercules.experiments.trials import Workers
from hercules.sim import JUMP, LEFT, RIGHT, SWORD


def test_clear_needs_correct_stage_visible_heading_and_no_death_during_move():
    w = World(42, 1, 128, 4, None, (), (), bytes(12), level=1, mode=4)
    clear = cv2.imread("docs/media/proof/event-526.png")[:, :, ::-1]
    assert outcome(w, w, 1, clear, True) == "clear"
    assert outcome(w, w, 1, np.zeros_like(clear), True) is None
    assert outcome(w, replace(w, mode=1), 1, clear, True) is None
    assert outcome(w, w, 2, clear, True) == "left_stage"
    assert outcome(w, w, 1, clear, False) == "death"
    assert outcome(w, replace(w, lives=3), 1, clear, True) == "death"
    assert outcome(w, replace(w, health=0), 1, clear, True) == "death"


def test_full_game_selection_requires_matching_cases_and_different_stage_outcomes():
    trial = dict(step=5, kind="delay", ticks=6, stage=1, changed=True, stop="clear")
    other = dict(trial, step=13)
    report = dict(trials=[trial, other])
    failure = dict(trial, stop="death")
    assert differences([report, report]) == []
    assert differences([report, dict(trials=[other, failure])]) == [[trial, failure]]
    with pytest.raises(ValueError, match="Different disturbance"):
        differences([report, dict(trials=[other, dict(failure, ticks=8)])])
    with pytest.raises(ValueError, match="Different test cases"):
        differences([report, dict(trials=[other])])
    with pytest.raises(ValueError, match="Duplicate"):
        differences([report, dict(trials=[other, trial, trial])])


def test_campaign_audit_rejects_a_substituted_input_or_missing_clear(tmp_path):
    boot = dict(step=-1, t=4500, hp=128, lives=3, mode=1, scene=252, level=1, loading=0)
    move = Move("move", RIGHT, 12)
    rows = [
        dict(boot, step=0, t=4512, move=asdict(move), executed=[[0, 6], [RIGHT, 6]]),
        dict(boot, step=1, t=4524, move=asdict(move), mode=4, scene=0),
    ]
    case = dict(step=0, kind="delay", ticks=6, stop="clear", level=1, decisions=1, final_frame=4524)
    report = dict(
        memory=False,
        forward_only=True,
        events=[boot],
        actions=2,
        frames=4524,
        last=dict(t=4524),
        progress=progress([boot, *rows]),
        won=False,
    )
    with pytest.raises(ValueError, match="Visible stage outcome"):
        verify_replay(report, rows, tmp_path, case, "frame_limit")
    clear = cv2.imread("docs/media/proof/event-526.png")
    assert cv2.imwrite(str(tmp_path / "event-1.png"), clear)
    assert verify_replay(report, rows, tmp_path, case, "frame_limit") == [
        dict(level=1, step=1, frame=4524)
    ]
    rows[0]["executed"] = [[RIGHT, 12]]
    with pytest.raises(ValueError, match="Unexpected injected"):
        verify_replay(report, rows, tmp_path, case, "frame_limit")


def test_reversal_preserves_other_buttons_and_trailing_input():
    before = ((RIGHT | JUMP, 4), (LEFT | SWORD, 9), (0, 12))
    assert disturb(before, "reverse", 8) == (
        (LEFT | JUMP, 4),
        (RIGHT | SWORD, 4),
        (LEFT | SWORD, 5),
        (0, 12),
    )
    with pytest.raises(ValueError, match="horizontal"):
        disturb(((LEFT, 4), (JUMP, 12)), "reverse", 8)


def test_new_reversals_use_only_later_eligible_inputs_inside_test_windows():
    ref = SimpleNamespace(
        meta=dict(
            anchors=[
                dict(step=i, stage=1, stop=i + 3, split=split, sha256="h", kind="delay")
                for i, split in [(1, "train"), (5, "test"), (9, "test")]
            ]
        ),
        controller=SimpleNamespace(actions=[Move("move", RIGHT, 32), Move("move", JUMP, 24)]),
        labels=[0] * 6 + [1, 0, 0, 0, 1, 1, 0],
    )
    primary = list(assessment_cases(ref))
    assert [c.kind for c in primary] == ["clean", "delay", "release", "wrong"] * 2
    assert {c.step for c in primary} == {5, 9}
    clean, fault = list(reversals(ref))
    assert (fault.anchor, fault.step, fault.kind, fault.ticks) == (5, 7, "reverse", 8)
    assert clean == replace(fault, kind="clean", ticks=0)


def test_nearby_cases_repeat_the_same_move_only_in_the_selected_test_window():
    ref = SimpleNamespace(
        meta=dict(
            anchors=[
                dict(step=1, stage=1, stop=5, split="train", sha256="a", kind="delay"),
                dict(step=5, stage=1, stop=13, split="test", sha256="b", kind="release"),
            ]
        ),
        labels=[0] * 6 + [1, 0, 0, 1, 0, 0, 0, 0],
    )
    assert not list(nearby_cases(ref, 1))
    nearby = list(nearby_cases(ref, 5))
    assert [c.step for c in nearby] == [7] * 4 + [10] * 4 + [12] * 4
    assert [c.kind for c in nearby] == ["clean", "delay", "release", "wrong"] * 3
    assert all(c.anchor == 5 and c.sha256 == "b" for c in nearby)


def test_training_requires_verified_split_and_example_provenance(tmp_path):
    ref = SimpleNamespace(
        meta=dict(
            trace="clean",
            seed=115,
            anchors=[dict(step=1, split="train"), dict(step=5, split="test")],
        )
    )
    path = tmp_path / "corrections.pt"
    data = dict(trace="clean", reference_seed=115, labels=[3], context=[[1]], steps=[1])
    torch.save(data, path)
    assert correction_examples(ref, path).labels == [3]
    for change, message in [
        (dict(steps=[5]), "held-out"),
        (dict(steps=[]), "provenance"),
        (dict(reference_seed=7), "split"),
    ]:
        torch.save({**data, **change}, path)
        with pytest.raises(ValueError, match=message):
            correction_examples(ref, path)


def test_changed_screen_denominator_excludes_controls_and_invisible_errors():
    counts = summarize(
        [
            dict(kind="clean", changed=False, stop="clear"),
            dict(kind="delay", changed=True, stop="clear"),
            dict(kind="release", changed=False, stop="clear"),
            dict(kind="wrong", changed=True, stop="decision_limit"),
        ]
    )
    assert counts["clean"] == dict(trials=1, clears=1)
    assert counts["faults"] == dict(trials=3, clears=2)
    assert counts["changed"] == dict(trials=2, clears=1)


def test_policies_cannot_share_a_continuation_after_disagreeing_on_input_duration():
    def controller(duration):
        return SimpleNamespace(choose=lambda _: Move("move", RIGHT, duration))

    policies = {"a": controller(18), "b": controller(18), "c": controller(20)}
    assert agree(policies, None).inputs() == ((RIGHT, 18),)
    assert set(policies) == {"a", "b"}


def test_shifted_inputs_do_not_wrap_and_keep_earlier_observations_clean():
    image = torch.tensor([[1, 2, 3], [4, 5, 6]])
    assert translate(image, 1, -1).tolist() == [[4, 4, 5], [4, 4, 5]]
    # Bank entries encode ten times the number of shifted channels plus time.
    bank = (10 * torch.arange(4)[:, None] + torch.arange(8))[None, :, :, None]
    x = shifted_contexts(bank, torch.tensor([7]), torch.tensor([0]), torch.tensor([4]))
    assert x.flatten().tolist() == [1, 2, 3, 14, 25, 36, 37]


def test_recurrent_training_rejects_unstripped_base_before_opening_dataset(tmp_path):
    source = tmp_path / "unexported.pt"
    torch.save(dict(format="exploration-v1", labels=[4]), source)
    with pytest.raises(ValueError, match="exported"):
        Reference(tmp_path / "missing.npz", source)


def test_worker_results_stay_in_input_order_and_exceptions_propagate():
    workers = Workers(3)
    workers.games = [object() for _ in range(3)]
    with ThreadPoolExecutor(3) as workers.pool:
        assert workers.run(lambda g, n: n * 2, iter([3, 7, 2, 8])) == [6, 14, 4, 16]
        with pytest.raises(ZeroDivisionError):
            workers.run(lambda g, n: 1 / n, [1, 0, 2])
