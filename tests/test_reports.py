"""Check the published measurements without a copy of the game."""

import json
from pathlib import Path

import cv2
import numpy as np
import torch

from hercules.agent.dataset import file_hash
from hercules.agent.ending import level_complete

RESULTS = Path("results/robustness")


def read(name):
    return json.loads((RESULTS / f"{name}.json").read_text())


def test_player_reproduced_the_headless_campaign_with_the_released_model():
    baseline = json.loads(Path("results/campaign.json").read_text())
    player = json.loads(Path("results/player.json").read_text())
    assert player["sha256"] == baseline["sha256"] == file_hash(Path("checkpoints/campaign.pt"))
    assert player["forward_only"] and not player["retrieval_memory"]
    assert player["wins"] == player["runs"] == 1
    (trial,) = player["trials"]
    assert trial == baseline["trials"][0]
    assert trial["won"] and not trial["progress"]["life_drops"]
    assert len(trial["clear_screens"]) == 10


def test_published_player_captures_show_the_audited_game_frames():
    media = Path("docs/media")
    trial = json.loads(Path("results/player.json").read_text())["trials"][0]
    pairs = [
        (f"clear-{stage:02}.png", f"event-{screen['step']}.png")
        for stage, screen in enumerate(trial["clear_screens"], 1)
    ]
    for capture, original in [
        *pairs,
        ("credits.png", "credits.png"),
        ("the_end.png", "the_end.png"),
    ]:
        raw = cv2.imread(str(media / "proof" / original))
        window = cv2.imread(str(media / "player" / capture))
        assert raw is not None and window is not None, capture
        if original.startswith("event-"):
            assert level_complete(raw[:, :, ::-1]), capture
        # The published 984 × 592 window doubles the active pixels below a 56 px header.
        expected = cv2.resize(raw[:, 18:338], (640, 480), interpolation=cv2.INTER_NEAREST)
        assert np.array_equal(window[56:536, :640], expected), capture


def test_paired_results_have_identical_faults_and_no_held_out_training_examples():
    report = read("paired")
    controls = report["controls"]
    assert controls["aligned"] == controls["trials"] == 86
    assert controls["changed"] == controls["delayed_changes"] == 0
    baseline = report["policies"][0]

    def inputs(policy):
        return {(t["step"], t["kind"], t["ticks"], t["changed"]) for t in policy["trials"]}

    conditions = inputs(baseline)
    held_out = {step for step, *_ in conditions}
    assert len(conditions) == 87 and len(held_out) == 29
    assert all(ticks == 6 for _, _, ticks, _ in conditions)
    for policy in report["policies"]:
        trials, totals = policy["trials"], policy["summary"]
        assert len(trials) == len(conditions) and inputs(policy) == conditions
        assert totals["changed"] == sum(t["changed"] for t in trials) == 52
        assert totals["delayed_changes"] == sum(
            t["first_visual_change"] is not None and not t["changed"] for t in trials
        )
        assert totals["recovered"] == sum(t["changed"] and t["aligned"] for t in trials)
        assert totals["survived"] == sum(t["survived"] and not t["overrun"] for t in trials)
        assert all(
            t["decisions"] == report["horizon"] and t["survived"] and not t["overrun"]
            for t in trials
            if t["aligned"]
        )
    corrections = read("corrections")
    assert corrections["reference_seed"] == report["seed"]
    assert corrections["trace"] == report["reference"]
    assert not held_out.intersection(t["step"] for t in corrections["cases"])
    assert all(t["ticks"] in (3, 9) and t["aligned"] for t in corrections["cases"])
    assert sum(t["examples"] for t in corrections["cases"]) == corrections["examples"]


def test_independent_boot_agrees_with_local_rollouts_at_the_first_test_site():
    paired = read("paired")
    stress = read("power-on")
    assert stress["forward_only"] and stress["reference"] == paired["reference"]
    for local, boot in zip(paired["policies"], stress["policies"], strict=True):
        assert local["sha256"] == boot["sha256"] == file_hash(Path("checkpoints", boot["model"]))
        first = min(t["step"] for t in local["trials"])
        cases = {t["kind"]: t for t in local["trials"] if t["step"] == first}
        assert {t["kind"] for t in boot["trials"]} == {"clean", *cases}
        for t in boot["trials"]:
            assert t["step"] == first
            if t["kind"] == "clean":
                assert t["matching_states"] == stress["horizon"]
            else:
                case = cases[t["kind"]]
                assert t["changed"] == case["changed"]
                assert t["aligned_at_eight"] == case["aligned"]


def test_clean_recurrent_trials_reproduce_the_reference_with_exported_weights():
    baseline = json.loads(Path("results/campaign.json").read_text())
    for name in ("history", "recovery", "ppo"):
        audit = read(f"{name}-forward")
        path = Path("checkpoints", audit["model"])
        assert audit["sha256"] == file_hash(path)
        model = torch.load(path, map_location="cpu", weights_only=True)
        assert model["format"] == "vision-gru-v1" and model["parent"] == baseline["sha256"]
        assert not {"pixels", "labels", "recent", "visual", "runs", "critic"}.intersection(model)
        assert audit["forward_only"] and not audit["retrieval_memory"]
        assert audit["runs"] == audit["wins"] == len(audit["trials"]) == 1
        trial = audit["trials"][0]
        assert trial["trace"] == baseline["trials"][0]["trace"]
        assert len(trial["clear_screens"]) == 10
        assert trial["progress"]["credits"] < trial["progress"]["the_end"]


def test_stricter_composition_uses_only_identical_main_memory_results():
    proposed = read("variation")
    filtered = read("matched")
    corrections = read("corrections")
    assert proposed["trace"] == filtered["trace"] == corrections["trace"]
    assert proposed["seed"] == filtered["seed"]
    candidates = {c["step"]: c for c in proposed["variations"]}
    assert len(candidates) == len(proposed["variations"]) == corrections["sites"]
    for choice in candidates.values():
        assert any(
            not row["new_move"] and all(row[k] == v for k, v in choice.items())
            for row in corrections["cases"]
        )
    differences = {row["step"]: row["bytes"] for row in filtered["ram_differences"]}
    assert differences.keys() == candidates.keys()
    assert filtered["variations"] == [c for i, c in candidates.items() if differences[i] == 0]
    drift = read("drift")
    assert drift["trace"] == proposed["trace"] and drift["seed"] == proposed["seed"]
    assert {t["step"] for t in drift["trials"]} == candidates.keys()
    changed = [t for t in drift["trials"] if t["first_change"] is not None]
    assert len(changed) == 4
    for trial in changed:
        assert drift["local_horizon"] < trial["first_change"] <= trial["limit"]
        assert differences[trial["step"]] > 0


def test_alternate_route_control_reaches_the_audited_score_screen_after_both_handoffs():
    audit = json.loads(Path("results/branches.json").read_text())
    report = read("transfer")
    donor = report["donor"]
    assert donor["sha256"] == audit["sha256"]
    trial = next(t for t in audit["trials"] if t["sample_seed"] == donor["seed"])
    screen = donor["clear"]
    assert {k: screen[k] for k in ("step", "frame", "level")} in trial["clear_screens"]
    assert report["handoffs"][0]["step"] == audit["common_initial_decisions"]
    for source in report["handoffs"]:
        trials = [t for t in report["trials"] if t["step"] == source["step"]]
        assert len(trials) == len({t["model"] for t in trials}) == 5
        for t in trials:
            assert t["sha256"] == file_hash(Path("checkpoints", t["model"]))
            assert t["completed"] <= report["limit"]
            assert t["final"]["t"] - source["start"]["t"] <= report["frame_budget"]
            if t["model"] == donor["model"]:
                assert t["stop"] == "clear"
                assert t["final"]["t"] == screen["frame"]
                assert source["step"] + t["completed"] == screen["step"]
            else:
                assert t["stop"] == "death" and t["final"]["lives"] < source["start"]["lives"]


def test_composed_models_are_bound_to_their_actual_forward_trials():
    for name in ("variation", "matched"):
        dataset = read(name)
        audit = read(f"{name}-forward")
        model = Path("checkpoints", audit["model"])
        weights = torch.load(model, map_location="cpu", weights_only=True)
        trial = audit["trials"][0]
        assert file_hash(model) == audit["sha256"]
        assert weights["format"] == "vision-v1" and weights["errors"] == 0
        assert weights["examples"] == dataset["decisions"] == trial["decisions"]
        assert audit["forward_only"] and not audit["retrieval_memory"]
        assert trial["trace"] != dataset["trace"]
        assert trial["won"] == ("the_end" in trial["progress"])
        assert trial["won"] == (len(trial["clear_screens"]) == 10)
        if name == "variation":
            assert not trial["won"] and len(trial["clear_screens"]) == 3
            assert not trial["training_comparison"]["identical_actions"]
        else:
            assert trial["won"] and not trial["progress"]["life_drops"]
            assert trial["training_comparison"]["identical_actions"]
            assert trial["training_comparison"]["identical_views"]
            baseline = read("history-forward")["trials"][0]
            assert [s["frame"] for s in trial["clear_screens"]] == [
                s["frame"] for s in baseline["clear_screens"]
            ]
            assert sum(v["ticks"] for v in dataset["variations"]) == 21
