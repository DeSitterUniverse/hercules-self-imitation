"""Reconcile stage results with the released models, trials and power-on evidence."""

import json
from pathlib import Path

import cv2
import pytest
import torch

from hercules.agent.dataset import file_hash
from hercules.agent.ending import level_complete
from hercules.agent.moves import Move
from hercules.experiments.disturb import disturb
from hercules.experiments.finish import differences
from hercules.experiments.stages import summarize

RESULTS = Path("results/stages")
MODELS = ("history", "adapt", "adapt-ppo")


def read(name):
    return json.loads((RESULTS / f"{name}.json").read_text())


def keyed(report):
    trials = report["trials"]
    index = {(t["step"], t["kind"]): t for t in trials}
    assert len(index) == len(trials)
    return index


@pytest.mark.parametrize("suite,sites", [("primary", 29), ("reverse", 25), ("nearby", 3)])
def test_stage_comparisons_use_the_same_held_out_disturbances_and_clean_controls(suite, sites):
    original = json.loads(Path("results/robustness/paired.json").read_text())
    baseline = read(f"{suite}-history")
    previous = keyed(original["policies"][1])
    held_out = {step for step, _ in previous}
    training = {row["step"] for row in read("alternatives")["cases"]}
    clean = {key for key in keyed(baseline) if key[1] == "clean"}
    assert len(clean) == sites
    assert not {step for step, _ in clean} & training
    if suite != "primary":
        assert not {step for step, _ in clean} & held_out
    if suite == "nearby":
        assert baseline["anchor"] == 270
        assert {step for step, _ in clean} == {271, 277, 283}
    for model in MODELS:
        report = read(f"{suite}-{model}")
        assert not report["forward_only"]
        assert report["reference"] == original["reference"]
        assert report["seed"] == original["seed"]
        assert report["model"] == f"{model}.pt"
        assert report["sha256"] == file_hash(Path("checkpoints", report["model"]))
        assert report["summary"] == summarize(report["trials"])
        trials = keyed(report)
        reference = keyed(baseline)
        assert trials.keys() == reference.keys()
        if suite == "primary":
            assert trials.keys() - clean == previous.keys()
        elif suite == "reverse":
            assert trials.keys() - clean == {(step, "reverse") for step, _ in clean}
        else:
            assert trials.keys() - clean == {
                (step, kind) for step, _ in clean for kind in ("delay", "release", "wrong")
            }
        for key, row in trials.items():
            assert row["frames"] <= report["frame_limit"]
            assert row["decisions"] <= report["decision_limit"]
            assert row["stop"] in {"clear", "death", "decision_limit", "frame_limit", "left_stage"}
            assert (row["step"], "clean") in clean
            if key in clean:
                assert row == reference[key]
                assert not row["changed"] and row["stop"] == "clear"
            else:
                case = previous[key] if suite == "primary" else reference[key]
                assert row["ticks"] == (8 if suite == "reverse" else 6)
                assert (row["changed"], row["stage"]) == (case["changed"], case["stage"])


def test_bios_replays_agree_with_local_trials_and_visible_clears():
    for model in MODELS:
        local = read(f"primary-{model}")
        boot = read(f"boot-{model}")
        assert boot["forward_only"] and boot["sha256"] == local["sha256"]
        assert keyed(boot) == {key: row for key, row in keyed(local).items() if key[0] == 270}
        kinds = ("release", "wrong") if model == "adapt-ppo" else ("delay", "release")
        for kind in kinds:
            row = keyed(boot)[270, kind]
            capture = Path(f"docs/media/recovery/{model}-{kind}.png")
            assert file_hash(capture) == row["capture"]
            assert level_complete(cv2.imread(str(capture))[:, :, ::-1]) == (row["stop"] == "clear")


def test_stage_ten_and_nearby_captures_match_the_reported_outcomes():
    for model in MODELS:
        row = keyed(read(f"primary-{model}"))[3115, "wrong"]
        capture = Path(f"docs/media/recovery/{model}-stage-ten.png")
        assert file_hash(capture) == row["capture"]
        assert level_complete(cv2.imread(str(capture))[:, :, ::-1]) == (row["stop"] == "clear")
    nearby = keyed(read("nearby-adapt"))
    capture = Path("docs/media/recovery/adapt-nearby.png")
    assert (
        file_hash(capture) == nearby[277, "delay"]["capture"] == nearby[277, "release"]["capture"]
    )
    assert level_complete(cv2.imread(str(capture))[:, :, ::-1])


def test_short_and_stage_reports_measure_the_same_trials():
    old = json.loads(Path("results/robustness/paired.json").read_text())
    short = read("short")
    assert short["policies"][0] == old["policies"][1]
    assert short["horizon"] == 8
    for model, policy in zip(MODELS, short["policies"], strict=True):
        stage = read(f"primary-{model}")
        assert stage["sha256"] == policy["sha256"]
        assert stage["reference"] == short["reference"]
        trials = keyed(policy)
        full = {key: row for key, row in keyed(stage).items() if key[1] != "clean"}
        assert trials.keys() == full.keys()
        recovered = {key for key, row in trials.items() if row["changed"] and row["aligned"]}
        clears = {key for key, row in full.items() if row["changed"] and row["stop"] == "clear"}
        assert recovered < clears
        assert len(recovered) == policy["summary"]["recovered"]
        assert len(clears) == stage["summary"]["changed"]["clears"]


def test_campaign_followups_replay_every_difference_without_restores():
    report = read("finish")
    primary = [read(f"primary-{model}") for model in MODELS]
    selected = {
        (policy["model"], row["step"], row["kind"]): row
        for group in differences(primary)
        for policy, row in zip(primary, group, strict=True)
    }
    assert len(selected) == len(report["trials"]) == 15
    assert report["models"] == {p["model"]: p["sha256"] for p in primary}
    assert [(r["model"], r["step"], r["kind"]) for r in report["trials"] if r["won"]] == [
        ("adapt-ppo.pt", 3115, "wrong")
    ]
    for run in report["trials"]:
        row = selected.pop((run["model"], run["step"], run["kind"]))
        assert run["stage_capture"] == row["capture"]
        assert run["stage_trace"] == row["trace"]
        assert run["stage_stop"] == row["stop"]
        assert run["forward_only"] and not run["memory"]
        assert run["ticks"] == row["ticks"] == 6
        expected = disturb(Move(**run["intended"]).inputs(), row["kind"], row["ticks"])
        assert run["executed"] == [list(button) for button in expected]
        assert run["frames"] <= report["frame_limit"] and run["actions"] <= report["decision_limit"]
        if row["stop"] == "clear":
            screen = run["clear_screens"][row["stage"] - 1]
            assert screen["frame"] == row["final_frame"]
            assert screen["step"] == row["step"] + row["decisions"]
        else:
            assert run["stop"] == run["stage_stop"] and run["frames"] == row["final_frame"]
        assert run["won"] == (run["stop"] == "the_end")
        if run["won"]:
            account = run["progress"]
            assert not account["life_drops"]
            assert run["last"]["lives"] == 9 and run["last"]["hp"] == 124
            assert len(run["clear_screens"]) == 10
            assert [c["level"] for c in run["clear_screens"]] == account["advanced"]
            assert run["clear_screens"][-1]["step"] < account["credits"] < account["the_end"]


def test_route_handoffs_include_a_successful_control_at_each_start():
    report = read("transfer")
    control = report["donor"]
    for start in report["handoffs"]:
        trials = [row for row in report["trials"] if row["step"] == start["step"]]
        assert {r["model"] for r in trials} == {control["model"], *(f"{m}.pt" for m in MODELS)}
        for row in trials:
            assert row["sha256"] == file_hash(Path("checkpoints", row["model"]))
            if row["model"] == control["model"]:
                assert row["stop"] == "clear" and row["final"]["t"] == control["clear"]["frame"]
            else:
                assert row["stop"] == "death" and row["final"]["lives"] < start["start"]["lives"]


def test_empty_search_budget_includes_unsaved_trials():
    report = read("discovery")
    assert report["workers"] == 4 and report["frame_limit"] == 200_000
    assert [r["seed"] for r in report["searches"]] == [131, 227]
    for run in report["searches"]:
        assert (
            run["last"]["t"] <= run["checkpoint_frames"] <= run["frames"] <= report["frame_limit"]
        )
        assert len(run["checkpoint_sha256"]) == 64


def test_recurrent_exports_and_training_reports_have_the_expected_provenance():
    training = read("adapt-ppo-training")
    assert sum(u["transitions"] for u in training["training"]) == 3689
    assert len(training["training"]) == training["updates"] == 24
    assert all(u["trials"] == training["batch"] for u in training["training"])
    corrections = read("alternatives")
    assert sum(c["new_move"] for c in corrections["cases"]) == 3
    assert sum(c["examples"] for c in corrections["cases"]) == training["correction_examples"]
    assert training["trace"] == corrections["trace"]
    for model, initial in (("adapt", "history"), ("adapt-ppo", "adapt")):
        checkpoint = Path(f"checkpoints/{model}.pt")
        weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
        assert weights["format"] == "vision-gru-v1"
        assert not {"visual", "pixels", "labels", "recent", "runs", "critic"} & weights.keys()
        assert weights["parent"] == file_hash(Path("checkpoints/campaign.pt"))
        assert weights["experiment"]["initial"] == file_hash(Path(f"checkpoints/{initial}.pt"))
        audit = read(f"{model}-forward")
        assert audit["sha256"] == file_hash(checkpoint)
        assert audit["forward_only"] and not audit["retrieval_memory"]
        (trial,) = audit["trials"]
        assert trial["won"] and trial["trace"] == training["trace"]
        assert len(trial["clear_screens"]) == 10 and not trial["progress"]["life_drops"]
