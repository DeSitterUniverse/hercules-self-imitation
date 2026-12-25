"""Cross-check the trained model and experiments without requiring a game disc."""

import hashlib
import json
from collections import Counter
from itertools import batched
from pathlib import Path

import cv2
import pytest
import torch

from hercules.agent.dataset import file_hash
from hercules.agent.ending import level_complete
from hercules.agent.policy import Controller
from hercules.agent.world_model import FORMAT, WIDTH
from hercules.experiments.branches import RESERVED
from hercules.experiments.routes import ROUTES
from hercules.experiments.stages import DECISIONS, FRAMES

FOLDER = Path("results/world")
CHECKPOINT = Path("checkpoints/latent.pt")
POLICIES = ("history", "adapt", "latent", "no-search")


def read(name):
    return json.loads((FOLDER / f"{name}.json").read_text())


def recorded_hash(name):
    # The experiment recorded the Windows files before Git normalized line endings.
    raw = (FOLDER / f"{name}.json").read_text().replace("\n", "\r\n")
    return hashlib.sha256(raw.encode()).hexdigest()


def test_model_size_frozen_prior_and_training_provenance():
    weights = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    assert weights["format"] == FORMAT
    assert not {"visual", "pixels", "labels", "recent", "runs", "critic"} & weights.keys()
    assert weights["parent"] == file_hash(Path("checkpoints/campaign.pt"))
    meta = read("training")
    assert meta.pop("sha256") == file_hash(CHECKPOINT)
    assert meta == json.loads(json.dumps(weights["experiment"]))
    assert list(weights["planning_weights"]) == meta["planning_weights"]
    assert all(w > 0 for w in weights["planning_weights"])
    warm = read("warm")
    assert warm["branches"] is None and warm["replay"] == warm["clean"] == meta["clean"]
    assert meta["warm_start"] == warm["sha256"]
    assert meta["reference"] == warm["reference"] == read("routes")["reference"]
    initial = Path("checkpoints/adapt.pt")
    assert meta["prior"] == warm["prior"] == file_hash(initial)
    adapt = torch.load(initial, map_location="cpu", weights_only=True)
    for component in ("weights", "temporal"):
        assert weights[component].keys() == adapt[component].keys()
        for key, tensor in adapt[component].items():
            assert torch.equal(weights[component][key], tensor)
    assert weights["vocab"] == adapt["vocab"] and weights["scale"] == adapt["scale"]
    policy = Controller(CHECKPOINT)
    assert sum(p.numel() for p in policy.planner.parameters()) == meta["trainable"]
    assert (
        sum(p.numel() for m in (policy.network, policy.head) for p in m.parameters())
        == meta["frozen"]
    )
    assert 3_000_000 <= meta["trainable"] < meta["trainable"] + meta["frozen"] <= 5_000_000


def test_counterfactual_training_excludes_both_handoff_stages():
    meta = read("training")
    steps = set()
    count = pairs = mixed = examples = 0
    for name, expected in (("branches", 45), ("timing", 8)):
        report = read(name)
        assert report["prior"] == meta["prior"] and report["reference"] == meta["reference"]
        assert report["seed"] == read("routes")["seed"]
        assert recorded_hash(name) == meta[name]
        assert set(report["reserved"]) == set(RESERVED) == {r.stage for r in ROUTES}
        width = report["width"]
        trials = report["trials"]
        assert width == 4 and len(trials) == width * expected
        assert len({t["step"] for t in trials}) == expected
        for group in batched(trials, width, strict=True):
            step = group[0]["step"]
            if name == "timing":
                assert step in steps
                assert group[0]["remainder"] in {t["first"] for t in group}
                assert all(t["kind"] == "partial" for t in group)
            else:
                steps.add(step)
                assert all(t["ticks"] == 9 for t in group)
            assert all(t["stage"] not in RESERVED and t["step"] == step for t in group)
            assert [t["rank"] for t in group] == list(range(width))
            assert len({t["first"] for t in group}) == width
            outcomes = Counter(t["stop"] for t in group)
            contrasts = outcomes["clear"] * outcomes["death"]
            pairs += contrasts
            mixed += int(contrasts > 0)
        examples += sum(t["decisions"] for t in trials)
        count += len(trials)
    assert count == meta["branch_roots"] and examples + meta["clean"] == meta["replay"]
    assert pairs == meta["training_pairs"] and mixed == meta["contrasting_positions"]
    assert 0 <= meta["preferred_clear"] <= pairs


def test_donor_inputs_and_six_available_options():
    manifest = read("routes")
    report = read("candidates")
    assert report["sha256"] == file_hash(CHECKPOINT)
    assert report["bank"] == recorded_hash("routes")
    assert report["width"] == WIDTH
    actions = Controller(CHECKPOINT).actions
    points = [p for r in manifest["routes"] for p in r["points"]]
    assert [p["name"] for p in points] == [p["name"] for p in report["points"]]
    assert Counter(p["novel_views"] for p in points) == {9: 18, 1: 1}
    for row in report["points"]:
        move = tuple(tuple(a) for a in row["donor_input"])
        matches = {i for i, a in enumerate(actions) if a.inputs() == move}
        options = row["candidate_indices"]
        assert len(set(options)) == len(options) == WIDTH
        assert bool(matches) == (row["prior_rank"] is not None)
        assert bool(matches.intersection(options)) == row["offered"]
        assert (options[0] in matches) == (row["prior_rank"] == 1)


def test_unfamiliar_views_include_the_inherited_recovery_corpus():
    report = read("overlap")
    adapt = torch.load(Path("checkpoints/adapt.pt"), map_location="cpu", weights_only=True)
    assert report["bank"] == recorded_hash("routes")
    assert report["sha256"] == file_hash(CHECKPOINT)
    assert report["corrections"] == adapt["experiment"]["corrections"]
    assert report["recovery_histories"] == adapt["experiment"]["correction_examples"]
    points = [p for r in read("routes")["routes"] for p in r["points"]]
    for entry, point in zip(report["points"], points, strict=True):
        assert entry["name"] == point["name"] and entry["recovery_matches"] == 0
        assert entry["new_gray"] == entry["new_rgb"] == point["novel_views"]


def test_timing_passes_use_the_same_models_and_campaign():
    report = read("latency")
    assert report["reference"] == read("routes")["reference"]
    assert report["decisions"] == 3244 and report["threads"] == 1
    assert set(report["results"]) == set(POLICIES)
    for name, timing in report["results"].items():
        assert timing["sha256"] == read(name)["sha256"]
        assert len(timing["elapsed_ms"]) == 3 and min(timing["elapsed_ms"]) > 0


def test_paired_gains_and_losses_match_real_clears():
    outcomes = {}
    for name in POLICIES:
        outcomes[name] = {row["name"] for row in read(name)["trials"] if row["stop"] == "clear"}
    plan = outcomes["latent"]
    assert len(plan) == 8
    assert plan - outcomes["adapt"] == {"release-096"}
    assert outcomes["adapt"] - plan == {"left-096"}
    assert outcomes["no-search"] == plan - {"release-096"}
    assert plan - outcomes["history"] == {"release-016", "release-096", "release-160", "left-160"}
    assert outcomes["history"] - plan == {"release-048"}
    assert all(not case.startswith("alternate") for group in outcomes.values() for case in group)
    for name in ("latent", "adapt"):
        row = next(r for r in read(name)["trials"] if r["name"] == "left-096")
        path = Path(f"docs/media/world/{name}-left-096.png")
        assert file_hash(path) == row["capture"]
        assert level_complete(cv2.imread(str(path))[:, :, ::-1]) == (row["stop"] == "clear")


@pytest.mark.parametrize("name", POLICIES)
def test_identical_handovers_and_forward_only_confirmation(name):
    report = read(name)
    bank = read("routes")
    assert report["bank"] == recorded_hash("routes")
    assert report["reference"] == bank["reference"]
    assert report["sha256"] == file_hash(Path("checkpoints", report["model"]))
    assert report["model"] == ("latent.pt" if name == "no-search" else f"{name}.pt")
    assert report["decision_limit"] == DECISIONS and report["frame_limit"] == FRAMES
    points = []
    for r, spec in zip(bank["routes"], ROUTES, strict=True):
        assert r["route"] == spec.name and r["stage"] == spec.stage
        assert r["sha256"] == file_hash(Path("checkpoints", spec.donor))
        assert r["clear_frame"] == spec.clear_frame
        assert tuple(p["offset"] for p in r["points"]) == spec.offsets
        points.extend((p, r["stage"]) for p in r["points"])
    assert len(points) == 19
    for (point, stage), row in zip(points, report["trials"], strict=True):
        assert row["stage"] == stage and row["name"] == point["name"]
        assert row["final_frame"] - point["start"]["t"] == row["frames"] <= FRAMES
        assert 0 < row["decisions"] <= DECISIONS
        assert row["stop"] in {"clear", "death", "left_stage", "frame_limit", "decision_limit"}
        if name in ("latent", "no-search"):
            assert row["lookahead"] == (name == "latent")
            assert 0 <= row["overrides"] <= row["decisions"]
        if row["stop"] == "clear":
            assert row["hp"] and row["lives"] >= point["start"]["lives"]
    assert report["clears"] == sum(r["stop"] == "clear" for r in report["trials"])
    for run, offset in [("boot", "release-016"), ("boot96", "release-096")]:
        boot = read(f"{run}-{name}")
        assert boot["forward_only"] and boot["bank"] == report["bank"]
        assert boot["sha256"] == report["sha256"]
        (row,) = boot["trials"]
        assert row["name"] == offset and row in report["trials"]
        path = Path(f"docs/media/world/{name}-{offset}.png")
        assert file_hash(path) == row["capture"]
        assert level_complete(cv2.imread(str(path))[:, :, ::-1]) == (row["stop"] == "clear")


def test_one_move_interventions_have_the_same_prefix_and_opposite_treatment():
    switches = []
    for name in ("latent", "no-search"):
        report = read(f"swap-{name}")
        reference = read(f"boot96-{name}")
        assert report["forward_only"] and report["bank"] == reference["bank"]
        assert report["sha256"] == reference["sha256"]
        (trial,) = report["trials"]
        (control,) = reference["trials"]
        assert trial["name"] == control["name"] and trial["lookahead"] == control["lookahead"]
        change = trial["intervention"]
        assert change["lookahead"] != trial["lookahead"]
        assert (change["decision"], change["frame"]) == (79, 28977)
        assert (trial["stop"] == "clear") == change["lookahead"]
        assert control["stop"] != trial["stop"]
        path = Path(f"docs/media/world/swap-{name}.png")
        assert file_hash(path) == trial["capture"]
        assert level_complete(cv2.imread(str(path))[:, :, ::-1]) == (trial["stop"] == "clear")
        switches.append(change)
    a, b = switches
    assert a["prefix"] == b["prefix"]
    assert a["action"] != b["action"]


def test_original_campaign_replayed_without_restores():
    report = read("forward")
    assert report["sha256"] == file_hash(CHECKPOINT)
    assert report["forward_only"] and not report["retrieval_memory"]
    (trial,) = report["trials"]
    assert trial["won"] and trial["trace"] == read("routes")["reference"]
    comparison = trial["training_comparison"]
    assert comparison["identical_views"] and comparison["identical_actions"]
    assert (trial["decisions"], trial["frames"], trial["lives"]) == (3244, 224363, 9)
    assert len(trial["clear_screens"]) == 10 and not trial["progress"]["life_drops"]
    assert (
        trial["clear_screens"][-1]["step"]
        < trial["progress"]["credits"]
        < trial["progress"]["the_end"]
    )
