"""Check the shipped model, campaign evidence and held-out route results offline."""

import gzip
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import cv2
import pytest
import torch

from hercules.agent import DEFAULT_MODEL, MODES
from hercules.agent.dataset import file_hash
from hercules.agent.ending import card, level_complete
from hercules.agent.policy import Controller
from hercules.experiments.benchmark import summarize_routes
from hercules.experiments.routes import FIXTURE

RESULTS = Path("results")
MODEL = Path(DEFAULT_MODEL)
HISTORY = json.loads(gzip.decompress((RESULTS / "history.json.gz").read_bytes()))


def read(name):
    return json.loads((RESULTS / f"{name}.json").read_text())


def test_single_checkpoint_contains_the_original_visual_and_adaptive_weights():
    assert list(MODEL.parent.glob("*.pt")) == [MODEL]
    model = torch.load(MODEL, weights_only=True, map_location="cpu")
    assert file_hash(MODEL) == HISTORY["stages/adapt-forward.json"]["sha256"]
    assert model["parent"] == HISTORY["campaign.json"]["sha256"]
    assert not model.keys() & {"labels", "pixels", "visual", "runs", "actions"}
    classic, adaptive = (Controller(MODEL, mode=m) for m in MODES)
    assert classic.head is None and adaptive.head is not None
    assert classic.actions == adaptive.actions and len(classic.actions) == 492
    assert sum(p.numel() for p in classic.network.parameters()) == 386820
    assert sum(p.numel() for p in adaptive.head.parameters()) == 218732


def test_historical_reports_and_donor_provenance_are_preserved():
    assert len(HISTORY) == 87
    donors = {
        HISTORY[path]["model"]: HISTORY[path]["sha256"]
        for path in ("branches.json", "stages/adapt-ppo-forward.json")
    }
    fixture = json.loads(FIXTURE.read_text())
    assert fixture["reference"] == HISTORY["campaign.json"]["trials"][0]["trace"]
    for route in fixture["routes"]:
        assert route["sha256"] == donors[route["donor"]]
    for name in ("world/routes", "directml/fresh-routes", "directml/mid-routes"):
        for historical in HISTORY[name + ".json"]["routes"]:
            base = historical["route"].removeprefix("mid-")
            current = next(r for r in fixture["routes"] if r["name"] == base)
            for key in ("stage", "split", "trace", "clear_frame", "capture"):
                assert current[key] == historical[key]
            assert len(current["actions"]) == historical["clear_offset"] + 1
            starts = {p["name"]: p for p in current["starts"]}
            for point in historical["points"]:
                saved = starts[point["name"]]
                assert saved["offset"] == point["offset"]
                assert saved["elapsed"] == point.get("elapsed", 0)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_forward_only_win_matches_original_game(mode, device):
    report = read(f"{mode}-{device}")
    assert report["mode"] == mode and report["sha256"] == file_hash(MODEL)
    assert report["model"] == MODEL.name and report["forward_only"]
    assert report["wins"] == report["runs"] == 1 and not report["retrieval_memory"]
    if device == "gpu":
        assert report["backend"]["provider"] == "DmlExecutionProvider"
        assert not report["backend"]["cpu_fallback"]
    else:
        assert "backend" not in report
    (trial,) = report["trials"]
    original = HISTORY["campaign.json"]["trials"][0]
    for key in ("decisions", "frames", "trace", "health", "lives", "progress", "clear_screens"):
        assert trial[key] == original[key]
    assert trial["won"] and not trial["progress"]["life_drops"]
    assert trial["training_comparison"]["identical_views"]
    assert len(trial["clear_screens"]) == 10
    assert trial["progress"]["credits"] < trial["progress"]["the_end"]


def test_original_clear_and_ending_captures_are_visible():
    folder = Path("docs/media/proof")
    for screen in read("classic-cpu")["trials"][0]["clear_screens"]:
        picture = cv2.imread(str(folder / f"event-{screen['step']}.png"))
        assert level_complete(picture[:, :, ::-1])
    for title in ("credits", "the_end"):
        picture = cv2.imread(str(folder / f"{title}.png"))
        assert card(SimpleNamespace(mode=4), picture[:, :, ::-1]) == title


@pytest.mark.parametrize(("mode", "original"), [("classic", "campaign"), ("adaptive", "adapt")])
def test_current_routes_match_every_previously_published_start(mode, original):
    report = read(f"{mode}-routes")
    assert report["mode"] == mode and report["sha256"] == file_hash(MODEL)
    assert not report["forward_only"] and report["fixture"] == file_hash(FIXTURE)
    fixture = json.loads(FIXTURE.read_text())
    assert report["reference"] == fixture["reference"]
    trials = report["trials"]
    assert report["summary"] == summarize_routes(trials)
    assert Counter(t["stop"] for t in trials) == report["outcomes"]
    indexed = {t["name"]: t for t in trials}
    assert len(indexed) == len(trials) == 55
    for route in fixture["routes"]:
        for p in route["starts"]:
            row = indexed[p["name"]]
            assert row["stage"] == route["stage"] and row["group"] == p["group"]
            assert row["decisions"] <= report["decision_limit"]
            assert row["frames"] <= report["frame_limit"]
    for group in ("old", "fresh", "mid"):
        previous = HISTORY[f"directml/{group}-{original}.json"]
        for old in previous["trials"]:
            new = indexed[old["name"]]
            for key in ("stop", "decisions", "frames", "trace", "capture", "lives", "hp"):
                assert old[key] == new[key]


def test_boot_handoff_repeats_the_exact_gpu_trial_on_cpu():
    handoff = read("adaptive-boot")
    assert handoff["forward_only"] and handoff["mode"] == "adaptive"
    assert "backend" not in handoff
    assert handoff["fixture"] == file_hash(FIXTURE)
    assert handoff["sha256"] == file_hash(MODEL)
    (row,) = handoff["trials"]
    assert row["name"] == "release-016" and row["stop"] == "clear"
    assert row in read("adaptive-routes")["trials"]


def test_nearby_controls_and_disturbances_are_paired():
    from hercules.experiments.stages import summarize

    inputs = []
    for mode in MODES:
        report = read(f"{mode}-nearby")
        rows = report["trials"]
        assert report["mode"] == mode and report["sha256"] == file_hash(MODEL)
        assert report["summary"] == summarize(rows)
        assert report["summary"]["clean"] == dict(clears=3, trials=3)
        inputs.append([(r["step"], r["kind"], r["ticks"]) for r in rows])
    assert inputs[0] == inputs[1] and len(set(inputs[0])) == 12
    assert read("adaptive-nearby")["trials"] == HISTORY["stages/nearby-adapt.json"]["trials"]
