"""Validate paired CPU and DirectML evidence with no GPU or game files."""

import hashlib
import json
from pathlib import Path
from statistics import median

import cv2
import pytest

from hercules.agent.dataset import file_hash
from hercules.agent.ending import level_complete
from hercules.experiments.routes import SUITES
from hercules.experiments.stages import DECISIONS, FRAMES

ROOT = Path("results/directml")
BANKS = {
    "old": Path("results/world/routes.json"),
    "fresh": ROOT / "fresh-routes.json",
    "mid": ROOT / "mid-routes.json",
}
CLEARS = {"campaign": (7, 12, 1), "adapt": (8, 12, 2), "latent": (8, 12, 3)}


def read(path):
    return json.loads(path.read_text())


def windows_hash(path):
    # Manifests were hashed before Git normalized Windows line endings.
    return hashlib.sha256(path.read_text().replace("\n", "\r\n").encode()).hexdigest()


def test_clean_power_on_audits_repeat_the_original_campaign():
    baseline = read(Path("results/campaign.json"))["trials"][0]
    for name in ("default", *CLEARS):
        data = read(ROOT / f"{name}.json")
        model = "campaign" if name == "default" else name
        assert data["model"] == f"{model}.pt"
        assert data["sha256"] == file_hash(Path("checkpoints", data["model"]))
        assert data["forward_only"] and not data["retrieval_memory"]
        assert data["wins"] == data["runs"] == 1
        assert ("backend" in data) == (name != "default")
        (trial,) = data["trials"]
        assert trial == baseline
        assert (trial["decisions"], trial["frames"], trial["lives"]) == (3244, 224363, 9)
        assert len(trial["clear_screens"]) == 10 and not trial["progress"]["life_drops"]
        assert (
            trial["clear_screens"][-1]["step"]
            < trial["progress"]["credits"]
            < trial["progress"]["the_end"]
        )


@pytest.mark.parametrize("name", CLEARS)
def test_placement_and_exact_stage_results_across_devices(name):
    profile = read(ROOT / "profile.json")
    assert profile["warmup"] == 32 and profile["decisions"] == 512 and profile["threads"] == 1
    model = read(ROOT / f"{name}.json")
    (entry,) = (r for r in profile["results"] if r["model"] == model["model"])
    assert entry["clean_agreement"] == profile["decisions"]
    assert entry["sha256"] == model["sha256"]
    backend = model["backend"]
    assert entry["backend"] == backend and not backend["cpu_fallback"]
    assert set(entry["nodes"]) == {backend["provider"]} == {"DmlExecutionProvider"}
    assert backend["device"] and backend["version"]
    for key in ("cpu", "gpu"):
        samples = entry[key]["elapsed_ms"]
        assert len(samples) == 3 and min(samples) > 0
        assert entry[key]["median_ms"] == round(median(samples) / profile["decisions"], 3)

    for suite, expected, check in zip(BANKS, CLEARS[name], entry["handoffs"], strict=True):
        manifest = read(BANKS[suite])
        report = read(ROOT / f"{suite}-{name}.json")
        assert report["bank"] == check["bank"] == windows_hash(BANKS[suite])
        assert report["reference"] == manifest["reference"] == profile["reference"]
        assert report["protocol"] == manifest["protocol"] and manifest["seed"] == 115
        assert report["model"] == model["model"] and report["sha256"] == model["sha256"]
        assert (report["decision_limit"], report["frame_limit"]) == (DECISIONS, FRAMES)
        points = []
        for route, spec in zip(manifest["routes"], SUITES[report["protocol"]], strict=True):
            assert route["route"] == spec.name and route["stage"] == spec.stage
            assert route["sha256"] == file_hash(Path("checkpoints", spec.donor))
            assert route["clear_frame"] == spec.clear_frame
            assert tuple(p["offset"] for p in route["points"]) == spec.offsets
            if suite == "fresh":
                assert (route["fault"], route["ticks"]) == (spec.fault, spec.ticks)
            points.extend((p, spec.stage) for p in route["points"])
        assert len(points) == (19 if suite == "old" else 12)
        for (point, stage), trial, first in zip(
            points, report["trials"], check["points"], strict=True
        ):
            assert first["cpu"] == first["gpu"]
            assert point["name"] == trial["name"] == first["name"]
            if suite != "old":
                assert point["novel_views"] == 9
            if suite == "mid":
                assert 1 <= point["elapsed"] <= 12
            assert trial.pop("backend") == backend and trial["stage"] == stage
            assert trial["final_frame"] - point["start"]["t"] == trial["frames"] <= FRAMES
            assert 0 < trial["decisions"] <= DECISIONS
            if trial["stop"] == "clear":
                assert trial["hp"] > 0 and trial["lives"] >= point["start"]["lives"]
        assert expected == report["clears"] == sum(t["stop"] == "clear" for t in report["trials"])
        cpu = ROOT / "cpu" / f"{suite}-{name}.json"
        if suite == "old" and name in ("adapt", "latent"):
            cpu = Path("results/world", f"{name}.json")
        # Includes the per-trial action and observation digest and final image hash.
        assert report == read(cpu)


def test_recoveries_from_boot_match_the_scored_trials_and_captures():
    adapt = read(ROOT / "boot-adapt.json")
    for row in adapt["trials"]:
        assert row.pop("backend") == read(ROOT / "adapt.json")["backend"]
    assert adapt == read(Path("results/stages/boot-adapt.json"))
    for suite, report, point in (
        ("old", "boot-latent", "release-096"),
        ("mid", "boot-mid-latent", "mid-release-144"),
    ):
        run = read(ROOT / f"{report}.json")
        scored = read(ROOT / f"{suite}-latent.json")
        assert run["forward_only"] and run["clears"] == 1
        assert run["bank"] == scored["bank"] and run["sha256"] == scored["sha256"]
        (trial,) = run["trials"]
        assert trial in scored["trials"] and trial["name"] == point
        path = Path("docs/media/world", f"latent-{point}.png")
        assert file_hash(path) == trial["capture"]
        assert level_complete(cv2.imread(str(path))[:, :, ::-1])
