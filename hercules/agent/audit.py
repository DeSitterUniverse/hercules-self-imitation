"""Check saved evaluation evidence after play, independently of the controller."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch

from . import MODES
from .dataset import file_hash
from .ending import card, level_complete
from .evaluate import progress
from .moves import Move


def check_trace(report, rows, root):
    """Verify all input durations, stage accounting, and the displayed end cards."""
    if report["memory"] or not report["forward_only"]:
        raise ValueError("Expected a forward-only, neural-only evaluation")
    boot = report["events"][0]
    if boot["step"] != -1 or boot["level"] != 1 or not boot["hp"]:
        raise ValueError("Missing playable new game")
    frame = boot["t"]
    actions = []
    for step, row in enumerate(rows):
        move = Move(**row["move"])
        frame += move.frames
        if row["step"] != step or row["t"] != frame:
            raise ValueError(f"Discontinuity at decision {step}")
        actions.append([move.key, move.direction, move.hold, move.lead])
        if title := row.get("card"):
            image = cv2.imread(str(root / f"event-{step}.png"))
            if image is None or card(SimpleNamespace(mode=row["mode"]), image[:, :, ::-1]) != title:
                raise ValueError(f"End card mismatch at decision {step}")
    if report["actions"] != len(rows) or report["frames"] != frame:
        raise ValueError("Inconsistent trace length")
    if any(rows[-1][k] != v for k, v in report["last"].items()):
        raise ValueError("Inconsistent final observation")
    score = progress([boot, *rows])
    if score != report["progress"] or ("the_end" in score) != report["won"]:
        raise ValueError("Score disagrees with the trace")
    return actions


def clear_screens(rows, root):
    """Check the rendered heading separately from the engine's score-screen mode."""
    screens = {}
    for row in rows:
        if row["mode"] != 4 or row["level"] in screens or row.get("card"):
            continue
        path = root / f"event-{row['step']}.png"
        image = cv2.imread(str(path)) if path.is_file() else None
        if image is not None and level_complete(image[:, :, ::-1]):
            screens[row["level"]] = dict(level=row["level"], step=row["step"], frame=row["t"])
    return list(screens.values())


def compare(rows, actions, datasets, trace):
    """Measure exact overlap with the trainer. Executed only after a game ends."""
    for source in datasets:
        with np.load(source, allow_pickle=False) as data:
            if actions != json.loads(str(data["actions"])):
                continue
            digest = hashlib.sha256()
            for image, row in zip(data["images"], rows, strict=True):
                digest.update(image.tobytes())
                digest.update(json.dumps(row, sort_keys=True).encode())
            return dict(
                dataset=source.name,
                identical_actions=True,
                identical_views=digest.hexdigest() == trace,
            )
    return dict(identical_actions=False)


def audit(model, folder, datasets):
    model = Path(model)
    folder = Path(folder)
    trained = torch.load(model, weights_only=True, map_location="cpu")
    if (
        trained["format"] not in ("vision-v1", "vision-gru-v1")
        or {"visual", "pixels", "labels", "recent", "runs"} & trained.keys()
    ):
        raise ValueError("Expected stripped visual model")
    summary = json.loads((folder / "summary.json").read_text())
    fingerprint = file_hash(model)
    if fingerprint != summary["checkpoint"] or not summary["forward_only"] or summary["memory"]:
        raise ValueError("Evaluation and model disagree")
    mode = summary["mode"]
    if mode not in MODES or (mode == "adaptive" and trained["format"] != "vision-gru-v1"):
        raise ValueError("Invalid policy mode for checkpoint")
    sources = [Path(p) for p in datasets]
    hashes = {f["sha256"] for f in trained["sources"]}
    if sources and hashes != {file_hash(p) for p in sources}:
        raise ValueError("Supply all original training datasets for comparisons")
    trials = []
    paths = []
    for i in range(summary["trials"]):
        root = folder / f"trial-{i:03}"
        report = json.loads((root / "report.json").read_text())
        if report["checkpoint"] != fingerprint or report["trial"] != i:
            raise ValueError("Trial does not belong to this evaluation")
        if report["mode"] != mode:
            raise ValueError("Policy mode differs from the evaluation summary")
        if report.get("backend") != summary.get("backend"):
            raise ValueError("Inference backend differs from the evaluation summary")
        rows = json.loads((root / "trace.json").read_text())
        actions = check_trace(report, rows, root)
        screens = clear_screens(rows, root)
        if report["won"] and (
            [s["level"] for s in screens] != report["progress"]["advanced"]
            or screens[-1]["step"] >= report["progress"]["credits"]
        ):
            raise ValueError(f"Trial {i} lacks ordered LEVEL COMPLETE screenshots")
        paths.append(actions)
        result = dict(
            trial=i,
            won=report["won"],
            decisions=len(rows),
            frames=report["frames"],
            lives=rows[-1]["lives"],
            health=rows[-1]["hp"],
            progress=report["progress"],
            clear_screens=screens,
            trace=report["trace"],
        )
        if sources:
            result["training_comparison"] = compare(rows, actions, sources, report["trace"])
        trials.append(result)
    wins = sum(t["won"] for t in trials)
    distinct = len({t["trace"] for t in trials})
    if summary["wins"] != wins or summary["unique_traces"] != distinct:
        raise ValueError("Trial totals do not match the summary")
    common = 0
    for choices in zip(*paths, strict=False):
        if any(option != choices[0] for option in choices):
            break
        common += 1
    data = dict(
        model=model.name,
        mode=mode,
        sha256=fingerprint,
        wins=wins,
        runs=len(trials),
        unique_traces=distinct,
        common_initial_decisions=common,
        forward_only=True,
        retrieval_memory=False,
        trials=trials,
    )
    if "backend" in summary:
        data["backend"] = summary["backend"]
    (folder / "audit.json").write_text(json.dumps(data, indent=2) + "\n")
    print(f"Checked {len(trials)} uninterrupted games, {wins} wins, {distinct} distinct traces")
    print(folder / "audit.json")
    return data
