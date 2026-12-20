"""Unattended exploration, self-imitation and fresh-console verification."""

from __future__ import annotations

import json
from pathlib import Path

from .dataset import index
from .search import train as explore


def record(folder):
    if (folder / "latest").exists():
        return json.loads(index(folder).with_suffix(".json").read_text())
    return None


def improved(before, after):
    """Prefer measurable progress over time spent at the same obstacle."""
    if before is None or after.get("complete"):
        return True
    if before["engine"]["level"] != after["engine"]["level"]:
        return True
    a, b = before["world"], after["world"]
    if after["engine"]["mode"] == 3:
        return b["t"] > a["t"] + 400
    old, new = [
        d["path"][-1].get("meters", (0, 0))[-1] if d["path"] else 0 for d in (before, after)
    ]
    if old or new:
        return not old or new < old
    return b["x"] > a["x"] + 180 or b["y"] < a["y"] - 160 or b["hp"] > a["hp"] + 16


def learn(folder, workers=8, rounds=500, seed=17, batches=None, runs=3):
    """Resume as needed. An explicit batch limit applies to exploration only."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    failures = 0
    batch = 0
    info = record(folder)
    while not info or not info.get("complete"):
        if (folder / "stop").exists() or (batches is not None and batch >= batches):
            print("Exploration paused", folder, flush=True)
            return
        offset = info["round"] if info else 0
        # When an approach repeatedly fails, go back progressively farther.
        depth = (0, 0, 900, 2400, 5000, 10000)[min(failures, 5)]
        print("Exploration batch", batch + 1, "retries", failures, "rewind", depth, flush=True)
        explore(
            folder, workers, rounds, seed + offset + batch, revisit=failures % 2 == 1, rewind=depth
        )
        if (folder / "stop").exists():
            return
        latest = record(folder)
        if not latest:
            raise RuntimeError("No exploration checkpoint was produced")
        failures = 0 if improved(info, latest) else failures + 1
        info = latest
        batch += 1
    if (folder / "stop").exists():
        return
    import torch

    from .audit import audit
    from .dataset import collect
    from .evaluate import evaluate
    from .policy import export, train

    dataset = folder / "verified.npz"
    collect(folder, dataset)
    candidate = folder / "training.pt"
    deployed = folder / "vision.pt"
    for attempt in range(3):
        if (folder / "stop").exists():
            return
        train(
            [dataset],
            candidate,
            epochs=60 + 20 * attempt,
            threads=min(5, workers),
            seed=seed + attempt,
        )
        model = torch.load(candidate, weights_only=True, map_location="cpu")
        if model["errors"]:
            continue
        export(candidate, deployed)
        results = folder / f"evaluation-{attempt}"
        reports = evaluate(deployed, results, len(info["path"]), runs, workers=min(workers, runs))
        data = audit(deployed, results, [dataset])
        if all(r["won"] for r in reports):
            return data
    raise RuntimeError("No model passed every full-game trial. Training data and logs retained.")
