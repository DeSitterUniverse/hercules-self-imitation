"""Unattended exploration, self-imitation and fresh-console verification."""

from __future__ import annotations

import json
from datetime import datetime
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
    from ..experiments.adapt import train as train_adaptive
    from .audit import audit
    from .dataset import collect
    from .evaluate import evaluate
    from .policy import train

    # Rerunning a completed search should leave its earlier weights and evidence intact.
    training = folder / datetime.now().strftime("training-%Y%m%d-%H%M%S-%f")
    training.mkdir()
    dataset = training / "verified.npz"
    collect(folder, dataset)
    for attempt in range(3):
        if (folder / "stop").exists():
            return
        target = training / f"attempt-{attempt}"
        base = target / "classic.pt"
        errors = train(
            dataset,
            base,
            epochs=60 + 20 * attempt,
            threads=min(5, workers),
            seed=seed + attempt,
        )
        if errors:
            continue
        results = target / "evaluation"
        decisions = len(info["path"])
        evaluate(base, results, decisions, runs, workers=min(workers, runs))
        data = audit(base, results, [dataset])
        if data["wins"] != runs:
            continue
        if (folder / "stop").exists():
            return
        # Freeze the verified network. Training the GRU cannot alter its Classic actions.
        target = target / "adaptive"
        deployed = train_adaptive(target, base, results / "audit.json", workers)
        verified = target / "evaluation"
        evaluate(deployed, verified, decisions, runs, mode="adaptive", workers=min(workers, runs))
        data = audit(deployed, verified, [dataset])
        if data["wins"] == runs:
            return data
    raise RuntimeError("No model passed every full-game trial. Training data and logs retained.")
