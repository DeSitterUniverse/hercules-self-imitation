"""Compare independent searches without demonstrations under a shared frame cap."""

import json
from pathlib import Path
from time import monotonic

from ..agent.dataset import file_hash, index
from ..agent.search import FrameBudget, FrameLimitReached, train


def discover(output, seeds, workers, frames):
    if workers < 2 or frames < 12_000 or not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Use distinct seeds, at least two workers and at least 12,000 frames")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    report = dict(protocol="empty-search-v1", frame_limit=frames, workers=workers, searches=[])
    for seed in seeds:
        folder = output / f"seed-{seed}"
        budget = FrameBudget(frames)
        start = monotonic()
        try:
            train(folder, workers, rounds=500, seed=seed, budget=budget)
        except FrameLimitReached:
            pass
        elapsed = monotonic() - start
        path = index(folder).with_suffix(".json")
        checkpoint = json.loads(path.read_text())
        record = dict(
            seed=seed,
            frames=budget.used,
            seconds=round(elapsed, 2),
            hit_limit=budget.exhausted,
            checkpoint_frames=checkpoint["frames"],
            checkpoint_sha256=file_hash(path),
            decisions=len(checkpoint["path"]),
            complete=checkpoint["complete"],
            last=checkpoint["world"],
            engine=checkpoint["engine"],
        )
        report["searches"].append(record)
        (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        print("Discovery", record, flush=True)
        if (folder / "stop").exists():
            break
    return report
