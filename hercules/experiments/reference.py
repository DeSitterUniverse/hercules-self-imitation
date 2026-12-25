"""Capture an audited policy's observations and a reproducible set of practice states."""

import hashlib
import json
import random
import zlib
from dataclasses import asdict
from pathlib import Path

import numpy as np

from ..agent import DEFAULT_MODEL
from ..agent.dataset import file_hash
from ..agent.ending import card
from ..agent.policy import Controller
from ..agent.world import measure, new_game, picture
from ..sim import Game, Paths
from ..verify import check_files
from .learning import Reference

KINDS = ("delay", "release", "wrong")


def windows(screens, seed, horizon=8):
    """Sample disjoint windows stratified by stage. Leave a gap around transitions."""
    rng = random.Random(seed)
    start = 4
    for stage, screen in enumerate(screens, 1):
        end = screen["step"] - 2
        count = min(9, (end - start) // (horizon + 5))
        if count < 3:
            raise ValueError(f"Stage {stage} too short for the requested horizon")
        order = list(KINDS)
        rng.shuffle(order)
        for i in range(count):
            lo = start + (end - start) * i // count
            hi = start + (end - start) * (i + 1) // count - horizon
            yield dict(
                stage=stage,
                split="test" if i % 3 == 1 else "train",
                kind=order[i // 3],
                start=rng.randrange(lo, hi - 1),
                stop=hi,
            )
        start = screen["step"] + 5


def prepare(folder, model, audit, seed=115):
    """Run from BIOS. Reject the reference unless it reproduces the published trace."""
    folder, model = Path(folder), Path(model)
    source = json.loads(Path(audit).read_text())
    if (
        source["sha256"] != file_hash(model)
        or source["mode"] != "classic"
        or not source["forward_only"]
        or not source["trials"][0]["won"]
        or len(source["trials"][0]["clear_screens"]) != 10
    ):
        raise ValueError("Expected a winning audit for this policy")
    trial = source["trials"][0]
    horizon = 8
    plan = list(windows(trial["clear_screens"], seed, horizon))
    paths = Paths.local()
    check_files(paths)
    controller = Controller(model, mode="classic")
    folder.mkdir(exist_ok=False, parents=True)
    digest = hashlib.sha256()
    rows, images, anchors = [], [], []
    with Game(paths, boot=True) as game:
        w = new_game(game)
        boot = dict(step=-1, **w.summary(), **w.engine())
        for step in range(trial["decisions"]):
            image = picture(game)
            move = controller.choose(image)
            images.append(image)
            if plan and plan[0]["stop"] <= step:
                print("No suitable input in window", plan.pop(0), flush=True)
            if (
                plan
                and step >= plan[0]["start"]
                and w.mode in (1, 2, 3)
                and w.health
                and not w.loading
                and move.inputs()[0][0]
                and 12 <= move.frames <= 256
            ):
                anchor = plan.pop(0)
                game.save(1)
                state = zlib.compress(game.export(1), 1)
                (folder / f"{step}.z").write_bytes(state)
                anchors.append(dict(**anchor, step=step, sha256=hashlib.sha256(state).hexdigest()))
            game.step(move.inputs())
            w = measure(game)
            row = dict(step=step, move=asdict(move), **w.summary(), **w.engine())
            if title := card(w, game.last_image):
                row["card"] = title
            rows.append(row)
            digest.update(image.tobytes())
            digest.update(json.dumps(row, sort_keys=True).encode())
            if (step + 1) % 100 == 0:
                print("Reference", step + 1, "states", len(anchors), flush=True)
    if digest.hexdigest() != trial["trace"] or rows[-1].get("card") != "the_end":
        raise ValueError("Reference diverged from the audited game")
    meta = dict(
        model=source["sha256"],
        trace=trial["trace"],
        seed=seed,
        horizon=horizon,
        anchors=anchors,
        boot=boot,
        rows=rows,
    )
    np.savez_compressed(
        folder / "reference.npz", images=np.stack(images), metadata=json.dumps(meta)
    )
    print("Verified trace", trial["trace"], "states", len(anchors), flush=True)


def reference(folder, model=DEFAULT_MODEL, evidence="results/classic-cpu.json"):
    """Create local practice states once. Never distribute console snapshots."""
    folder = Path(folder)
    if not folder.exists():
        prepare(folder, model, evidence)
    return Reference(folder / "reference.npz", model)
