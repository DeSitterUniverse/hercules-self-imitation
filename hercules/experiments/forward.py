"""A longer test starting from BIOS with no snapshots, warmup data or supplied actions."""

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from ..agent.dataset import file_hash
from ..agent.moves import Move
from ..agent.policy import Controller, frame
from ..agent.world import measure, new_game, picture
from ..sim import Game, Paths
from ..verify import check_files
from .disturb import disturb
from .reference import KINDS
from .trials import cases, compare


def attempt(paths, ref, model, step, kind, horizon):
    controller = Controller(model)
    digest = hashlib.sha256()
    recent = []
    changed = False
    stop = "horizon"
    elapsed = 0
    with Game(paths, forward_only=True) as game:
        world = new_game(game)
        for i in range(step + horizon + 1):
            image = picture(game)
            move = controller.choose(image)
            action = move.inputs()
            if i <= step and (
                move != Move(**ref.meta["rows"][i]["move"])
                or not np.array_equal(image, ref.images[i])
            ):
                raise ValueError(f"Diverged before injection at {i}")
            if i == step and kind != "clean":
                action = disturb(action, kind, 6)
            if i > step and move.frames > 300:
                stop = "overrun"
                break
            before = world
            status, _ = game.step(action)
            world = measure(game)
            digest.update(image.tobytes())
            digest.update(json.dumps(action).encode())
            if i >= step:
                visible, match, _ = compare(ref, i, frame(picture(game)), world)
                if i == step:
                    changed = not visible
                else:
                    recent.append(match)
                elapsed = i - step
            if not status.health or world.lives < before.lives:
                stop = "death"
                break
            if i > step and world.mode == 4:
                stop = "result"
                break
    if kind == "clean" and (changed or not all(recent) or elapsed != horizon):
        raise ValueError("Clean power-on control did not match")
    return dict(
        kind=kind,
        step=step,
        ticks=0 if kind == "clean" else 6,
        changed=changed,
        completed=elapsed,
        stop=stop,
        aligned=stop == "horizon" and all(recent[-3:]),
        aligned_at_eight=len(recent) >= 8 and all(recent[5:8]),
        matching_states=sum(recent),
        final=world.summary(),
        trace=digest.hexdigest(),
    )


def stress(ref, models, output, workers, horizon=64):
    step = min(c.step for c in cases(ref, "test"))
    if horizon < 8 or step + horizon + 1 >= len(ref.images):
        raise ValueError("Insufficient reference data for the requested length")
    paths = Paths.local()
    check_files(paths)
    models = list(map(Path, models))
    entries = [dict(model=m.name, sha256=file_hash(m), trials=[]) for m in models]
    with ThreadPoolExecutor(workers) as pool:
        jobs = [
            (i, pool.submit(attempt, paths, ref, m, step, k, horizon))
            for i, m in enumerate(models)
            for k in ("clean", *KINDS)
        ]
        for i, job in jobs:
            result = job.result()
            entries[i]["trials"].append(result)
            print(models[i].name, result["kind"], result["stop"], result["completed"], flush=True)
    data = dict(
        protocol="power-on-fault-v1",
        reference=ref.meta["trace"],
        forward_only=True,
        horizon=horizon,
        policies=entries,
    )
    Path(output).write_text(json.dumps(data, indent=2) + "\n")
