"""Hand a second policy control partway through a different successful exploration."""

import hashlib
import json
import zlib
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..agent.dataset import file_hash
from ..agent.ending import level_complete
from ..agent.policy import Controller
from ..agent.temporal import HISTORY
from ..agent.world import measure, picture
from .trials import Workers


@dataclass
class Handoff:
    step: int
    state: bytes
    images: tuple
    start: dict


def first_split(ref, donor):
    """Advance the donor's sampler only while its input history is still on the reference."""
    for i, image in enumerate(ref.images):
        move = donor.choose(image)
        if move.inputs() != ref.controller.actions[ref.labels[i]].inputs():
            return i, move
    raise ValueError("The selected seed has no alternate continuation")


def collect(game, ref, donor, limit):
    split, choice = first_split(ref, donor)
    prior = [a for a in ref.meta["anchors"] if a["step"] <= split]
    if not prior:
        raise ValueError("No practice snapshot precedes the split")
    anchor = max(prior, key=lambda a: a["step"])
    start = anchor["step"]
    saved = (ref.folder / f"{start}.z").read_bytes()
    if hashlib.sha256(saved).hexdigest() != anchor["sha256"]:
        raise ValueError("Snapshot integrity error")
    game.resume(zlib.decompress(saved))
    rows = ref.meta["rows"]
    for i in range(start, split):
        game.step(ref.controller.actions[ref.labels[i]].inputs())
        if not np.array_equal(picture(game), ref.images[i + 1]):
            raise ValueError("Practice snapshot diverged from the common prefix")
    origin = measure(game)
    if any(rows[split - 1][k] != v for k, v in {**origin.engine(), **origin.summary()}.items()):
        raise ValueError("Invalid pre-handoff state")
    known = {r["phase"] for r in rows if r["level"] == origin.level}
    # The recipient needs the preceding eight images to fill a nine-view window.
    previous = deque(ref.images[max(0, split - HISTORY - 1) : split + 1], maxlen=HISTORY + 2)
    points = []
    for i in range(split, split + limit):
        if i > split:
            choice = donor.choose(previous[-1])
        game.step(choice.inputs())
        w = measure(game)
        if w.level != origin.level or w.lives < origin.lives or not w.health:
            break
        if w.mode == 4 and level_complete(game.last_image):
            if len(points) != 2:
                raise ValueError("No distinct playable phase on this continuation")
            return points, dict(step=i, frame=w.frame, level=w.level, health=w.health)
        if i == split or (len(points) == 1 and w.mode == origin.mode and w.phase not in known):
            game.save(1)
            at = {**w.summary(), **w.engine()}
            points.append(Handoff(i, game.export(1), (*previous, picture(game)), at))
        previous.append(picture(game))
    raise ValueError("The donor did not demonstrate a visible stage clear")


def play(game, point, checkpoint, limit, budget):
    policy = Controller(checkpoint)
    for image in point.images[:-1]:
        policy.observe(image)
    game.resume(point.state)
    w = measure(game)
    if point.start != {**w.summary(), **w.engine()}:
        raise ValueError("Handoff state changed")
    image = point.images[-1]
    phases = [w.phase]
    digest = hashlib.sha256()
    stop = "limit"
    completed = 0
    for _ in range(limit):
        move = policy.choose(image)
        if w.frame + move.frames - point.start["t"] > budget:
            stop = "frame_limit"
            break
        digest.update(image.tobytes())
        digest.update(json.dumps(move.inputs()).encode())
        status, _ = game.step(move.inputs())
        completed += 1
        w = measure(game)
        if not status.health or w.lives < point.start["lives"]:
            stop = "death"
            break
        if w.level != point.start["level"]:
            stop = "left_stage"
            break
        if w.mode == 4 and level_complete(game.last_image):
            stop = "clear"
            break
        if w.phase != phases[-1]:
            phases.append(w.phase)
        image = picture(game)
    return dict(
        model=checkpoint.name,
        sha256=file_hash(checkpoint),
        step=point.step,
        trace=digest.hexdigest(),
        completed=completed,
        stop=stop,
        phases=phases,
        final=w.summary(),
    )


def transfer(ref, models, output, workers, donor, seed, limit=320, budget=24000):
    models = list(map(Path, models))
    with Workers(workers) as pool:
        points, clear = collect(pool.games[0], ref, Controller(donor, sample_seed=seed), limit)
        jobs = [(point, model) for point in points for model in models]
        trials = pool.run(lambda g, args: play(g, *args, limit, budget), jobs)
    report = dict(
        protocol="alternate-continuation-v1",
        reference=ref.meta["trace"],
        donor=dict(model=donor.name, sha256=file_hash(donor), seed=seed, clear=clear),
        limit=limit,
        frame_budget=budget,
        handoffs=[dict(step=p.step, start=p.start) for p in points],
        trials=trials,
    )
    Path(output).write_text(json.dumps(report, indent=2) + "\n")
    print(
        "Alternate continuation", len(trials), "trials", sum(t["stop"] == "clear" for t in trials)
    )
