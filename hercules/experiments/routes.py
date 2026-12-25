"""Recreate held-out starts without loading historical controllers.

Only the evaluator replays the short donor continuations in routes.json.
The controller gets nine views and chooses every input after the handoff.
"""

import hashlib
import json
import zlib
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..agent.policy import Controller
from ..agent.temporal import HISTORY
from ..agent.world import measure, new_game, picture
from .stages import capture_trial, continuation, outcome
from .trials import Case, restore_position

FIXTURE = Path(__file__).with_suffix(".json")
VIEWS = HISTORY + 3


@dataclass
class Start:
    stage: int
    point: dict
    images: np.ndarray
    state: bytes


def routes(ref):
    data = json.loads(FIXTURE.read_text())
    if ref.meta["trace"] != data["reference"] or ref.meta["seed"] != 115:
        raise ValueError("Route tests require the original campaign and reference seed 115")
    return data["routes"]


def split_press(action, elapsed):
    (mask, duration), *tail = action
    if not 0 < elapsed < duration:
        raise ValueError("Expected a handoff inside the first press")
    return ((mask, elapsed),), ((mask, duration - elapsed), *tail)


def check_start(game, point, images):
    world = measure(game)
    digest = hashlib.sha256(images.tobytes())
    digest.update(json.dumps({**world.summary(), **world.engine()}, sort_keys=True).encode())
    if len(images) != VIEWS or digest.hexdigest() != point["state"]:
        raise ValueError(f"Changed handoff at {point['name']}")


def record(game, ref, route):
    """Validate the donor's entire route before scoring any recipient."""
    split = route["split"]
    anchor = max((a for a in ref.meta["anchors"] if a["step"] <= split), key=lambda a: a["step"])
    if anchor["split"] != "test":
        raise ValueError("Route must start in a held-out window")
    case = Case(split, route["stage"], "clean", 0, anchor["sha256"], anchor["step"])
    world = restore_position(game, ref, case)
    level = world.level
    recent = deque(ref.images[split - VIEWS + 2 : split + 1], maxlen=VIEWS)
    points = {p["offset"]: p for p in route["starts"]}
    starts = []
    trace = hashlib.sha256()
    for i, action in enumerate(route["actions"]):
        point = points.get(i)
        partial = point and point["elapsed"]
        if partial:
            first, last = split_press(action, partial)
            status, _ = game.step(first)
            if outcome(world, measure(game), level, game.last_image, status.health):
                raise ValueError("Route stopped before the interrupted press")
        else:
            status, _ = game.step(action)
        if point:
            images = np.stack([*recent, picture(game)][-VIEWS:])
            check_start(game, point, images)
            game.save(1)
            starts.append(Start(route["stage"], point, images, zlib.compress(game.export(1), 1)))
        if partial:
            # The intermediate view never enters the donor's own history.
            status, _ = game.step(last)
        before, world = world, measure(game)
        image = picture(game)
        recent.append(image)
        trace.update(json.dumps(action).encode())
        trace.update(image.tobytes())
        stop = outcome(before, world, level, game.last_image, status.health)
        if stop:
            if (
                stop != "clear"
                or i + 1 != len(route["actions"])
                or world.frame != route["clear_frame"]
                or trace.hexdigest() != route["trace"]
                or len(starts) != len(route["starts"])
            ):
                raise ValueError(f"Donor path changed for {route['name']} at {world.frame}")
            print(route["name"], "verified donor clear", world.frame, flush=True)
            return starts
    raise ValueError("Donor failed to finish")


def from_boot(game, ref, route, point):
    """Independently reconstruct one start with the restore commands disabled."""
    if not game.forward_only:
        raise ValueError("Power-on checks require a forward-only game")
    new_game(game)
    recent = deque(maxlen=VIEWS)
    for step in range(route["split"]):
        image = picture(game)
        if not np.array_equal(image, ref.images[step]):
            raise ValueError("Power-on route prefix diverged")
        recent.append(image)
        game.step(ref.controller.actions[ref.labels[step]].inputs())
    for i, action in enumerate(route["actions"][: point["offset"] + 1]):
        recent.append(picture(game))
        if i == point["offset"] and point["elapsed"]:
            action, _ = split_press(action, point["elapsed"])
        game.step(action)
    recent.append(picture(game))
    return Start(route["stage"], point, np.stack(recent), b"")


def assess(game, start, model, mode, folder, gpu):
    if start.state:
        game.resume(zlib.decompress(start.state))
    check_start(game, start.point, start.images)
    policy = Controller(model, mode=mode, gpu=gpu)
    for image in start.images[:-1]:
        policy.observe(image)
    result, moves = continuation(game, {mode: policy}, measure(game).level, image=start.images[-1])
    point = start.point
    row = dict(name=point["name"], stage=start.stage, group=point["group"], **result)
    return capture_trial(game, folder / point["name"], row, moves)
