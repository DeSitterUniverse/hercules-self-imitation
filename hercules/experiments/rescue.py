"""Practice changing timing after partial or dropped presses on training windows."""

import json
from dataclasses import replace

import numpy as np
import torch

from ..agent.dataset import file_hash
from ..agent.durations import OFFSETS, adjustable, extend
from ..agent.policy import Controller
from ..agent.world import measure, picture
from ..sim import LEFT
from .branches import RESERVED, clean_trial
from .stages import outcome
from .trials import Case, Workers, restore_position


def windows(ref):
    return [a for a in ref.meta["anchors"] if a["split"] == "train" and a["stage"] not in RESERVED]


def original(ref, step):
    return ref.controller.actions[ref.labels[step]]


def start(game, ref, window):
    step = window["step"]
    case = Case(step, window["stage"], "clean", 0, window["sha256"])
    return restore_position(game, ref, case)


def scan(game, ref, w, output):
    """Take intermediate views without changing a single executed pad tick."""
    start(game, ref, w)
    views, rows = [], []
    for step in range(w["step"], w["stop"]):
        move = original(ref, step)
        (mask, duration), *tail = move.inputs()
        used = 0
        if adjustable(move):
            for offset in OFFSETS:
                if offset > duration - 4:
                    break
                game.step(((mask, offset - used),))
                used = offset
                views.append(picture(game))
                rows.append((step, offset))
        game.step(((mask, duration - used), *tail))
        if not np.array_equal(picture(game), ref.images[step + 1]):
            raise ValueError("Timing sweep changed the original outcome")
    path = output / f"window-{w['step']}.npz"
    np.savez(path, images=np.asarray(views), rows=np.asarray(rows, dtype=np.int64))
    print(path.stem, len(rows), flush=True)
    return dict(start=w["step"], stage=w["stage"], count=len(rows), sha256=file_hash(path))


def sites(ref):
    ends = clean_trial(ref)["clear_screens"]
    for w in windows(ref):
        end = ends[w["stage"] - 1]["step"]
        for i in range(w["step"], w["stop"]):
            if end - i <= 55 and adjustable(original(ref, i)):
                yield w, i


def options(move, offset, teacher):
    """Include the greedy response, the exact remainder and a different duration."""
    shorter = replace(move, hold=move.hold - offset)
    choices = [teacher]
    for option in (
        shorter,
        move,
        replace(move, hold=move.hold - 4),
        replace(move, hold=move.hold + 4),
    ):
        if option not in choices:
            choices.append(option)
        if len(choices) == 3:
            break
    return choices


def attempt(game, ref, policy, choices, index, stage, step, gap, rank, output, first_image):
    game.restore(2)
    w = measure(game)
    now, level = w.frame, w.level
    controller = Controller(policy)
    for im in ref.images[step - 7 : step + 1]:
        controller.observe(im)
    labels, images, damage = [], [], []
    stop = "limit"
    for i in range(140):
        # Restoring a core changes state, but does not redraw the framebuffer.
        image = picture(game) if i else first_image
        proposed = controller.choose(image)
        move = proposed if i else choices[rank]
        if not i and proposed != choices[0]:
            raise ValueError("Teacher prediction changed")
        status, _ = game.step(move.inputs())
        before, w = w, measure(game)
        labels.append(index[move])
        images.append(image)
        damage.append(max(0, before.health - w.health))
        reason = outcome(before, w, level, game.last_image, bool(status.health))
        if reason:
            stop = reason
            break
    path = output / f"play-{step}-{gap}-{rank}.npz"
    np.savez(
        path,
        images=np.stack([*images, picture(game)]),
        labels=np.asarray(labels, dtype=np.int64),
        damage=np.asarray(damage, dtype=np.int64),
    )
    return dict(
        step=step,
        stage=stage,
        gap=gap,
        rank=rank,
        first=labels[0],
        decisions=len(labels),
        frames=w.frame - now,
        stop=stop,
        sha256=file_hash(path),
    )


@torch.inference_mode()
def practice(game, ref, policy, index, output, job):
    window, step = job
    start(game, ref, window)
    for j in range(window["step"], step):
        game.step(original(ref, j).inputs())
    # At the exact anchor, restore_position verifies the hash and game
    # measurements. Only a real step produces a new image for comparison.
    if step > window["step"] and not np.array_equal(picture(game), ref.images[step]):
        raise ValueError("Unverified branch prefix")
    move = original(ref, step)
    mask = move.inputs()[0][0]
    offset = 8 if move.hold < 24 else 16
    game.save(1)
    trials = []
    for gap in (0, 4):
        game.restore(1)
        pad = [(mask, offset - gap)]
        if gap:
            pad.append((0 if mask else LEFT, gap))
        status, _ = game.step(tuple(pad))
        current = measure(game)
        if not status.health or current.lives < ref.meta["rows"][step - 1]["lives"]:
            raise ValueError("Loss before control returned")
        game.save(2)
        teacher = Controller(policy)
        for im in ref.images[step - 7 : step + 1]:
            teacher.observe(im)
        first_image = picture(game)
        choices = options(move, offset, teacher.choose(first_image))
        for rank in range(len(choices)):
            trials.append(
                attempt(
                    game,
                    ref,
                    policy,
                    choices,
                    index,
                    window["stage"],
                    step,
                    gap,
                    rank,
                    output,
                    first_image,
                )
            )
    print(step, *(r["stop"] for r in trials), flush=True)
    return trials


def collect(ref, policy, output, workers):
    if ref.meta["seed"] != 115:
        raise ValueError("Use the published split")
    fingerprint = file_hash(policy)
    teacher = Controller(policy)
    # The forced first move may be outside the original vocabulary. A teacher
    # that conditions on its previous action would see the wrong label.
    if teacher.planner is not None or teacher.actions != ref.controller.actions:
        raise ValueError("Practice requires a visual CNN or GRU with the reference actions")
    index = {a: i for i, a in enumerate(extend(ref.controller.actions))}
    output.mkdir(parents=True, exist_ok=False)
    with Workers(workers) as pool:
        scans = pool.run(lambda g, w: scan(g, ref, w, output), windows(ref))
        groups = pool.run(
            lambda g, job: practice(g, ref, policy, index, output, job), list(sites(ref))
        )
    if file_hash(policy) != fingerprint:
        raise ValueError("Teacher changed")
    data = dict(
        protocol="timing-rescue-v2",
        prior=fingerprint,
        reference=ref.meta["trace"],
        seed=ref.meta["seed"],
        reserved=RESERVED,
        windows=scans,
        trials=[t for group in groups for t in group],
    )
    (output / "report.json").write_text(json.dumps(data, indent=2) + "\n")
    print(len(data["trials"]), "branches,", sum(w["count"] for w in scans), "timing examples")
