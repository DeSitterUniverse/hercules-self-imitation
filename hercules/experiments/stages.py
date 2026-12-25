"""Play from one held-out disturbance until a visible stage clear or failure."""

import hashlib
import json
from dataclasses import replace

import cv2
import numpy as np

from ..agent.dataset import file_hash
from ..agent.ending import level_complete
from ..agent.policy import Controller
from ..agent.temporal import HISTORY
from ..agent.world import measure, new_game, picture
from ..sim import LEFT, RIGHT
from .trials import Case, cases, initial, inject

DECISIONS = 750
FRAMES = 50_000


def assessment_cases(ref):
    """Include one unmodified continuation for every held-out position."""
    for case in cases(ref, "test"):
        if case.kind == "delay":
            yield replace(case, kind="clean", ticks=0)
        yield case


def nearby_cases(ref, site):
    """Repeat the same faults on the first, middle and last later copy of this move."""
    for anchor in ref.meta["anchors"]:
        if anchor["step"] != site or anchor["split"] != "test":
            continue
        positions = [
            step for step in range(site + 1, anchor["stop"]) if ref.labels[step] == ref.labels[site]
        ]
        if positions:
            tests = [c for c in assessment_cases(ref) if c.step == site]
            for step in sorted({positions[0], positions[len(positions) // 2], positions[-1]}):
                for case in tests:
                    yield replace(case, step=step, anchor=site)


def reversals(ref):
    """Test a new position, error type and duration inside each reserved window."""
    ticks = 8
    for anchor in ref.meta["anchors"]:
        if anchor["split"] != "test":
            continue
        for step in range(anchor["step"] + 1, anchor["stop"]):
            move = ref.controller.actions[ref.labels[step]]
            if not 12 <= move.frames <= 256:
                continue
            buttons = [b for b, duration in move.inputs() for _ in range(duration)]
            if all(b & (LEFT | RIGHT) in (LEFT, RIGHT) for b in buttons[:ticks]):
                case = Case(
                    step, anchor["stage"], "reverse", ticks, anchor["sha256"], anchor["step"]
                )
                yield replace(case, kind="clean", ticks=0)
                yield case
                break


def outcome(previous, current, level, image, survived):
    if not survived or not current.health or current.lives < previous.lives:
        return "death"
    if current.level != level:
        return "left_stage"
    if current.mode == 4 and level_complete(image):
        return "clear"
    return None


def prime(ref, case, checkpoint, mode, gpu):
    policy = Controller(checkpoint, mode=mode, gpu=gpu)
    # Eight preceding images plus the image at the decision being changed.
    # Subsequent decisions use only what this emulator actually renders.
    for image in ref.images[max(0, case.step - HISTORY - 2) : case.step + 1]:
        intended = policy.choose(image)
    if intended != ref.controller.actions[ref.labels[case.step]]:
        raise ValueError("Policy disagrees with the clean input at the injection site")
    return policy


def agree(policies, image):
    """Only policies emitting identical pad commands may share a console."""
    commands = {name: p.choose(image) for name, p in policies.items()}
    first = next(iter(commands.values()))
    for name, move in commands.items():
        if move.inputs() != first.inputs():
            del policies[name]
    return first


def continuation(game, policies, level, *, image=None, survived=True):
    """Play until a visible clear, a failure or the shared budget expires."""
    world = measure(game)
    start = world.frame
    # After a restore the emulator has no current framebuffer. The verified
    # last view at a route handoff supplies the first policy observation.
    stop = None if image is not None else outcome(world, world, level, game.last_image, survived)
    digest = hashlib.sha256()
    moves = []
    while not stop:
        if len(moves) >= DECISIONS:
            stop = "decision_limit"
            break
        view = picture(game) if image is None else image
        move = agree(policies, view)
        image = None
        if world.frame - start + move.frames > FRAMES:
            stop = "frame_limit"
            break
        action = move.inputs()
        moves.append(action)
        digest.update(view.tobytes())
        digest.update(json.dumps(action).encode())
        status, _ = game.step(action)
        previous, world = world, measure(game)
        stop = outcome(previous, world, level, game.last_image, bool(status.health))

    return dict(
        stop=stop,
        decisions=len(moves),
        frames=world.frame - start,
        final_frame=world.frame,
        lives=world.lives,
        hp=world.health,
        trace=digest.hexdigest(),
    ), moves


def capture_trial(game, stem, row, moves):
    capture = stem.with_suffix(".png")
    if not cv2.imwrite(str(capture), game.last_image[:, :, ::-1]):
        raise OSError(capture)
    if row["stop"] == "clear" and not level_complete(cv2.imread(str(capture))[:, :, ::-1]):
        raise ValueError("Saved capture is missing the LEVEL COMPLETE heading")
    result = dict(**row, capture=file_hash(capture))
    stem.with_suffix(".json").write_text(json.dumps(dict(**result, actions=moves)))
    print(stem.parent.name, stem.name, row["stop"], len(moves), row["final_frame"], flush=True)
    return result


def run_trial(game, ref, case, policies, episode, folders):
    level = ref.meta["rows"][case.step - 1]["level"]
    result, moves = continuation(game, policies, level, survived=episode.survived)
    row = dict(
        stage=case.stage,
        level=level,
        step=case.step,
        kind=case.kind,
        ticks=case.ticks,
        changed=episode.changed,
        **result,
    )
    return {
        mode: capture_trial(game, folders[mode] / f"{case.step:04}-{case.kind}", row, moves)
        for mode in policies
    }


def play(game, ref, case, model, folders, gpu):
    results = {}
    while len(results) < len(folders):
        # On disagreement replay from the original snapshot, never midway.
        policies = {
            mode: prime(ref, case, model, mode, gpu) for mode in folders if mode not in results
        }
        _, episode = initial(game, ref, case)
        results.update(run_trial(game, ref, case, policies, episode, folders))
    return results


def from_boot(game, ref, case, model, mode, folders, gpu):
    """Independently reproduce a selected site without any state transfer."""
    if not game.forward_only:
        raise ValueError("Power-on checks require a forward-only game")
    policy = Controller(model, mode=mode, gpu=gpu)
    new_game(game)
    for i in range(case.step + 1):
        image = picture(game)
        move = policy.choose(image)
        if move != ref.controller.actions[ref.labels[i]] or not np.array_equal(
            image, ref.images[i]
        ):
            raise ValueError(f"Clean prefix diverged at decision {i}")
        if i < case.step:
            game.step(move.inputs())
    _, episode = inject(game, ref, case, measure(game), move.inputs())
    return run_trial(game, ref, case, {mode: policy}, episode, folders)[mode]


def summarize(rows):
    faults = [r for r in rows if r["kind"] != "clean"]

    def counts(group):
        return dict(trials=len(group), clears=sum(r["stop"] == "clear" for r in group))

    return dict(
        clean=counts([r for r in rows if r["kind"] == "clean"]),
        faults=counts(faults),
        changed=counts([r for r in faults if r["changed"]]),
        by_kind={
            k: counts([r for r in faults if r["kind"] == k])
            for k in sorted({r["kind"] for r in faults})
        },
    )
