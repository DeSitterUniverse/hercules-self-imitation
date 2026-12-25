"""Play from one held-out disturbance until a visible stage clear or failure."""

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from ..agent.dataset import file_hash
from ..agent.ending import level_complete
from ..agent.policy import Controller
from ..agent.temporal import HISTORY
from ..agent.world import measure, new_game, picture
from ..sim import LEFT, RIGHT, Game, Paths
from ..verify import check_files
from .trials import Case, Workers, cases, initial, inject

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


def prime(ref, case, checkpoint, *, gpu=False):
    policy = Controller(checkpoint, gpu=gpu)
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


def continuation(game, ref, episode, policies):
    case = episode.case
    world = measure(game)
    start = world.frame
    level = ref.meta["rows"][case.step - 1]["level"]
    stop = outcome(world, world, level, game.last_image, episode.survived)
    digest = hashlib.sha256()
    moves = []
    while not stop:
        if len(moves) >= DECISIONS:
            stop = "decision_limit"
            break
        image = picture(game)
        move = agree(policies, image)
        if world.frame - start + move.frames > FRAMES:
            stop = "frame_limit"
            break
        action = move.inputs()
        moves.append(action)
        digest.update(image.tobytes())
        digest.update(json.dumps(action).encode())
        status, _ = game.step(action)
        previous, world = world, measure(game)
        stop = outcome(previous, world, level, game.last_image, bool(status.health))

    return dict(
        stage=case.stage,
        level=level,
        step=case.step,
        kind=case.kind,
        ticks=case.ticks,
        changed=episode.changed,
        stop=stop,
        decisions=len(moves),
        frames=world.frame - start,
        final_frame=world.frame,
        lives=world.lives,
        hp=world.health,
        trace=digest.hexdigest(),
    ), moves


def capture_trial(game, folder, model, row, moves):
    stem = folder / f"{row['step']:04}-{row['kind']}"
    capture = stem.with_suffix(".png")
    if not cv2.imwrite(str(capture), game.last_image[:, :, ::-1]):
        raise OSError(capture)
    if row["stop"] == "clear" and not level_complete(cv2.imread(str(capture))[:, :, ::-1]):
        raise ValueError("Saved capture is missing the LEVEL COMPLETE heading")
    result = dict(**row, capture=file_hash(capture))
    stem.with_suffix(".json").write_text(json.dumps(dict(**result, actions=moves)))
    print(model.name, stem.name, row["stop"], len(moves), row["final_frame"], flush=True)
    return result


def play(game, ref, case, folders, *, gpu=False):
    results = {}
    while len(results) < len(folders):
        # On disagreement, the other policies restart at the same *initial*
        # snapshot with fresh visual history. No policy ever resumes mid-trial.
        policies = {m: prime(ref, case, m, gpu=gpu) for m in folders if m not in results}
        _, episode = initial(game, ref, case)
        row, moves = continuation(game, ref, episode, policies)
        for model, policy in policies.items():
            trial = dict(row, backend=policy.backend) if gpu else row
            results[model] = capture_trial(game, folders[model], model, trial, moves)
    return results


def from_boot(paths, ref, case, model, folder, *, gpu=False):
    """Independently reproduce a selected site without any state transfer."""
    policy = Controller(model, gpu=gpu)
    with Game(paths, forward_only=True) as game:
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
        row, moves = continuation(game, ref, episode, {model: policy})
        if gpu:
            row["backend"] = policy.backend
        return capture_trial(game, folder, model, row, moves)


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


def stages(
    ref, models, output, workers, *, reverse=False, nearby_step=None, boot_step=None, gpu=False
):
    models, output = list(map(Path, models)), Path(output)
    if not models or len({m.stem.casefold() for m in models}) != len(models):
        raise ValueError("Use distinct model names")
    hashes = {m: file_hash(m) for m in models}
    if reverse:
        protocol, cases_to_play = "stage-reverse-v1", reversals(ref)
    elif nearby_step is not None:
        protocol, cases_to_play = "stage-nearby-v1", nearby_cases(ref, nearby_step)
    else:
        protocol, cases_to_play = "stage-recovery-v1", assessment_cases(ref)
    jobs = list(cases_to_play)
    if boot_step is not None:
        jobs = [c for c in jobs if c.step == boot_step]
    if not jobs:
        raise ValueError("Missing held-out positions")
    folders = {m: output / m.stem if len(models) > 1 else output for m in models}
    if len(models) > 1:
        output.mkdir(parents=True, exist_ok=False)
    for folder in folders.values():
        folder.mkdir(parents=True, exist_ok=False)
    if boot_step is None:
        with Workers(workers) as pool:
            results = pool.run(lambda game, case: play(game, ref, case, folders, gpu=gpu), jobs)
    else:
        paths = Paths.local()
        check_files(paths)
        with ThreadPoolExecutor(workers) as pool:
            tasks = [
                {
                    m: pool.submit(from_boot, paths, ref, c, m, folder, gpu=gpu)
                    for m, folder in folders.items()
                }
                for c in jobs
            ]
            results = [{m: task.result() for m, task in group.items()} for group in tasks]
    if any(file_hash(m) != hashes[m] for m in models):
        raise ValueError("Checkpoint changed during evaluation")
    metadata = dict(
        protocol=protocol,
        forward_only=boot_step is not None,
        reference=ref.meta["trace"],
        seed=ref.meta["seed"],
        decision_limit=DECISIONS,
        frame_limit=FRAMES,
    )
    if nearby_step is not None:
        metadata["anchor"] = nearby_step
    for m, folder in folders.items():
        rows = [result[m] for result in results]
        report = dict(
            **metadata, model=m.name, sha256=hashes[m], summary=summarize(rows), trials=rows
        )
        (folder / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        print(m.name, report["summary"], flush=True)
