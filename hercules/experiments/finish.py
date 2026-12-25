"""Replay every difference in stage success from BIOS, then keep playing."""

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict

import cv2
import numpy as np

from ..agent.audit import check_trace, clear_screens
from ..agent.dataset import file_hash
from ..agent.ending import card
from ..agent.evaluate import progress
from ..agent.moves import Move
from ..agent.policy import Controller
from ..agent.world import measure, new_game, picture
from ..sim import Game, Paths
from ..verify import check_files
from .disturb import disturb

DECISIONS = 4096
FRAMES = 300_000


def differences(reports):
    """Choose each disturbance with at least one clear and one failure."""
    indexed = []
    for report in reports:
        cases = [r for r in report["trials"] if r["kind"] != "clean"]
        rows = {(r["step"], r["kind"]): r for r in cases}
        if len(rows) != len(cases):
            raise ValueError("Duplicate test case")
        if indexed and rows.keys() != indexed[0].keys():
            raise ValueError("Different test cases")
        for key, row in rows.items():
            if indexed and any(row[k] != indexed[0][key][k] for k in ("ticks", "stage", "changed")):
                raise ValueError("Different disturbance at the same position")
        indexed.append(rows)
    return [
        [rows[key] for rows in indexed]
        for key in sorted(indexed[0], reverse=True)
        if len({rows[key]["stop"] == "clear" for rows in indexed}) > 1
    ]


def verify_replay(report, rows, root, case, stop):
    """Audit the executed input, original stage and any later ending from disk."""
    check_trace(report, rows, root)
    site = case["step"]
    if [row["step"] for row in rows if "executed" in row] != [site]:
        raise ValueError("Expected one disturbed action")
    intended = rows[site]["move"]
    expected = disturb(Move(**intended).inputs(), case["kind"], case["ticks"])
    if tuple(map(tuple, rows[site]["executed"])) != expected:
        raise ValueError("Unexpected injected action")
    screens = clear_screens(rows, root)
    terminal = site + case["decisions"]
    observed = dict(level=case["level"], step=terminal, frame=case["final_frame"])
    if (observed in screens) != (case["stop"] == "clear"):
        raise ValueError("Visible stage outcome disagrees with the primary trial")
    account = report["progress"]
    if (stop == "the_end") != report["won"]:
        raise ValueError("Unconfirmed ending")
    if report["won"] and (
        len(screens) != 10
        or [s["level"] for s in screens] != account["advanced"]
        or screens[-1]["step"] >= account["credits"]
        or account["life_drops"]
    ):
        raise ValueError("Missing uninterrupted clear and ending evidence")
    return screens


def attempt(paths, ref, model, case, folder, *, gpu=False):
    site, kind = case["step"], case["kind"]
    root = folder / model.stem / f"{site:04}-{kind}"
    root.mkdir(parents=True)
    policy = Controller(model, gpu=gpu)
    digest, stage_digest = hashlib.sha256(), hashlib.sha256()
    terminal = site + case["decisions"]
    rows = []
    stop = "decision_limit"
    with Game(paths, forward_only=True) as game:
        w = new_game(game)
        boot = dict(step=-1, **w.summary(), **w.engine())
        for step in range(DECISIONS):
            image = picture(game)
            move = policy.choose(image)
            if step <= site and (
                move != ref.controller.actions[ref.labels[step]]
                or not np.array_equal(image, ref.images[step])
            ):
                raise ValueError(f"Clean prefix diverged at {step}")
            if game.frame + move.frames > FRAMES:
                stop = "frame_limit"
                break
            action = move.inputs()
            if step == site:
                action = disturb(action, kind, case["ticks"])
                if sum(n for _, n in action) != move.frames:
                    raise ValueError("Fault changed action duration")
            game.step(action)
            before, w = w, measure(game)
            row = dict(step=step, move=asdict(move), **w.summary(), **w.engine())
            if step == site:
                row["executed"] = action
            title = card(w, game.last_image)
            if title:
                row["card"] = title
            rows.append(row)
            digest.update(image.tobytes())
            digest.update(json.dumps(row, sort_keys=True).encode())
            if site < step <= terminal:
                stage_digest.update(image.tobytes())
                stage_digest.update(json.dumps(action).encode())
            if w.mode == 4 or step == terminal:
                capture = root / f"event-{step}.png"
                if not cv2.imwrite(str(capture), game.last_image[:, :, ::-1]):
                    raise OSError(capture)
            if step == terminal:
                if (
                    stage_digest.hexdigest() != case["trace"]
                    or w.frame != case["final_frame"]
                    or file_hash(capture) != case["capture"]
                ):
                    raise ValueError("Stage trajectory changed on replay")
                if case["stop"] != "clear":
                    stop = case["stop"]
                    break
            if w.lives < before.lives:
                stop = "life_loss"
                break
            if title == "the_end":
                stop = title
                break
            if (step + 1) % 500 == 0:
                print(model.name, root.name, step + 1, w.frame, flush=True)

        if len(rows) <= terminal:
            raise ValueError("Run ended before the original stage outcome")
        account = progress([boot, *rows])
        report = dict(
            memory=False,
            forward_only=game.forward_only,
            events=[boot],
            actions=len(rows),
            frames=game.frame,
            last=w.summary(),
            progress=account,
            won="the_end" in account,
        )
    trace = root / "trace.json"
    trace.write_text(json.dumps(rows))
    screens = verify_replay(report, json.loads(trace.read_text()), root, case, stop)
    result = dict(
        model=model.name,
        step=site,
        kind=kind,
        ticks=case["ticks"],
        intended=rows[site]["move"],
        executed=rows[site]["executed"],
        stage_stop=case["stop"],
        stage_trace=stage_digest.hexdigest(),
        stage_capture=case["capture"],
        trace=digest.hexdigest(),
        stop=stop,
        clear_screens=screens,
        **report,
    )
    if gpu:
        result["backend"] = policy.backend
    (root / "result.json").write_text(json.dumps(result, indent=2))
    print(model.name, root.name, stop, len(screens), w.frame, flush=True)
    return result


def finish(ref, models, reports, output, workers, *, gpu=False):
    paths = Paths.local()
    check_files(paths)
    if len(models) < 2 or len({m.stem.casefold() for m in models}) != len(models):
        raise ValueError("Need at least two distinct policies")
    hashes = {m.name: file_hash(m) for m in models}
    sources = []
    for model in models:
        report = json.loads((reports / model.stem / "report.json").read_text())
        if (
            report["protocol"] != "stage-recovery-v1"
            or report["forward_only"]
            or report["reference"] != ref.meta["trace"]
            or report["seed"] != ref.meta["seed"]
            or report["sha256"] != hashes[model.name]
        ):
            raise ValueError("Expected matching primary stage reports")
        sources.append(report)
    jobs = [pair for group in differences(sources) for pair in zip(models, group, strict=True)]
    output.mkdir(parents=True, exist_ok=False)
    with ThreadPoolExecutor(workers) as pool:
        trials = list(pool.map(lambda job: attempt(paths, ref, *job, output, gpu=gpu), jobs))
    if any(file_hash(m) != hashes[m.name] for m in models):
        raise ValueError("Model changed while playing")
    data = dict(
        protocol="campaign-after-fault-v1",
        reference=ref.meta["trace"],
        seed=ref.meta["seed"],
        models=hashes,
        decision_limit=DECISIONS,
        frame_limit=FRAMES,
        trials=trials,
    )
    (output / "report.json").write_text(json.dumps(data, indent=2) + "\n")
