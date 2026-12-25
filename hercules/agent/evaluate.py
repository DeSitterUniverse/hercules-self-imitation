"""Run a frozen visual policy from power-on with snapshot commands disabled."""

from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path

import cv2

from ..sim import Game, Paths
from ..verify import check_files
from .dataset import file_hash
from .ending import card
from .policy import Controller
from .world import measure, new_game, picture


def progress(events):
    """Count consecutive clears, requiring both end cards to confirm the last one."""
    cleared = []
    losses = []
    prior_lives = None
    result = None
    current = 1
    credits = None
    for event in events:
        level = event["level"]
        if prior_lives is not None and event["lives"] < prior_lives:
            losses.append(event["step"])
        prior_lives = event["lives"]
        title = event.get("card")
        if title:
            if result == level == current and event["mode"] == 4 and len(cleared) == 9:
                if title == "credits":
                    credits = event["step"]
                elif title == "the_end" and credits is not None and credits < event["step"]:
                    return dict(
                        advanced=cleared + [level],
                        unconfirmed_result=None,
                        life_drops=losses,
                        credits=credits,
                        the_end=event["step"],
                    )
            continue
        if event["mode"] == 4 and event["scene"] in (0, 1) and level == current:
            result = level
        elif (
            result
            and level
            and level != result
            and level not in cleared
            and event["mode"] in (1, 2, 3)
            and not event["loading"]
            and event["hp"]
        ):
            cleared.append(result)
            current = level
            result = None
            credits = None
    return dict(advanced=cleared, unconfirmed_result=result, life_drops=losses)


def evaluate(
    checkpoint,
    folder,
    decisions,
    runs=1,
    *,
    memory=False,
    speed=None,
    workers=1,
    sample_seed=None,
    gpu=False,
):
    if min(decisions, runs, workers) < 1 or speed is not None and workers != 1:
        raise ValueError("Use a positive run length and only one display worker")
    checkpoint = Path(checkpoint)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    paths = Paths.local()
    check_files(paths)
    fingerprint = file_hash(checkpoint)

    def attempt(trial):
        if file_hash(checkpoint) != fingerprint:
            raise ValueError("Policy changed during evaluation")
        seed = None if sample_seed is None else sample_seed + trial
        controller = Controller(checkpoint, neural_only=not memory, sample_seed=seed, gpu=gpu)
        root = folder / f"trial-{trial:03}"
        root.mkdir(exist_ok=True)
        viewer = None
        if speed is not None:
            from ..play import Viewer

            viewer = Viewer(speed, checkpoint, root, seed)
        with viewer or nullcontext(), Game(paths, forward_only=True, display=viewer) as game:
            w = new_game(game)
            digest = hashlib.sha256()
            events = [dict(step=-1, **w.summary(), **w.engine())]
            print("boot", trial, w.summary(), flush=True)
            rows = []
            for step in range(decisions):
                image = picture(game)
                move = controller.choose(image)
                # The readout is exclusively for logging. The controller gets only pixels.
                if viewer:
                    stage = min(10, len(progress(events)["advanced"]) + 1)
                    viewer.begin(step, stage, game.frame, move, controller.hist.images)
                game.step(move.inputs())
                nxt = measure(game)
                row = dict(step=step, move=asdict(move), **nxt.summary(), **nxt.engine())
                title = card(nxt, game.last_image)
                if title:
                    row["card"] = title
                    cv2.imwrite(str(root / f"{title}.png"), game.last_image[:, :, ::-1])
                    print("card", trial, title, game.frame, flush=True)
                rows.append(row)
                digest.update(image.tobytes())
                digest.update(json.dumps(row, sort_keys=True).encode())
                if (
                    title
                    or nxt.mode == 4
                    or (w.scene, w.lives, w.level, w.mode, w.outcome, w.loading)
                    != (
                        nxt.scene,
                        nxt.lives,
                        nxt.level,
                        nxt.mode,
                        nxt.outcome,
                        nxt.loading,
                    )
                ):
                    events.append(row)
                    cv2.imwrite(str(root / f"event-{step}.png"), game.last_image[:, :, ::-1])
                w = nxt
                if title == "the_end" and "the_end" in progress(events):
                    break
                if (step + 1) % 100 == 0:
                    print("policy", trial, step + 1, w.summary(), flush=True)
            cv2.imwrite(str(root / "end.png"), game.last_image[:, :, ::-1])
            account = progress(events)
            report = dict(
                checkpoint=fingerprint,
                forward_only=game.forward_only,
                trial=trial,
                sample_seed=seed,
                actions=len(rows),
                trace=digest.hexdigest(),
                last=w.summary(),
                events=events,
                progress=account,
                won="the_end" in account,
                memory=memory,
                frames=game.frame,
            )
            if controller.backend:
                report["backend"] = controller.backend
            (root / "trace.json").write_text(json.dumps(rows))
            (root / "report.json").write_text(json.dumps(report, indent=2))
            print("evaluated", trial, len(rows), report["last"], report["trace"], flush=True)
            if viewer and report["won"]:
                viewer.finish()
        return report

    if workers == 1:
        reports = list(map(attempt, range(runs)))
    else:
        with ThreadPoolExecutor(min(workers, runs)) as pool:
            reports = list(pool.map(attempt, range(runs)))
    summary = dict(
        checkpoint=fingerprint,
        trials=len(reports),
        wins=sum(r["won"] for r in reports),
        unique_traces=len({r["trace"] for r in reports}),
        forward_only=all(r["forward_only"] for r in reports),
        memory=memory,
        sample_seed=sample_seed,
        progress=[r["progress"] for r in reports],
    )
    if "backend" in reports[0]:
        summary["backend"] = reports[0]["backend"]
    (folder / "summary.json").write_text(json.dumps(summary, indent=2))
    print("evaluation", summary, flush=True)
    return reports
