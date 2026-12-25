"""Freeze successful alternate paths before comparing pixel-only controllers."""

import hashlib
import json
import zlib
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import numpy as np

from ..agent.dataset import file_hash
from ..agent.policy import Controller, frame
from ..agent.temporal import HISTORY
from ..agent.world import measure, new_game, picture
from ..sim import Game, Paths
from ..verify import check_files
from .disturb import disturb
from .stages import DECISIONS, FRAMES, outcome
from .transfer import first_split
from .trials import Workers


@dataclass(frozen=True)
class Route:
    name: str
    stage: int
    donor: str
    split: int
    fault: str | None
    offsets: tuple[int, ...]
    clear_frame: int
    ticks: int = 6
    interrupted: bool = False


# The two stage-one paths were found by a different policy in the previous
# study. The stage-nine donor learned a separate successful demonstration.
LATE = (16, 48, 96, 160, 224, 288)
ROUTES = (
    Route("release", 1, "adapt-ppo.pt", 270, "release", LATE, 43163),
    Route("left", 1, "adapt-ppo.pt", 270, "wrong", LATE, 41529),
    Route("alternate", 9, "branches.pt", 2862, None, (0, 16, 33, 64, 112, 160, 208), 210382),
)

# Selected solely from donor completions, before fitting or evaluating V2.
# These errors come from different held-out sites than the original suite.
FRESH = (
    Route("short-delay", 1, "adapt-ppo.pt", 448, "delay", (8, 24, 48, 64), 37691, 4),
    Route("long-delay", 1, "adapt-ppo.pt", 448, "delay", (8, 24, 48, 64), 37221, 8),
    Route("late-turn", 9, "adapt-ppo.pt", 3031, "wrong", (8, 12, 20, 56), 208523, 12),
)

INTERRUPTED = tuple(
    replace(r, name="mid-" + r.name, offsets=(32, 80, 144, 192), interrupted=True) for r in ROUTES
)
SUITES = {"unfamiliar-paths-v1": ROUTES, "fresh-paths-v2": FRESH, "mid-press-v2": INTERRUPTED}


def split_press(action):
    (mask, duration), *tail = action
    if duration < 2:
        raise ValueError("Cannot interrupt a single tick")
    ticks = min(12, duration // 2)
    return ((mask, ticks),), ((mask, duration - ticks), *tail)


def digest(image):
    return hashlib.sha256(frame(image).tobytes()).digest()


def write_screen(path, image):
    if not cv2.imwrite(str(path), image[:, :, ::-1]):
        raise OSError(path)
    return file_hash(path)


def record(game, ref, route, known, output):
    checkpoint = Path("checkpoints") / route.donor
    prior = max(
        (a for a in ref.meta["anchors"] if a["step"] <= route.split), key=lambda a: a["step"]
    )
    if prior["split"] != "test":
        raise ValueError("Expected a held-out starting position")
    archive = (ref.folder / f"{prior['step']}.z").read_bytes()
    if hashlib.sha256(archive).hexdigest() != prior["sha256"]:
        raise ValueError("Bad route snapshot")
    game.resume(zlib.decompress(archive))
    donor = Controller(checkpoint, sample_seed=None if route.fault else 1)
    if route.fault:
        for im in ref.images[route.split - HISTORY - 2 : route.split + 1]:
            move = donor.choose(im)
        if move != ref.controller.actions[ref.labels[route.split]]:
            raise ValueError("Donor disagrees with the opening")
        action = disturb(move.inputs(), route.fault, route.ticks)
    else:
        step, move = first_split(ref, donor)
        if step != route.split:
            raise ValueError("Alternate split changed")
        action = move.inputs()
    for step in range(prior["step"], route.split):
        game.step(ref.controller.actions[ref.labels[step]].inputs())
        if not np.array_equal(picture(game), ref.images[step + 1]):
            raise ValueError("Route prefix diverged")
    w = measure(game)
    level = w.level
    recent = deque(ref.images[route.split - HISTORY - 1 : route.split + 1], maxlen=HISTORY + 3)
    points = []
    trace = hashlib.sha256()
    for offset in range(DECISIONS):
        sampled = offset in route.offsets
        partial = route.interrupted and sampled
        if partial:
            prefix, tail = split_press(action)
            status, _ = game.step(prefix)
            point = measure(game)
            if outcome(w, point, level, game.last_image, bool(status.health)):
                raise ValueError("Donor finished before the interruption")
            # Only the recipient sees the intermediate observation. Resume the
            # donor's original hold to prove that this path can still finish.
            views = [*recent, picture(game)][-(HISTORY + 3) :]
            game.save(1)
            status, _ = game.step(tail)
        else:
            status, _ = game.step(action)
        before, w = w, measure(game)
        image = picture(game)
        recent.append(image)
        trace.update(json.dumps(action).encode())
        trace.update(image.tobytes())
        stop = outcome(before, w, level, game.last_image, bool(status.health))
        if stop:
            if stop != "clear" or w.frame != route.clear_frame or len(points) != len(route.offsets):
                raise ValueError(f"Donor path changed for {route.name} at {w.frame}")
            capture = write_screen(output / f"{route.name}.png", game.last_image)
            print(route.name, "donor clear", offset, w.frame, flush=True)
            return dict(
                route=route.name,
                stage=route.stage,
                split=route.split,
                donor=route.donor,
                sha256=file_hash(checkpoint),
                trace=trace.hexdigest(),
                clear_frame=w.frame,
                clear_offset=offset,
                capture=capture,
                points=points,
            )
        if sampled:
            if not partial:
                point, views = w, recent
                game.save(1)
            name = f"{route.name}-{offset:03}"
            path = output / f"{name}.npz"
            np.savez(
                path,
                state=np.frombuffer(zlib.compress(game.export(1), 1), dtype=np.uint8),
                images=np.stack(views),
            )
            points.append(
                dict(
                    name=name,
                    offset=offset,
                    start={**point.summary(), **point.engine()},
                    novel_views=sum(digest(im) not in known for im in views),
                    sha256=file_hash(path),
                )
            )
            if partial:
                points[-1]["elapsed"] = prefix[0][1]
        action = donor.choose(image).inputs()
    raise ValueError("Donor failed to finish")


def reserve_routes(ref, output, workers, *, fresh=False, interrupted=False):
    if ref.meta["seed"] != 115:
        raise ValueError("The published donors require reference seed 115")
    known = {digest(im) for im in ref.images}
    output.mkdir(parents=True, exist_ok=False)
    protocol = "fresh-paths-v2" if fresh else "unfamiliar-paths-v1"
    if interrupted:
        protocol = "mid-press-v2"
    routes = SUITES[protocol]
    with Workers(min(workers, len(routes))) as pool:
        records = pool.run(lambda g, r: record(g, ref, r, known, output), routes)
    if fresh:
        for r, spec in zip(records, routes, strict=True):
            r.update(fault=spec.fault, ticks=spec.ticks)
    manifest = dict(
        protocol=protocol,
        reference=ref.meta["trace"],
        seed=ref.meta["seed"],
        routes=records,
    )
    check_bank(manifest, ref)
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def from_boot(game, ref, route, offset):
    """Run the donor from power-on and return only the last nine real views."""
    new_game(game)
    donor = Controller(Path("checkpoints") / route.donor, sample_seed=None if route.fault else 1)
    recent = deque(maxlen=HISTORY + 3)
    for step in range(route.split + offset + 1):
        image = picture(game)
        recent.append(image)
        action = donor.choose(image).inputs()
        if step <= route.split:
            if not np.array_equal(image, ref.images[step]):
                raise ValueError("Power-on route prefix diverged")
            clean = ref.controller.actions[ref.labels[step]].inputs()
            if step < route.split or route.fault:
                if action != clean:
                    raise ValueError("Donor disagrees with the opening")
            elif action == clean:
                raise ValueError("Missing alternate route")
            if step == route.split and route.fault:
                action = disturb(action, route.fault, route.ticks)
        if step == route.split + offset and route.interrupted:
            action, _ = split_press(action)
        game.step(action)
    recent.append(picture(game))
    return np.stack(recent)


def assess(
    game, bank, model, point, folder, stage, lookahead, *, live_views=None, swap_at=None, gpu=False
):
    path = bank / (point["name"] + ".npz")
    if file_hash(path) != point["sha256"]:
        raise ValueError("Route artifact changed")
    with np.load(path, allow_pickle=False) as source:
        if live_views is None:
            images = source["images"]
            game.resume(zlib.decompress(source["state"].tobytes()))
        else:
            if not game.forward_only or not np.array_equal(live_views, source["images"]):
                raise ValueError("Power-on views differ from the original handoff")
            images = live_views
    w = measure(game)
    if {**w.summary(), **w.engine()} != point["start"]:
        raise ValueError("Route state drift")
    policy = Controller(model, lookahead=lookahead, gpu=gpu)
    if swap_at is not None and (policy.planner is None or live_views is None):
        raise ValueError("A one-move intervention requires a planning model and a power-on test")
    # Feed just the same nine views to all policies. No donor commands,
    # route identifier, frame number or state information go into inference.
    for im in images[:-1]:
        policy.observe(im)
    image = images[-1]
    start = w.frame
    level = w.level
    trace = hashlib.sha256()
    actions = []
    intervention = None
    stop = "decision_limit"
    for decision in range(DECISIONS):
        # Flip search for one choice. Keep that executed action in the
        # controller's actual history for all subsequent decisions.
        policy.lookahead = not lookahead if decision == swap_at else lookahead
        move = policy.choose(image)
        if w.frame - start + move.frames > FRAMES:
            stop = "frame_limit"
            break
        action = move.inputs()
        if decision == swap_at:
            intervention = dict(
                decision=decision,
                frame=w.frame,
                prefix=trace.hexdigest(),
                lookahead=policy.lookahead,
                action=action,
            )
        trace.update(image.tobytes())
        trace.update(json.dumps(action).encode())
        actions.append(action)
        status, _ = game.step(action)
        before, w = w, measure(game)
        reason = outcome(before, w, level, game.last_image, bool(status.health))
        if reason:
            stop = reason
            break
        image = picture(game)
    stem = folder / point["name"]
    capture = write_screen(stem.with_suffix(".png"), game.last_image)
    row = dict(
        name=point["name"],
        stage=stage,
        stop=stop,
        decisions=len(actions),
        frames=w.frame - start,
        final_frame=w.frame,
        lives=w.lives,
        hp=w.health,
        trace=trace.hexdigest(),
        capture=capture,
    )
    if policy.planner is not None:
        row["overrides"] = policy.overrides
        row["lookahead"] = lookahead
    if getattr(policy, "backend", None):
        row["backend"] = policy.backend
    if swap_at is not None:
        if intervention is None:
            raise ValueError("Run ended before the requested decision")
        row["intervention"] = intervention
    stem.with_suffix(".json").write_text(json.dumps(dict(**row, actions=actions)))
    print(model.name, point["name"], stop, len(actions), w.frame, flush=True)
    return row


def check_bank(data, ref):
    if (
        data["protocol"] not in SUITES
        or data["reference"] != ref.meta["trace"]
        or data["seed"] != ref.meta["seed"]
    ):
        raise ValueError("Wrong route bank")
    routes = SUITES[data["protocol"]]
    for r, route in zip(data["routes"], routes, strict=True):
        if (
            r["route"] != route.name
            or r["stage"] != route.stage
            or r["split"] != route.split
            or r["clear_frame"] != route.clear_frame
            or r["donor"] != route.donor
            or r["sha256"] != file_hash(Path("checkpoints") / route.donor)
            or (routes == FRESH and (r["fault"], r["ticks"]) != (route.fault, route.ticks))
        ):
            raise ValueError("Unexpected donor path")
        for p, offset in zip(r["points"], route.offsets, strict=True):
            if (
                p["name"] != f"{route.name}-{offset:03}"
                or p["offset"] != offset
                # The engine's level IDs skip 4.
                or p["start"]["level"] != ref.meta["rows"][route.split - 1]["level"]
                or not 0 < p["novel_views"] <= HISTORY + 3
                or (routes != ROUTES and p["novel_views"] != HISTORY + 3)
                or (route.interrupted and not 1 <= p["elapsed"] <= 12)
            ):
                raise ValueError("Unexpected handoff")


def candidates(ref, bank, model, output, *, gpu=False):
    """Diagnose whether search could propose the donor's next input.

    Run independently of evaluation. Inferring a donor action from a window
    is only valid when its sampling rule admits exactly one move.
    """
    manifest = bank / "manifest.json"
    data = json.loads(manifest.read_text())
    check_bank(data, ref)
    if data["protocol"] == "mid-press-v2":
        raise ValueError("Interrupted moves have no new donor decision at handoff")
    rows = []
    for route in data["routes"]:
        for point in route["points"]:
            path = bank / (point["name"] + ".npz")
            if file_hash(path) != point["sha256"]:
                raise ValueError("Route artifact changed")
            with np.load(path, allow_pickle=False) as source:
                images = source["images"]
            policy = Controller(model, gpu=gpu)
            if policy.planner is None:
                raise ValueError("Expected a planning model")
            donor = Controller(Path("checkpoints") / route["donor"])
            for image in images:
                _, _, scores = policy.observe(image)
                _, _, teacher = donor.observe(image)
            permitted = (teacher[0] >= teacher.max() - donor.margin).nonzero().flatten()
            if len(permitted) != 1:
                raise ValueError("Ambiguous donor move at handoff")
            target = donor.actions[permitted.item()].inputs()
            offered = (
                policy.candidates.tolist()
                if policy.session is not None
                else policy.planner.candidates(scores)[0].tolist()
            )
            order = scores[0].argsort(descending=True).tolist()
            matches = {i for i, action in enumerate(policy.actions) if action.inputs() == target}
            rows.append(
                dict(
                    name=point["name"],
                    donor_input=target,
                    prior_rank=next((i + 1 for i, a in enumerate(order) if a in matches), None),
                    offered=bool(matches.intersection(offered)),
                    candidate_indices=offered,
                )
            )
    report = dict(
        bank=file_hash(manifest),
        sha256=file_hash(model),
        width=len(rows[0]["candidate_indices"]),
        points=rows,
    )
    output.write_text(json.dumps(report, indent=2) + "\n")
    print("Donor move in candidates", sum(p["offered"] for p in rows), "of", len(rows))


def play_routes(
    ref, bank, models, output, workers, *, lookahead=True, boot_points=None, swap_at=None, gpu=False
):
    manifest = bank / "manifest.json"
    fingerprint = file_hash(manifest)
    data = json.loads(manifest.read_text())
    check_bank(data, ref)
    if len({m.stem.casefold() for m in models}) != len(models):
        raise ValueError("Use distinct model names")
    points = [
        (p, route)
        for r, route in zip(data["routes"], SUITES[data["protocol"]], strict=True)
        for p in r["points"]
        if not boot_points or p["name"] in boot_points
    ]
    if boot_points and len(points) != len(boot_points):
        raise ValueError("Unknown or duplicate handoff")
    if swap_at is not None and (
        not boot_points or len(points) != 1 or len(models) != 1 or not 0 <= swap_at < DECISIONS
    ):
        raise ValueError("Use one --boot-point, one model and a valid zero-based decision")
    hashes = {m: file_hash(m) for m in models}
    output.mkdir(parents=True, exist_ok=False)
    for m in models:
        (output / m.stem).mkdir()
    jobs = [(m, p, route) for p, route in points for m in models]

    def play(game, job):
        model, point, route = job
        live = from_boot(game, ref, route, point["offset"]) if boot_points else None
        return assess(
            game,
            bank,
            model,
            point,
            output / model.stem,
            route.stage,
            lookahead,
            live_views=live,
            swap_at=swap_at,
            gpu=gpu,
        )

    if boot_points:
        paths = Paths.local()
        check_files(paths)

        def fresh(job):
            with Game(paths, forward_only=True) as game:
                return play(game, job)

        with ThreadPoolExecutor(workers) as pool:
            rows = list(pool.map(fresh, jobs))
    else:
        with Workers(workers) as pool:
            rows = pool.run(play, jobs)
    if file_hash(manifest) != fingerprint:
        raise ValueError("Route bank changed during comparison")
    for i, m in enumerate(models):
        if file_hash(m) != hashes[m]:
            raise ValueError("Policy changed during comparison")
        trials = rows[i :: len(models)]
        report = dict(
            protocol=data["protocol"],
            reference=data["reference"],
            bank=fingerprint,
            model=m.name,
            sha256=hashes[m],
            decision_limit=DECISIONS,
            frame_limit=FRAMES,
            clears=sum(r["stop"] == "clear" for r in trials),
            trials=trials,
        )
        if boot_points:
            report["forward_only"] = True
        (output / m.stem / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        print(m.name, report["clears"], "of", len(trials))
