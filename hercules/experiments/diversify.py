"""Compose training examples from separately verified local variations.

The result is a proposed training dataset. Only a new forward-only game can
establish whether the changes remain compatible over the whole campaign.
"""

import hashlib
import json
import random
import zlib
from collections import defaultdict
from dataclasses import astuple
from pathlib import Path

import numpy as np

from ..agent.moves import Move
from ..agent.policy import frame
from ..agent.world import measure, picture
from .disturb import disturb
from .trials import Workers, cases, compare


def choose_sites(ref, report, seed):
    if report["trace"] != ref.meta["trace"] or report["reference_seed"] != ref.meta["seed"]:
        raise ValueError("Mismatched reference")
    jobs = {(c.step, c.kind, c.ticks): c for c in cases(ref, "train")}
    groups = defaultdict(list)
    for row in report["cases"]:
        if row["new_move"] or not row["aligned"]:
            continue
        key = row["step"], row["kind"], row["ticks"]
        if key not in jobs:
            raise ValueError("Only training cases are eligible")
        groups[row["step"]].append(jobs[key])
    rng = random.Random(seed)
    return [rng.choice(groups[step]) for step in sorted(groups)]


def record(game, ref, case):
    start = case.step
    saved = (ref.folder / f"{start}.z").read_bytes()
    if hashlib.sha256(saved).hexdigest() != case.sha256:
        raise ValueError("Unexpected state")
    game.resume(zlib.decompress(saved))
    if game.frame != ref.meta["rows"][start - 1]["t"]:
        raise ValueError("Unexpected starting frame")
    moves = ref.controller.actions
    altered = disturb(moves[ref.labels[start]].inputs(), case.kind, case.ticks)
    # A separate visual decision for each press, with no new macro or lookup table.
    presses = [Move("move", button, ticks) for button, ticks in altered]
    examples = []
    image = ref.images[start]
    changes = 0
    horizon = ref.meta["horizon"]
    for i in range(start, start + horizon + 1):
        for move in presses if i == start else [moves[ref.labels[i]]]:
            examples.append((image, list(astuple(move))))
            status, _ = game.step(move.inputs())
            if not status.health:
                raise ValueError("Interrupted variation")
            image = picture(game)
        state = measure(game)
        visible, match, _ = compare(ref, i, frame(image), state)
        changes += int(not visible)
        if state.frame != ref.meta["rows"][i]["t"]:
            raise ValueError("Variation changed total duration")
        if i > start + horizon - 3 and (not match or not np.array_equal(image, ref.images[i + 1])):
            return None
    return examples if changes else None


def ram_difference(game, ref, case):
    """Compare the altered end state against a clean run from the same snapshot."""
    altered = game.peek()
    game.resume(zlib.decompress((ref.folder / f"{case.step}.z").read_bytes()))
    for i in range(case.step, case.step + ref.meta["horizon"] + 1):
        game.step(ref.controller.actions[ref.labels[i]].inputs())
    clean = game.peek()
    return int(np.count_nonzero(np.frombuffer(altered, np.uint8) != np.frombuffer(clean, np.uint8)))


def drift(ref, report_path, output, workers, seed=57, horizon=96):
    """Apply each variation separately and look for delayed changes under the clean inputs."""
    report = json.loads(Path(report_path).read_text())
    sites = choose_sites(ref, report, seed)

    def probe(game, case):
        if not record(game, ref, case):
            raise ValueError("Expected a locally validated variation")
        stop = min(case.step + horizon, len(ref.images) - 2)
        first = None
        for i in range(case.step + ref.meta["horizon"] + 1, stop + 1):
            game.step(ref.controller.actions[ref.labels[i]].inputs())
            if not np.array_equal(frame(picture(game)), ref.pixels[i + 1, 0].numpy()):
                first = i - case.step
                break
        return dict(step=case.step, stage=case.stage, limit=stop - case.step, first_change=first)

    with Workers(workers) as pool:
        trials = pool.run(probe, sites)
    data = dict(
        seed=seed, trace=ref.meta["trace"], local_horizon=ref.meta["horizon"], trials=trials
    )
    Path(output).write_text(json.dumps(data, indent=2) + "\n")
    print("Later changes", sum(t["first_change"] is not None for t in trials), "of", len(trials))


def diversify(ref, report_path, output, workers, seed=57, *, match_ram=False):
    report = json.loads(Path(report_path).read_text())
    sites = choose_sites(ref, report, seed)

    def verify(game, case):
        examples = record(game, ref, case)
        if examples and match_ram:
            difference = ram_difference(game, ref, case)
            return (None if difference else examples), difference
        return examples, None

    with Workers(workers) as pool:
        segments = pool.run(verify, sites)
    cursor = 0
    examples = []
    accepted = []

    def append_until(end):
        for i in range(cursor, end):
            examples.append((ref.images[i], list(astuple(ref.controller.actions[ref.labels[i]]))))

    for case, (segment, _) in zip(sites, segments, strict=True):
        if not segment:
            continue
        if cursor > case.step:
            raise ValueError("Overlapping corrections")
        append_until(case.step)
        examples.extend(segment)
        cursor = case.step + ref.meta["horizon"] + 1
        accepted.append(dict(stage=case.stage, step=case.step, kind=case.kind, ticks=case.ticks))
    if not accepted:
        raise ValueError("No verified variations")
    append_until(len(ref.images))
    images, labels = zip(*examples, strict=True)
    manifest = dict(
        seed=seed,
        trace=ref.meta["trace"],
        variations=accepted,
        decisions=len(labels),
        stages=sorted({v["stage"] for v in accepted}),
    )
    if match_ram:
        manifest["ram_differences"] = [
            dict(step=case.step, bytes=diff)
            for case, (_, diff) in zip(sites, segments, strict=True)
        ]
    output = Path(output)
    np.savez_compressed(
        output,
        images=np.stack(images),
        actions=json.dumps(labels),
        composition=json.dumps(manifest),
    )
    output.with_suffix(".json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("Composed", len(labels), "decisions with", len(accepted), "variations", flush=True)
