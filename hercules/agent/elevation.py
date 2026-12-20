"""Learn to avoid irreversible descents by testing sustained inputs before a fall."""

import json
import zlib

import cv2

from .moves import JUMP, L1, PUNCH, R1, RIGHT, SWORD, UP, Move
from .recover import extend
from .search import snapshot
from .world import measure


def ancestor(search, node, index):
    """Reconstruct any prefix of this very episode from a verified ancestor."""
    g = search.games[0]
    for file in reversed(sorted(search.folder.glob("save-*.json"))):
        info = json.loads(file.read_text())
        path = info["path"]
        if len(path) > index or path != node.history[: len(path)]:
            continue
        data = zlib.decompress(file.with_suffix(".z").read_bytes())
        g.resume(data)
        g.last_image = cv2.imread(str(file.with_suffix(".png")))[:, :, ::-1]
        for row in node.history[len(path) : index]:
            move = Move(*row["move"])
            g.step(move.inputs())
            search.frames += move.frames
        w = measure(g)
        expected = node.history[index - 1] if index else info["world"]
        if any(expected[k] != v for k, v in w.summary().items()):
            raise RuntimeError("Ancestor drift")
        return snapshot(g, w, node.history[:index])
    return None


def alternatives(search, node):
    """Find every recent major drop and resample the final approach at small intervals."""
    hist = node.history
    falls = [
        i
        for i in range(max(1, len(hist) - 100), len(hist))
        if hist[i]["y"] - hist[i - 1]["y"] >= 200
        and hist[i]["scene"] == hist[i - 1]["scene"] == node.world.scene
    ]
    for i in reversed(falls):
        start = ancestor(search, node, max(0, i - 1))
        if not start:
            continue
        entries = [start]
        g = search.games[0]
        g.resume(start.state)
        for row in hist[i - 1 : i + 1]:
            for mask, frames in Move(*row["move"]).inputs():
                while frames:
                    m = Move("move", mask, min(10, frames))
                    frames -= m.frames
                    g.step(m.inputs())
                    search.frames += m.frames
                    s = entries[-1]
                    t = measure(g)
                    if not t.hero or t.scene != start.world.scene:
                        break
                    entries.append(snapshot(g, t, extend(s.history, [(s.world, m, t)])))
        peak = hist[i - 1]["y"]
        options = [
            o for o in entries if o.world.y < peak + 35 and o.world.x > hist[i - 1]["x"] - 400
        ]
        if options:
            yield options, peak


def recover_altitude(search, node):
    n = len(search.games)
    choices = [RIGHT | JUMP, RIGHT | SWORD, RIGHT | PUNCH, RIGHT | UP, JUMP]
    for options, top in alternatives(search, node):
        print("rerouting before descent", options[0].world.x, options[-1].world.x, top, flush=True)
        for mask in choices:
            trials = [(s, (Move("move", mask, 116),)) for s in reversed(options)]
            survivors = []
            for i in range(0, len(trials), n):
                batch = trials[i : i + n]
                outcomes = list(
                    search.pool.map(search.trial, [(j, o, p) for j, (o, p) in enumerate(batch)])
                )
                search.frames += sum(m.frames for _, p in batch for m in p)
                search.round += 1
                for j, stages in enumerate(outcomes):
                    if not stages:
                        continue
                    s = stages[-1][-1]
                    if s.y < top + 175 and s.x > options[-1].world.x + 48:
                        survivors.append(
                            snapshot(search.games[j], s, extend(batch[j][0].history, stages))
                        )
            if not survivors:
                continue
            print(
                "held",
                mask,
                "survivors",
                [(o.world.x, o.world.y, o.world.hero.anim) for o in survivors],
                flush=True,
            )
            for _ in range(18):
                batch = sorted(
                    survivors, key=lambda s: s.world.x + 5 * s.world.health, reverse=True
                )[:n]
                moves = [Move("move", mask, 112)]
                plans = [(j, s, moves) for j, s in enumerate(batch)]
                for j in range(len(batch), n):
                    s = batch[j % len(batch)]
                    extra = search.rng.choice([SWORD, PUNCH, L1, R1, 0])
                    plans.append((j, s, (Move("move", mask | extra, 12), Move("move", mask, 100))))
                outcomes = list(search.pool.map(search.trial, plans))
                search.frames += sum(m.frames for _, _, p in plans for m in p)
                search.round += 1
                survivors = []
                for j, stages in enumerate(outcomes):
                    if not stages:
                        continue
                    s = stages[-1][-1]
                    before = plans[j][1]
                    if s.y < top + 220 and s.x >= before.world.x - 12:
                        survivors.append(
                            snapshot(search.games[j], s, extend(before.history, stages))
                        )
                if not survivors:
                    break
                best = max(survivors, key=lambda o: o.world.x + 3 * o.world.health)
                print("alternate", best.world.summary(), flush=True)
                if best.world.x > node.world.x + 64:
                    return best
    return None
