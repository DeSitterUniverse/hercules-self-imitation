"""Fine policy improvement at a collision. Optimize take-off point and timing."""

from .moves import JUMP, LEFT, RIGHT, Move
from .recover import extend
from .search import snapshot


def leap(search, node):
    n = len(search.games)
    trial = []
    heights = []
    for direction in (RIGHT | JUMP, JUMP, LEFT | JUMP):
        for t in range(0, 37, 2):
            for hold in [12, 26, 40]:
                motions = [Move("move", LEFT, t)] if t else []
                motions.extend([Move("move", direction, hold), Move("move", RIGHT, 75 - hold)])
                trial.append(tuple(motions))
    for i in range(0, len(trial), n):
        opts = trial[i : i + n]
        rs = list(search.pool.map(search.trial, [(j, node, p) for j, p in enumerate(opts)]))
        search.round += 1
        search.frames += sum(m.frames for p in opts for m in p)
        for j, stages in enumerate(rs):
            if not stages:
                continue
            s = stages[-1][-1]
            heights.append((s.y, s.x, s.hero.anim))
            if s.x > node.world.x + 5 or s.y < node.world.y - 110 and s.x > node.world.x - 64:
                print("new foothold", opts[j], s.summary(), flush=True)
                return snapshot(search.games[j], s, extend(node.history, stages))
    print("leap heights", sorted(set(heights))[:6], flush=True)
    return None
