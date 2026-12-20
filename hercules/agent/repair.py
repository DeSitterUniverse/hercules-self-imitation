"""Revisit the approach to a dangerous encounter to retain more health."""

from .elevation import ancestor
from .moves import JUMP, PUNCH, RIGHT, SWORD, Move
from .recover import extend
from .search import snapshot


def vulnerable_section(history, threshold=36):
    """Find a costly passage along the present lane, before narrowing choices."""
    if len(history) < 3:
        return None
    now = history[-1]
    earliest = len(history) - 1
    for i in range(len(history) - 2, max(0, len(history) - 110), -1):
        r = history[i]
        if (
            abs(r["z"] - now["z"]) > 35
            or now["t"] - r["t"] > 4200
            or r["lives"] != now["lives"]
            or r["x"] > now["x"] + 400
            or now["x"] - r["x"] > 4200
            or r.get("meters", [0, 1])[1] == 0
        ):
            break
        earliest = i
    for i in range(earliest + 1, len(history)):
        r = history[i - 1]
        if r["hp"] - now["hp"] >= threshold and history[i]["hp"] < r["hp"]:
            return max(earliest, i - 3)
    return None


def repair(search, node, limit=65):
    w = node.world
    start = vulnerable_section(node.history)
    if start is None:
        return None
    prefix = ancestor(search, node, start + 1)
    if not prefix:
        return None
    high = prefix.world.x
    if high >= w.x - 100:
        return None
    print("repair", high, "to", w.x, "hp", prefix.world.health, "vs", w.health, flush=True)
    frontier = [prefix]
    n = len(search.games)
    rng = search.rng
    visited = {}
    reset = 0
    for i in range(limit):
        if (search.folder / "stop").exists():
            break
        trials = []
        for s in frontier:
            choices = [
                Move("move", RIGHT, rng.choice([54, 72, 108])),
                Move("jump", RIGHT, rng.choice([40, 64, 78])),
                Move("fly", RIGHT, 32, rng.choice([6, 14, 28])),
                Move("move", RIGHT | SWORD, 82),
                Move("move", RIGHT | PUNCH, 56),
                Move("move", RIGHT | JUMP, 82),
                Move("strike", RIGHT, 36, rng.choice([4, 12, 22])),
                Move("attack", RIGHT, 38),
            ]
            rng.shuffle(choices)
            for m in choices[: (n + len(frontier) - 1) // len(frontier)]:
                trials.append((s, (m,)))
        trials = trials[:n]
        results = list(
            search.pool.map(search.trial, [(j, o, p) for j, (o, p) in enumerate(trials)])
        )
        search.round += 1
        search.frames += sum(p[0].frames for o, p in trials)
        options = []
        for j, steps in enumerate(results):
            if not steps:
                continue
            after = steps[-1][-1]
            if after.health <= w.health or abs(after.z - w.z) > 48:
                continue
            cell = after.x // 60, after.y // 60, after.hero.anim // 12 if after.hero else 0
            visited[cell] = visited.get(cell, 0) + 1
            score = after.x + after.health * 35 - 50 * visited[cell]
            if after.finished:
                score += 100000
            options.append((score, j, cell))
        todo = []
        cells = set()
        for _, j, cell in sorted(options, reverse=True):
            if cell in cells:
                continue
            cells.add(cell)
            s = results[j][-1][-1]
            child = snapshot(search.games[j], s, extend(trials[j][0].history, results[j]))
            if s.finished or s.x >= w.x - 48 or (s.gauge and w.gauge):
                print("recovered", s.summary(), flush=True)
                return child
            todo.append(child)
            if len(todo) == 2:
                break
        print("retry step", i, [(s.world.x, s.world.y, s.world.health) for s in todo], flush=True)
        if not todo or max(c.world.x for c in todo) < high - 340:
            frontier = [prefix]
            high = prefix.world.x
            reset = 0
            continue
        frontier = todo
        if max(c.world.x for c in todo) > high + 16:
            high = max(c.world.x for c in todo)
            reset = 0
        else:
            reset += 1
        if reset > 7:
            if high > prefix.world.x + 620:
                return max(frontier, key=lambda c: c.world.health)
            break
    return None
