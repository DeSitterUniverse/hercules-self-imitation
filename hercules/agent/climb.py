"""Search from both edges of a corridor for a sustainable change in altitude."""

from .moves import JUMP, LEFT, RIGHT, Move
from .recover import extend
from .search import snapshot
from .world import measure


def learned_ascent(history):
    """Use past gains from sustained jumps to rank that search on future walls."""
    recent = history[-450:]
    for prev, row in zip(recent, recent[1:], strict=False):
        m = Move(*row["move"])
        if (
            m.key == "move"
            and m.direction & JUMP
            and m.frames >= 100
            and row["z"] == prev["z"]
            and prev["y"] - row["y"] > 115
        ):
            return True
    return False


def flights(search, initial, direction, span=960):
    g = search.games[0]
    g.resume(initial.state)
    start = initial.world
    samples = []
    seen = set()
    stalled = 0
    for _ in range(135):
        m = Move("move", direction, 2)
        r, _ = g.step(m.inputs())
        s = measure(g)
        search.frames += m.frames
        if not s.hero or not r.health or s.lives < start.lives:
            break
        trace = extend(
            initial.history, [(start, Move("move", direction, s.frame - start.frame), s)]
        )
        key = s.x // 6, s.y // 30
        if key not in seen:
            samples.append(snapshot(g, s, trace))
            seen.add(key)
            stalled = 0
        else:
            stalled += 1
        if stalled >= 12 or abs(s.x - start.x) >= span:
            break
    return samples


def climb(search, node):
    settled = search.expand(node, [(Move("move", 0, 80),)], 0)
    if not settled:
        return None
    floor = settled.world.y
    n = len(search.games)
    origins = flights(search, settled, LEFT)
    if not origins:
        return None
    opposite = flights(search, origins[-1], RIGHT)
    saves = []
    for direction, samples in [(0, opposite), (0, origins), (RIGHT, opposite), (LEFT, origins)]:
        samples = sorted(samples, key=lambda o: -o.world.x)
        good = []
        for k in range(0, len(samples), n):
            if (search.folder / "stop").exists():
                return None
            batch = samples[k : k + n]
            m = Move("move", direction | JUMP, 130)
            plan = (Move("move", 0, 32), m) if direction == 0 else (m,)
            outcomes = list(
                search.pool.map(search.trial, [(j, o, plan) for j, o in enumerate(batch)])
            )
            search.round += 1
            search.frames += len(batch) * sum(m.frames for m in plan)
            for j, stages in enumerate(outcomes):
                if not stages:
                    continue
                s = stages[-1][-1]
                if s.finished:
                    return snapshot(search.games[j], s, extend(batch[j].history, stages))
                if s.y < floor - 59 or s.x > node.world.x + 45 or s.finished:
                    good.append(snapshot(search.games[j], s, extend(batch[j].history, stages)))
        print(
            "flight",
            direction,
            len(samples),
            [(v.world.x, v.world.y, v.world.hero.anim) for v in good[:7]],
            flush=True,
        )
        if good:
            saves.extend(good)
            for o in sorted(good, key=lambda a: a.world.y)[:3]:
                plans = [
                    (Move("move", mask, t),)
                    for t in (212, 126)
                    for mask in (RIGHT | JUMP, JUMP, LEFT | JUMP, RIGHT)
                ]
                for i in range(0, len(plans), n):
                    batch = plans[i : i + n]
                    outcomes = list(
                        search.pool.map(search.trial, [(j, o, p) for j, p in enumerate(batch)])
                    )
                    search.round += 1
                    search.frames += sum(p[0].frames for p in batch)
                    for j, steps in enumerate(outcomes):
                        if not steps:
                            continue
                        s = steps[-1][-1]
                        if s.finished or s.x > node.world.x + 52 and s.y < floor - 60:
                            return snapshot(search.games[j], s, extend(o.history, steps))
                        if s.y < o.world.y - 64:
                            saves.append(snapshot(search.games[j], s, extend(o.history, steps)))
    if saves:
        return max(saves, key=lambda a: a.world.x - 3 * a.world.y + 5 * a.world.health)
    return None
