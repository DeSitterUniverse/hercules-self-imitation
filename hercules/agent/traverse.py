"""Explore long holds and track the altitude envelope of a traverse."""

from .moves import DOWN, JUMP, L1, LEFT, PUNCH, R1, RIGHT, SWORD, UP, Move
from .recover import extend
from .search import snapshot
from .world import measure


def running_starts(search, node, span=3800, step=16):
    g = search.games[0]
    source = node
    w = node.world
    g.resume(node.state)
    samples = []
    fails = 0
    for _ in range(100):
        m = Move("move", LEFT, step) if not fails else Move("jump", LEFT, 60)
        g.step(m.inputs())
        search.frames += m.frames
        s = measure(g)
        if not s.hero or not s.health or s.lives < w.lives or s.scene != w.scene:
            break
        if s.x >= source.world.x - 8:
            fails += 1
        else:
            fails = 0
        if fails > 1:
            break
        source = snapshot(g, s, extend(source.history, [(source.world, m, s)]))
        samples.append(source)
        if s.x < w.x - span:
            break
    if not samples:
        return []
    g.resume(source.state)
    starts = [source]
    for _ in range(110):
        m = Move("move", RIGHT, step)
        g.step(m.inputs())
        search.frames += m.frames
        s = measure(g)
        if not s.hero or not s.health or s.lives < w.lives or s.scene != w.scene:
            break
        source = snapshot(g, s, extend(source.history, [(source.world, m, s)]))
        if s.x >= starts[-1].world.x + 12:
            starts.append(source)
        elif len(starts) > 2:
            break
        if s.x >= w.x - 6:
            break
    print("takeoffs", len(starts), starts[0].world.x, starts[-1].world.x, flush=True)
    return starts


def sustain(search, node):
    starts = running_starts(search, node)
    n = len(search.games)
    if not starts:
        return None
    for mask in (RIGHT | JUMP, LEFT | JUMP):
        candidates = starts if mask == RIGHT | JUMP else starts[::-1]
        alive = []
        bottom = max(o.world.y for o in candidates)
        for k in range(0, len(candidates), n):
            batch = candidates[k : k + n]
            m = Move("move", mask, 152)
            outcomes = list(
                search.pool.map(search.trial, [(j, o, (m,)) for j, o in enumerate(batch)])
            )
            search.frames += len(batch) * m.frames
            search.round += 1
            for j, stages in enumerate(outcomes):
                if not stages:
                    continue
                end = stages[-1][-1]
                root = batch[j]
                if (
                    end.y < root.world.y - 95
                    and (end.x < node.world.x - 32 or end.y < node.world.y - 38)
                ) or end.x > node.world.x + 60:
                    alive.append(snapshot(search.games[j], end, extend(root.history, stages)))
        print(
            "sustained",
            mask,
            "probes",
            [(o.world.x, o.world.y, o.world.hero.anim) for o in alive],
            flush=True,
        )
        if not alive:
            continue
        floor = bottom - 72
        track = []
        for _ in range(20):
            choices = sorted(
                alive, key=lambda o: o.world.x + 5 * o.world.health - o.world.y, reverse=True
            )[:n]
            options = []
            for j in range(n):
                o = choices[j % len(choices)]
                if j < max(len(choices), n // 2):
                    plan = (Move("move", mask, 124),)
                else:
                    key = search.rng.choice([SWORD, PUNCH, L1, R1, UP, DOWN])
                    plan = (Move("move", mask | key, 12), Move("move", mask, 112))
                options.append((j, o, plan))
            outcomes = list(search.pool.map(search.trial, options))
            search.round += 1
            search.frames += sum(m.frames for j, o, p in options for m in p)
            alive = []
            for j, stages in enumerate(outcomes):
                if not stages:
                    continue
                end = stages[-1][-1]
                root = options[j][1]
                if (
                    end.y < floor
                    and end.x >= root.world.x - 55
                    and (end.x < node.world.x - 32 or end.y < node.world.y - 38)
                ) or end.x > node.world.x + 20:
                    alive.append(snapshot(search.games[j], end, extend(root.history, stages)))
            if not alive:
                break
            best = max(alive, key=lambda o: o.world.x + 4 * o.world.health - o.world.y)
            print("traverse", best.world.summary(), flush=True)
            track.append(best)
            if best.world.x > node.world.x + 20:
                return best
        if track and max(o.world.x for o in track) > node.world.x - 800:
            result = disengage(search, track, node)
            if result:
                return result
    return None


def disengage(search, track, node):
    """Perturb release timing at the end of long holds."""
    n = len(search.games)
    pool = []
    for o in track[-3:]:
        if o.world.y < node.world.y - 120:
            pool.append(o)
    if not pool:
        return None
    target = node.world.x
    import cv2

    for i, p in enumerate(pool):
        cv2.imwrite(str(search.folder / f"peak{i}.png"), p.image[:, :, ::-1])
    all_nodes = pool.copy()
    for gen in range(10):
        candidates = []
        for o in pool:
            plans = [
                (Move("move", mask, 48),) for mask in [RIGHT | JUMP, RIGHT, JUMP, RIGHT | SWORD]
            ]
            for k in (10, 24, 36):
                plans.extend(
                    [
                        (Move("move", RIGHT, k), Move("move", RIGHT | JUMP, 48 - k)),
                        (Move("move", RIGHT | JUMP, k), Move("move", RIGHT, 48 - k)),
                    ]
                )
            candidates.extend((o, p) for p in plans)
        next_set = {}
        for k in range(0, len(candidates), n):
            batch = candidates[k : k + n]
            outcomes = list(
                search.pool.map(search.trial, [(j, o, p) for j, (o, p) in enumerate(batch)])
            )
            search.round += 1
            search.frames += len(batch) * 48
            for j, stages in enumerate(outcomes):
                if not stages:
                    continue
                s = stages[-1][-1]
                if s.y >= node.world.y - 64 and s.x <= target + 15:
                    continue
                cell = (s.x // 32, s.y // 24, s.hero.anim // 16)
                merit = s.x - 1.3 * s.y + 3 * s.health
                if cell in next_set and next_set[cell][0] >= merit:
                    continue
                candidate = snapshot(search.games[j], s, extend(batch[j][0].history, stages))
                next_set[cell] = (merit, candidate)
        pool = [o for _, o in sorted(next_set.values(), key=lambda t: -t[0])[:6]]
        print("release", gen, [(s.world.x, s.world.y, s.world.hero.anim) for s in pool], flush=True)
        if not pool:
            break
        cv2.imwrite(str(search.folder / f"branch{gen}.png"), pool[0].image[:, :, ::-1])
        if pool[0].world.x > target + 50:
            return pool[0]
        all_nodes.extend(pool)
    best = max(all_nodes, key=lambda o: o.world.x - 1.5 * o.world.y)
    if best.world.x > target - 50 and best.world.y < node.world.y - 100:
        return best
    return None
