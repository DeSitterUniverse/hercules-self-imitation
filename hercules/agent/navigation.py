"""Learn a local map by sampling reachable lanes on demand."""

from .moves import DOWN, LEFT, RIGHT, UP, Move
from .recover import extend
from .search import snapshot


def explore(search, node, limit=50):
    """Search for an exit in an unseen layout, pruning dominated revisits."""
    envelope = node.world.x
    queue = [node]
    seen = {}
    n = len(search.games)
    best = node
    for tick in range(limit):
        tasks = []
        while queue and len(tasks) + 4 <= max(n, 4):
            # Prefer forward exploration but leave all the junctions on the queue.
            base = max(queue, key=lambda o: o.world.x - 0.3 * (o.world.frame - node.world.frame))
            queue.remove(base)
            for mask, duration in [(UP, 96), (DOWN, 96), (LEFT, 36), (RIGHT, 54)]:
                tasks.append((base, (Move("move", mask, duration),)))
            if base.world.x > envelope + 600:
                return base
        if not tasks:
            break
        for i in range(0, len(tasks), n):
            batch = tasks[i : i + n]
            outcomes = list(
                search.pool.map(search.trial, [(j, o, p) for j, (o, p) in enumerate(batch)])
            )
            search.round += 1
            search.frames += sum(m.frames for o, p in batch for m in p)
            for j, stages in enumerate(outcomes):
                if not stages:
                    continue
                w, m, s = stages[-1]
                if s.scene != w.scene:
                    return snapshot(search.games[j], s, extend(batch[j][0].history, stages))
                if s.x < envelope - 1750 or (abs(s.x - w.x) + abs(s.z - w.z) < 25):
                    continue
                # Once the depth changed, charge for revisiting the same corridor.
                key = (s.x // 85, s.z // 60, s.y // 95)
                cost = s.frame - node.world.frame + 10 * (node.world.health - s.health)
                if key in seen and seen[key] <= cost + 60:
                    continue
                seen[key] = cost
                child = snapshot(search.games[j], s, extend(batch[j][0].history, stages))
                queue.append(child)
                if s.x > best.world.x:
                    best = child
        if tick % 8 == 0:
            print("map", tick, len(queue), len(seen), best.world.x, best.world.z, flush=True)
        if tick >= 5 and len({k[1] for k in seen}) <= 1:
            break
    if best.world.x > envelope + 60:
        return best
    return None


def collision(search, node):
    """Find controls that restore travel after settling at a blocked edge."""
    from .moves import JUMP, PUNCH, SWORD

    forward = Move("move", RIGHT, 96)
    actions = [
        Move("charge", 0, 208),
        Move("move", UP, 108),
        Move("move", DOWN, 108),
        Move("move", JUMP | RIGHT, 98),
        Move("move", PUNCH, 80),
        Move("move", SWORD, 88),
        Move("slam", 0, 70, 26),
        Move("jump", RIGHT, 40),
    ]
    prefix = Move("move", RIGHT, 78)
    plans = [(prefix, m, forward) for m in actions]
    n = len(search.games)
    best = None
    for i in range(0, len(plans), n):
        batch = plans[i : i + n]
        outcomes = list(search.pool.map(search.trial, [(j, node, p) for j, p in enumerate(batch)]))
        search.round += 1
        search.frames += sum(m.frames for p in batch for m in p)
        for j, stages in enumerate(outcomes):
            if not stages:
                continue
            end = stages[-1][-1]
            if end.x < node.world.x + 42 and not end.finished:
                continue
            score = (end.finished, end.x + 7 * end.health)
            if best is None or score > best[0]:
                best = score, snapshot(search.games[j], end, extend(node.history, stages))
    if best:
        print("cleared collision", best[1].world.summary(), flush=True)
        return best[1]
    return None
