"""Keep multiple time-aligned approaches to hazards in a scrolling scene."""

from .endurance import rollout
from .moves import JUMP, LEFT, RIGHT, UP, Move
from .recover import extend
from .search import snapshot


def stream(search, root, limit=550):
    n = len(search.games)
    rng = search.rng
    frontier = [root]
    archive = []
    furthest = root
    failed = 0
    width = max(1, min(3, n // 2))
    for step in range(limit):
        if (search.folder / "stop").exists():
            break
        span = rng.choice([22, 26, 32, 40]) if failed else rng.choice([36, 44, 48, 54])
        plans = []
        for i, node in enumerate(frontier):
            k = (n - i + len(frontier) - 1) // len(frontier)
            directions = [LEFT, RIGHT, 0, UP | RIGHT, UP | LEFT]
            rng.shuffle(directions)
            moves = [
                Move("move", mask, span)
                for mask in (JUMP, LEFT, RIGHT, JUMP | LEFT, JUMP | RIGHT, 0, UP)
            ]
            rng.shuffle(moves)
            moves = [
                Move("move", directions[0], span),
                Move("move", directions[1] | JUMP, span),
            ] + moves
            if rng.random() < 0.4:
                moves[1] = Move("jump", directions[1], span - 12)
            plans.extend((node, m) for m in moves[:k])

        def test(j, plans=plans):
            node, m = plans[j]
            return rollout(search.games[j], node, m)

        results = list(search.pool.map(test, range(len(plans))))
        search.round += 1
        search.frames += sum(search.games[j].frame - p[0].world.frame for j, p in enumerate(plans))
        scores = []
        for j, stages in enumerate(results):
            if not stages:
                continue
            w = stages[-1][-1]
            if w.finished or w.mode != root.world.mode:
                return snapshot(search.games[j], w, extend(plans[j][0].history, stages))
            scores.append((w.health * 10 + w.inventory[4] * 0.8 + rng.random() * 3, j))
        nxt = []
        seen = set()
        for _, j in sorted(scores, reverse=True):
            g = search.games[j]
            key = g.last_image[::6, ::6, 0].tobytes()
            if key in seen:
                continue
            seen.add(key)
            nxt.append(snapshot(g, results[j][-1][-1], extend(plans[j][0].history, results[j])))
            if len(nxt) >= width:
                break
        if not nxt:
            if len(archive) < 2:
                break
            failed += 1
            jump = min(len(archive) - 1, rng.randint(3, min(20, 6 + failed)))
            archive = archive[:-jump]
            frontier = archive[-1]
            print(
                "stream retry",
                failed,
                frontier[0].world.frame,
                frontier[0].world.health,
                flush=True,
            )
            continue
        frontier = nxt
        archive = (archive + [nxt])[-25:]
        if nxt[0].world.frame > furthest.world.frame:
            if nxt[0].world.frame - furthest.world.frame >= 16:
                failed = max(0, failed - 1)
            furthest = nxt[0]
            if step % 12 == 0:
                search.checkpoint(furthest)
        if step % 12 == 0:
            print(
                "stream",
                step,
                furthest.world.frame,
                [(v.world.health, v.world.inventory[4]) for v in nxt],
                flush=True,
            )
    return furthest if furthest is not root else None
