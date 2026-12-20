"""Search attack timing from predicted contact and measured opponent health."""

from .moves import DOWN, LEFT, PUNCH, RIGHT, SWORD, Move
from .recover import extend
from .search import snapshot


def resolve(search, root, limit=6):
    w = root.world
    target = w.nearby
    if not target or abs(target.x - w.x) > 330:
        return root
    n = len(search.games)
    best = root
    for _ in range(limit):
        w = best.world
        o = next((a for a in w.targets if (a.addr, a.kind) == (target.addr, target.kind)), None)
        if not o:
            break
        dx = o.x - w.x
        d = RIGHT if dx > 0 else LEFT
        approach = max(4, round((abs(dx) - 40) / 4))
        plans = [(Move("move", key, 50),) for key in [SWORD, PUNCH, d | SWORD, d | PUNCH]]
        for delay in [approach, max(5, approach // 2), approach + 12, 6]:
            for key in [SWORD, PUNCH]:
                plans.append((Move("move", d, delay), Move("move", key, 60)))
        plans.extend([(Move("fly", d, 36, lead),) for lead in (8, 18)])
        plans.extend(
            [(Move("move", DOWN, 14), Move("move", DOWN | PUNCH, 36)), (Move("charge", 0, 172),)]
        )
        winner = None
        for k in range(0, len(plans), n):
            batch = plans[k : k + n]
            results = list(
                search.pool.map(search.trial, [(j, best, p) for j, p in enumerate(batch)])
            )
            search.round += 1
            search.frames += sum(m.frames for p in batch for m in p)
            for j, stages in enumerate(results):
                if not stages:
                    continue
                end = stages[-1][-1]
                enemy = next(
                    (a for a in end.targets + end.remote if (a.addr, a.kind) == (o.addr, o.kind)),
                    None,
                )
                gone = not enemy and abs(end.x - o.x) < 310
                loss = max(0, o.durability - max(0, enemy.durability)) if enemy else 0
                if not loss and not gone:
                    continue
                merit = 1000 * gone + 10 * loss + 2 * end.health - 0.05 * (end.frame - w.frame)
                if not winner or merit > winner[0]:
                    winner = merit, snapshot(search.games[j], end, extend(best.history, stages))
            if winner and winner[0] >= 1000 + w.health * 2 - 8:
                break
        if not winner:
            break
        best = winner[1]
        print(
            "combat",
            o.kind,
            o.durability,
            "hp",
            best.world.health,
            "remaining",
            len(best.world.targets),
            flush=True,
        )
    return best
