"""Detect delayed action effects by running simple control patterns over longer horizons."""

from .moves import DOWN, JUMP, LEFT, PUNCH, RIGHT, SWORD, TRIANGLE, UP, Move
from .recover import extend
from .search import snapshot
from .world import measure


def pulse_search(search, root, *, horizon=920, batches=5):
    """Use repeated actions to test for long-latency effects, retaining effective rhythms."""
    n = len(search.games)
    w = root.world
    rng = search.rng
    masks = [SWORD, PUNCH, JUMP, UP, DOWN, TRIANGLE, LEFT, RIGHT]
    masks += [a | b for a in (UP, DOWN, JUMP, LEFT, RIGHT) for b in (SWORD, PUNCH)]
    rng.shuffle(masks)
    learned = []
    rows = root.history[-100:]
    for i in reversed(range(len(rows))):
        a, b = rows[i].get("meters", (0, 0))
        if not a:
            break
        if a <= b:
            continue
        # A hit may happen long after the causal input was released.
        for row in rows[max(0, i - 5) : i + 1]:
            move = Move(*row["move"])
            if move.key in ("move", "button") and move.direction:
                learned.append(move.direction)
    masks = list(dict.fromkeys(learned + masks))
    waves = [(k, 14, 24) for k in masks]
    waves += [(k, 64, 16) for k in masks] + [(k, 6, 6) for k in masks]
    best = None
    for start in range(0, min(n * batches, len(waves)), n):
        if (search.folder / "stop").exists():
            break
        options = waves[start : start + n]
        spent = [0] * len(options)

        def run(j, options=options, spent=spent):
            key, hold, wait = options[j]
            cycle = (Move("move", key, hold), Move("move", 0, wait))
            g = search.games[j]
            g.resume(root.state)
            stages = []
            state = w
            while spent[j] < horizon:
                for action in cycle:
                    read, _ = g.step(action.inputs())
                    spent[j] += action.frames
                    s = measure(g)
                    if (
                        not read.health
                        or not s.health
                        or s.lives < w.lives
                        or (not s.hero and not s.finished)
                    ):
                        return None
                    stages.append((state, action, s))
                    state = s
                    if s.gauge < w.gauge or s.finished:
                        return stages
            return None

        results = list(search.pool.map(run, range(len(options))))
        search.round += 1
        search.frames += sum(spent)
        print(
            "pulse trials",
            [
                (options[i][0], t, r[-1][-1].health if r else None)
                for i, (t, r) in enumerate(zip(spent, results, strict=True))
            ],
            flush=True,
        )
        for i, r in enumerate(results):
            if not r:
                continue
            world = r[-1][-1]
            score = (int(world.finished), -world.gauge, world.health - spent[i] / 90)
            if not best or score > best[0]:
                best = score, snapshot(search.games[i], world, extend(root.history, r))
        if best and best[1].world.health >= w.health - 14:
            break
    return best[1] if best else None
