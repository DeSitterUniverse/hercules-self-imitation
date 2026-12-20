"""Refine the start time and direction of an action before a recurring failure."""

from .moves import LEFT, RIGHT, UP, Move
from .recover import extend
from .search import snapshot
from .world import measure


def sweep(search, nodes, deadline, rounds=10):
    start = min(nodes, key=lambda v: abs(v.world.frame - (deadline - 105)))
    span = deadline - start.world.frame
    if span < 24 or span > 280 or start.world.hero:
        return None
    n = len(search.games)
    rng = search.rng
    # Vary the input edge at sub-decision resolution. A repeated hold can
    # fail to start a new action if the previous hold never ended.
    plans = []
    for shift in (0, -15, 15, -32, 32, -48, 48, -70, 70):
        for d in (0, RIGHT, LEFT, UP):
            for lead in (0, d, rng.choice([0, LEFT, RIGHT])):
                delay = max(1, span - 25 + shift + rng.randint(-3, 3))
                plan = (Move("move", lead, delay), Move("jump", d, span + 95 - delay))
                if plan not in plans:
                    plans.append(plan)
    for k in range(0, min(rounds * n, len(plans)), n):
        if (search.folder / "stop").exists():
            return None
        group = plans[k : k + n]

        def run(j, group=group):
            g = search.games[j]
            g.resume(start.state)
            state = start.world
            stages = []
            for m in group[j]:
                st, _ = g.step(m.inputs())
                end = measure(g)
                if (
                    not st.health
                    or not end.health
                    or end.lives < state.lives
                    or (end.outcome and not end.finished)
                ):
                    return None
                stages.append((state, m, end))
                state = end
                if state.finished:
                    break
            return stages

        outcomes = list(search.pool.map(run, range(len(group))))
        search.frames += sum(m.frames for p in group for m in p)
        search.round += 1
        options = [(v[-1][-1].health, j) for j, v in enumerate(outcomes) if v]
        if options:
            _, j = max(options)
            steps = outcomes[j]
            result = snapshot(search.games[j], steps[-1][-1], extend(start.history, steps))
            print("timing recovery", span, group[j], result.world.summary(), flush=True)
            return result
    return None
