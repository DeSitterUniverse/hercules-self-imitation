"""Test interactions around actors that persist after damage stops."""

from .moves import DOWN, JUMP, LEFT, PUNCH, RIGHT, SWORD, TRIANGLE, UP, Move
from .recover import extend
from .search import snapshot


def actions(w):
    o = w.nearby
    if not o:
        return
    d = RIGHT if o.x > w.x else LEFT
    dx = abs(o.x - w.x)
    for delta in (44, 15, 0, 72, 100, -40, -68):
        distance = max(0, round((dx - delta) / 4))
        approach = (Move("move", d, distance),) if distance else ()
        wait = Move("move", 0, 182)
        for act in [
            Move("move", PUNCH, 56),
            Move("move", SWORD, 56),
            Move("charge", 0, 240),
            Move("move", UP, 68),
            Move("slam", 0, 56, 24),
            Move("move", d | PUNCH, 88),
            Move("move", d | JUMP, 80),
            Move("move", DOWN | PUNCH, 64),
            Move("move", TRIANGLE, 64),
            Move("move", 0, 104),
        ]:
            yield (*approach, act, wait)


def interact(search, node):
    start = node.world
    if start.nearby:
        settled = search.expand(node, [(Move("move", 0, 112),)], 0)
        if settled and (not settled.world.nearby or settled.world.finished):
            return settled
        if settled:
            node = settled
            start = node.world
    o = start.nearby
    if not o:
        return None
    todo = list(dict.fromkeys(actions(start)))
    n = len(search.games)
    print("follow-up", o.kind, len(todo), flush=True)
    for i in range(0, len(todo), n):
        if (search.folder / "stop").exists():
            break
        tests = todo[i : i + n]
        outcomes = list(search.pool.map(search.trial, [(j, node, p) for j, p in enumerate(tests)]))
        search.round += 1
        search.frames += sum(m.frames for p in tests for m in p)
        for j, steps in enumerate(outcomes):
            if not steps:
                continue
            w = steps[-1][-1]
            target = next(
                (obj for obj in w.targets + w.remote if (obj.addr, obj.kind) == (o.addr, o.kind)),
                None,
            )
            if (
                not target
                or any(
                    not any((a.addr, a.kind) == (o.addr, o.kind) for a in s.targets)
                    for _, _, s in steps
                )
                or w.finished
                or w.phase != start.phase
                or w.gauge
                or target.flag != o.flag
                or w.outcome != start.outcome
            ):
                print("response", tests[j], w.engine(), w.summary(), target, flush=True)
                branch = snapshot(search.games[j], w, extend(node.history, steps))
                if not w.finished and not w.gauge:
                    result = search.expand(branch, [(Move("move", 0, 420),)], 0)
                    if result and result.world.finished:
                        return result
                if not target or w.finished or w.gauge or w.phase != start.phase:
                    return branch
        print("tested", i + len(tests), flush=True)
    return None


def departure(search, node):
    """Test exits near the last change in the opponent bar, including paths behind us."""
    from .elevation import ancestor

    start = None
    for i in range(len(node.history) - 1, max(-1, len(node.history) - 60), -1):
        r = node.history[i]
        if node.world.frame - r["t"] > 2300:
            break
        if r.get("meters", [0, 1])[1] == 0:
            start = ancestor(search, node, i + 1)
            break
    if (
        not start
        or start.world.gauge
        or start.world.phase != node.world.phase
        or abs(start.world.x - node.world.x) > 950
        or start.world.level != node.world.level
    ):
        return None
    plans = []
    for lead in ((), (Move("jump", 0, 64),), (Move("move", 0, 100),)):
        for key in (UP, DOWN, RIGHT, LEFT):
            for stride in (Move("move", RIGHT, 194), Move("jump", RIGHT, 152)):
                plans.append((*lead, Move("move", key, 174), stride))
    n = len(search.games)
    choices = []
    for k in range(0, len(plans), n):
        batch = plans[k : k + n]
        data = list(search.pool.map(search.trial, [(j, start, p) for j, p in enumerate(batch)]))
        search.round += 1
        search.frames += sum(m.frames for p in batch for m in p)
        for j, steps in enumerate(data):
            if not steps:
                continue
            w = steps[-1][-1]
            if (
                w.finished
                or w.x > node.world.x + 60
                or (
                    w.x > node.world.x - 360
                    and abs(w.z - node.world.z) > 60
                    and w.z != start.world.z
                )
            ):
                reward = (w.x - node.world.x) + w.health * 18 + abs(w.z - node.world.z)
                if w.finished:
                    reward += 100000
                branch = snapshot(search.games[j], w, extend(start.history, steps))
                choices.append((reward, branch))
    if choices:
        child = max(choices, key=lambda v: v[0])[1]
        print("new exit", child.world.summary(), flush=True)
        return child
    return None
