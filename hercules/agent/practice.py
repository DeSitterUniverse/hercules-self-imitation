"""Learn short repeatable motor skills from delayed positive rewards."""

import json
from dataclasses import dataclass

from .moves import LEFT, RIGHT, Move
from .recover import extend
from .search import snapshot


@dataclass(frozen=True)
class Skill:
    x: int
    z: int
    moves: tuple[Move, ...]


def successes(history):
    """Mine sub-trajectories leading into new damage, ignoring bar animation."""
    hits = []
    for j in range(len(history) - 1, max(0, len(history) - 120), -1):
        current = history[j]
        a, b = current.get("meters", (0, 0))
        if not a:
            break
        if a <= b or history[j - 1].get("meters", (0, a))[0] > a:
            continue
        for span in [3, 2, 4, 1, 5]:
            if j < span:
                continue
            start = history[j - span]
            rows = history[j - span + 1 : j + 1]
            if not all(r.get("meters") for r in rows):
                continue
            moves = tuple(Move(*r["move"]) for r in rows)
            if sum(m.frames for m in moves) > 250:
                continue
            skill = Skill(start["x"], start["z"], moves)
            if skill not in hits:
                hits.append(skill)
        if hits:
            break
    return hits


def recall(search, root):
    """Retain experience from previously abandoned approaches too."""
    w = root.world
    for file in reversed(sorted(search.folder.glob("save-*.json"))[-14:]):
        data = json.loads(file.read_text())
        prior = data.get("engine", {})
        if prior.get("level") != w.level or prior.get("phase") != w.phase:
            continue
        options = successes(data["path"])
        if options and abs(options[0].x - w.x) < 600:
            return options
    return []


def repeat(search, root, rounds=9):
    """Vary spacing and timing of a learned interaction on the current terrain."""
    skills = successes(root.history) or recall(search, root)
    w = root.world
    if not skills or not w.gauge:
        return None
    plans = []
    for offset in (0, 5, -5, 11, -11, 23):
        for skill in skills:
            if abs(skill.x - w.x) > 600 or abs(skill.z - w.z) > 64:
                continue
            # Include time for the previous action to end and the actor to recover.
            rest = search.rng.choice([24, 64, 96, 136, 168, 210, 264])
            d = RIGHT if skill.x > w.x else LEFT
            approach = round(abs(skill.x - w.x) / 4) + 9 + offset
            travel = (Move("move", d, approach),) if approach > 0 else ()
            for wait in (rest, search.rng.choice([0, 40, 120, 180])):
                before = (Move("move", 0, wait),) if wait else ()
                settle = (Move("move", 0, search.rng.choice([12, 30, 60])),)
                plans.append(before + travel + settle + skill.moves)
    n = len(search.games)
    print("practice", len(skills), len(plans), flush=True)
    for k in range(0, min(len(plans), n * rounds), n):
        if (search.folder / "stop").exists():
            break
        batch = plans[k : k + n]
        trials = list(search.pool.map(search.trial, [(j, root, p) for j, p in enumerate(batch)]))
        search.round += 1
        search.frames += sum(m.frames for p in batch for m in p)
        outcomes = []
        for j, steps in enumerate(trials):
            if not steps:
                continue
            s = steps[-1][-1]
            if s.gauge < w.gauge or s.finished:
                outcomes.append(((w.gauge - s.gauge) * 10 + s.health - 0.001 * s.frame, j))
        if outcomes:
            _, j = max(outcomes)
            stages = trials[j]
            after = stages[-1][-1]
            print("skill reused", w.gauge, after.gauge, after.health, flush=True)
            return snapshot(search.games[j], after, extend(root.history, stages))
    return None


def align(search, root, skill):
    """Fit the approach distance to current acceleration and animation delay."""
    g = search.games[0]
    g.resume(root.state)
    wait = Move("move", 0, 72)
    s, _ = g.step(wait.inputs())
    from .world import measure

    w = measure(g)
    if not s.health or not w.hero or w.lives < root.world.lives:
        return None
    start = snapshot(g, w, extend(root.history, [(root.world, wait, w)]))
    if abs(skill.x - w.x) < 9:
        return start
    d = RIGHT if skill.x > w.x else LEFT
    expected = round(abs(skill.x - w.x) / 4) + 10
    best = None
    n = len(search.games)
    for _ in range(2):
        tests = [
            (Move("move", d, max(1, expected + delta)), Move("move", 0, 22))
            for delta in [0, 3, -3, 6, -6, 10, -10, 15][:n]
        ]
        data = list(search.pool.map(search.trial, [(j, start, p) for j, p in enumerate(tests)]))
        search.round += 1
        search.frames += sum(m.frames for p in tests for m in p)
        for j, result in enumerate(data):
            if not result:
                continue
            r = result[-1][-1]
            dx = skill.x - r.x
            if best is None or abs(dx) < best[0]:
                expected = tests[j][0].hold + round(dx / 4) * (1 if d == RIGHT else -1)
                best = (abs(dx), snapshot(search.games[j], r, extend(start.history, result)))
        if not best or best[0] <= 5:
            break
    return best[1] if best and best[0] < 26 else None


def combinations(history):
    """Repeat short subsequences, removing horizontal drift and trailing actions."""
    from dataclasses import replace

    found = successes(history)
    if not found:
        return []
    plans = []
    for skill in found:
        for length in (2, 1, 3, 4):
            if length > len(skill.moves):
                continue
            moves = tuple(
                replace(m, direction=m.direction & ~(LEFT | RIGHT)) for m in skill.moves[:length]
            )
            if not any(m.direction or m.key != "move" for m in moves):
                continue
            if moves not in plans:
                plans.append(moves)
    return plans


def persist(search, root, rounds=10):
    """Bounded repetitions with fresh game feedback after every attempt."""
    plans = combinations(root.history)
    if not plans:
        return None
    skill = successes(root.history)[0]
    from .arena import opponent

    o = opponent(root.world)
    if not o:
        return None

    x, z = o.x, root.world.z
    start = root if abs(root.world.x - x) < 12 else align(search, root, Skill(x, z, skill.moves))
    if not start:
        return None
    w = root.world
    print("repetitions", start.world.x, w.gauge, len(plans), flush=True)
    n = len(search.games)
    plans.sort(key=lambda p: -len({m.direction for m in p if m.direction}))
    variants = [p + (Move("move", 0, pause),) for pause in (40, 12, 68, 24, 86) for p in plans[:3]]
    for i in range(0, len(variants), n):
        if (search.folder / "stop").exists():
            return None
        group = variants[i : i + n]

        lengths = [0] * len(group)

        def run(j, group=group, lengths=lengths):
            g = search.games[j]
            g.resume(start.state)
            previous = start.world
            steps = []
            for _ in range(rounds):
                for m in group[j]:
                    read, _ = g.step(m.inputs())
                    lengths[j] += m.frames
                    s = measure(g)
                    if not read.health or not s.health or s.lives < w.lives:
                        return None
                    steps.append((previous, m, s))
                    previous = s
                    if s.gauge < w.gauge or s.finished:
                        return steps
                    if not s.hero:
                        return None
            return None

        from .world import measure

        outcomes = list(search.pool.map(run, range(len(group))))
        search.round += 1
        search.frames += sum(lengths)
        viable = [
            (steps[-1][-1].gauge, -steps[-1][-1].health, len(steps), j)
            for j, steps in enumerate(outcomes)
            if steps
        ]
        if viable:
            meter, hp, number, j = min(viable)
            print("repeat hit", meter, -hp, number, group[j], flush=True)
            return snapshot(
                search.games[j], outcomes[j][-1][-1], extend(start.history, outcomes[j])
            )
    return None
