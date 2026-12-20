"""A time-advancing beam for delayed rewards and continuously spawning actors."""

from collections import Counter

from .arena import Skills, battle_moves, opponent, situation
from .moves import DOWN, JUMP, LEFT, PUNCH, RIGHT, SWORD, UP, Move
from .recover import extend
from .search import changes, damage, snapshot


def propose(root, rng, k, skills, heading=0):
    w = root.world
    o = opponent(w)
    d = RIGHT if not o or o.x >= w.x else LEFT
    away = d ^ 3
    choices = [SWORD, SWORD | d, PUNCH | d, d, away, JUMP | away, JUMP | d, DOWN | SWORD, UP, PUNCH]
    plans = [(Move("move", key, rng.choice([36, 48, 66, 88])),) for key in choices]
    plans += battle_moves(root, rng)[:5]
    rng.shuffle(plans)
    if w.targets:
        plans.insert(
            0,
            (
                Move(
                    "move",
                    rng.choice([SWORD, SWORD | d, SWORD | away, PUNCH | d]),
                    rng.choice([42, 66, 88]),
                ),
            ),
        )
    skill = skills.proposal(w, rng)
    if skill and rng.random() < 0.44:
        plans.insert(0, skill)
    if w.remote and o:
        approach = rng.choice([34, 46, 56, 68])
        if abs(o.x - w.x) > 135:
            plans.insert(0, (Move("move", d, approach),))
            plans.insert(1, (Move("fly", d, 24, rng.choice([10, 20, 28])),))
        else:
            plans.insert(0, (Move("move", rng.choice([SWORD, PUNCH, d | SWORD]), approach),))
            plans.insert(1, (Move("fly", rng.choice([0, d]), 26, rng.choice([6, 12, 18])),))
    if heading:
        plans.insert(
            0,
            (
                Move(
                    "move", heading | rng.choice([SWORD, 0, JUMP, PUNCH]), rng.choice([44, 68, 88])
                ),
            ),
        )
    return plans[:k]


def utility(w):
    return w.health - 1.5 * w.gauge


def survival(search, root, limit=285):
    from .regularity import pattern, successful_regions

    n = len(search.games)
    rng = search.rng
    width = max(1, min(4, n // 3))
    visits = Counter()
    best = root
    frontier = [root]
    highest = root
    skills = Skills()
    skills.learn(root.history[-180:])
    age = 0
    regions = successful_regions(root.history)
    heading = rng.choice([LEFT, RIGHT])
    far = any(abs(o.z - root.world.z) > 280 for o in root.world.entities)
    model = pattern(root.history)
    retry = 0
    target = model.target(root.world.x, 0) if model else None
    for step in range(limit):
        if (search.folder / "stop").exists():
            break
        plans = []
        for i, node in enumerate(frontier):
            k = (n - i + len(frontier) - 1) // len(frontier)
            proposals = propose(node, rng, k, skills, heading if far else 0)
            if model and target is not None:
                proposals[0] = (model.propose(node.world.x, target, rng),)
                if (
                    len(proposals) > 1
                    and abs(model.difference(target, node.world.x)) > model.period * 0.2
                ):
                    proposals[1] = (model.propose(node.world.x, target, rng),)
            plans += [(node, p) for p in proposals]
        outcomes = list(
            search.pool.map(search.trial, [(j, node, p) for j, (node, p) in enumerate(plans)])
        )
        search.round += 1
        search.frames += sum(m.frames for _, p in plans for m in p)
        results = []
        for j, steps in enumerate(outcomes):
            if not steps:
                continue
            parent = plans[j][0]
            w = steps[-1][-1]
            if w.finished or not w.gauge:
                return snapshot(search.games[j], w, extend(parent.history, steps))
            key = situation(w)
            visits[key] += 1
            hit, changed = changes(parent.world, w)
            removed = max(0, len(parent.world.targets) - len(w.targets))
            novelty = 7 / visits[key] ** 0.5
            bonus = (
                min(12, 2 * damage(parent.world, w)) + 7 * min(2, hit + removed) + min(4, changed)
            )
            coverage = 0
            if parent.world.remote or w.remote:
                o = opponent(w)
                if o:
                    coverage -= min(36, 0.065 * abs(abs(o.x - w.x) - 54))
                    coverage -= min(6, 0.04 * abs(o.y - w.y))
                else:
                    coverage -= 5
            elif model and target is not None:
                dist = abs(model.difference(target, w.x))
                coverage = -0.14 * min(2000, dist)
                if dist < 0.22 * model.period and w.hero.anim // 8 in model.poses:
                    coverage += 6
            elif far:
                dx = (w.x - parent.world.x) * (1 if heading == RIGHT else -1)
                if abs(dx) < 640:
                    coverage += 0.03 * dx
                if regions:
                    proximity = min(abs(w.x - x) for x in regions)
                    coverage -= max(0, 280 - proximity) * 0.06
            results.append((utility(w) + bonus + novelty + coverage + rng.random() * 5, j, key))
        nxt = []
        seen = set()
        for _, j, key in sorted(results, reverse=True):
            if key in seen:
                continue
            seen.add(key)
            parent = plans[j][0]
            w = outcomes[j][-1][-1]
            child = snapshot(search.games[j], w, extend(parent.history, outcomes[j]))
            if w.gauge < parent.world.gauge:
                skills.learn(child.history[-7:])
            if utility(w) > utility(highest.world):
                highest = child
                regions = successful_regions(child.history)
                age = 0
            if (w.gauge, -w.health) < (best.world.gauge, -best.world.health):
                if w.gauge < best.world.gauge:
                    model = pattern(child.history)
                    target = model.target(w.x, 0) if model else None
                    retry = 0
                best = child
                print("beam improved", step, w.gauge, w.health, w.frame, flush=True)
                search.checkpoint(best)
            nxt.append(child)
            if len(nxt) == width:
                break
        age += 1
        if not nxt or age > 70 or max(utility(v.world) for v in nxt) < utility(highest.world) - 60:
            print("beam revisit", step, highest.world.gauge, highest.world.health, flush=True)
            heading ^= 3
            nxt = [rng.choice([best, highest])]
            model = pattern(nxt[0].history)
            retry += 1
            target = model.target(nxt[0].world.x, retry // 3) if model else None
            age = 0
        frontier = nxt
        if step % 12 == 0:
            print(
                "beam",
                step,
                round(target) if target else None,
                [
                    (s.world.gauge, s.world.health, len(s.world.targets), s.world.x)
                    for s in frontier
                ],
                flush=True,
            )
    return best if best.world.gauge < root.world.gauge else None
