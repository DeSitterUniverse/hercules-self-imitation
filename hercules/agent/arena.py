"""Novelty search for encounters with their own health bar."""

import json
import zlib
from collections import Counter
from dataclasses import replace

from .moves import DOWN, JUMP, L1, LEFT, PUNCH, R1, RIGHT, SWORD, UP, Move
from .recover import extend
from .search import snapshot
from .world import measure


class Skills:
    """Assign credit to short approaches preceding the first frame of a hit."""

    def __init__(self):
        self.examples = []

    def learn(self, rows):
        for j, row in enumerate(rows):
            before, after = row.get("meters", (0, 0))
            if not before or before <= after:
                continue
            if j and rows[j - 1].get("meters", (0, 0))[0] > before:
                continue
            for i in range(max(j - 3, 0), j + 1):
                context = tuple(rows[i]["context"])
                moves = tuple(Move(*r["move"]) for r in rows[i : j + 1])
                if context[0] and sum(m.frames for m in moves) <= 210:
                    self.examples.append((context, moves))

    def proposal(self, w, rng):
        o = opponent(w)
        if not o:
            return None
        similar = []
        for (kind, x, y, z), seq in self.examples:
            if kind != o.kind:
                continue
            dx = (o.x - w.x) / 40
            delta = (
                abs(abs(x + 0.5) - abs(dx))
                + abs(y + 0.5 - (o.y - w.y) / 40)
                + abs(z - (o.z - w.z) / 48)
            )
            if delta <= 2.5:
                if dx * (x + 0.5) < 0:
                    seq = tuple(
                        replace(m, direction=m.direction ^ 3) if m.direction & 3 in (1, 2) else m
                        for m in seq
                    )
                similar.append((seq, (1 + delta) ** -3))
        if similar:
            return rng.choices([s for s, _ in similar], [v for _, v in similar])[0]


def experience(search, node):
    """Recover training feedback even from earlier checkpoints without bar telemetry."""
    learned = Skills()
    learned.learn(node.history[-200:])
    if learned.examples or node.world.gauge >= 255:
        return learned
    g = search.games[0]
    for file in reversed(sorted(search.folder.glob("save-*.json"))):
        earlier = json.loads(file.read_text())
        length = len(earlier["path"])
        if len(node.history) - length > 180:
            break
        if length >= len(node.history) or earlier["path"] != node.history[:length]:
            continue
        g.resume(zlib.decompress(file.with_suffix(".z").read_bytes()))
        w = measure(g)
        if w.gauge and w.gauge < 255:
            continue
        batch = []
        for row in node.history[length:]:
            g.step(Move(*row["move"]).inputs())
            r = measure(g)
            if any(row[k] != v for k, v in r.summary().items()):
                raise RuntimeError("Inconsistent training prefix")
            batch.append(dict(**row, meters=[w.gauge, r.gauge]) if "meters" not in row else row)
            w = r
        learned.learn(batch)
        break
    return learned


def opponent(w):
    # Airborne actors can temporarily leave the target list. A crowd of
    # non-interactive bystanders may still be present in the sprite list.
    active = w.targets or w.remote or tuple(o for o in w.entities if 1 < o.durability <= 4096)
    return min(
        active or w.entities,
        key=lambda o: abs(o.x - w.x) + 2 * abs(o.z - w.z) + abs(o.y - w.y),
        default=None,
    )


def situation(w):
    o = opponent(w)
    return (
        o.kind if o else 0,
        (o.x - w.x) // 44 if o else 0,
        (o.y - w.y) // 48 if o else 0,
        w.hero.anim // 16 if w.hero else 0,
        o.anim // 8 if o else 0,
        w.x // 112,
    )


def battle_moves(root, rng):
    w = root.world
    o = opponent(w)
    d = RIGHT if not o or o.x >= w.x else LEFT
    back = LEFT if d == RIGHT else RIGHT
    near = abs(w.x - o.x) if o else 0
    t = rng.choice([32, 44, 56, 74, 88])

    def move(m):
        return (m,)

    plans = [
        move(Move("move", key, t))
        for key in [
            d,
            back,
            d | JUMP,
            JUMP,
            back | JUMP,
            SWORD,
            PUNCH,
            d | SWORD,
            d | PUNCH,
            UP,
            DOWN,
            0,
        ]
    ]
    for key in [SWORD, PUNCH, DOWN, JUMP | PUNCH, JUMP | SWORD]:
        lead = rng.choice([12, 18, 24, 32, 42, 54])
        plans.append((Move("move", JUMP | d, lead), Move("move", key, rng.choice([18, 36, 64]))))
    for key in [SWORD, PUNCH]:
        delay = max(8, min(66, round((near - 40) / 4) + rng.randint(-8, 8)))
        plans.append((Move("move", d, delay), Move("move", key, t)))
        plans.append((Move("move", DOWN, 12), Move("move", DOWN | key, t)))
    plans.extend(
        [
            move(Move("charge", 0, rng.choice([56, 108, 188]))),
            move(Move("jump", d, rng.choice([22, 34, 52]))),
            move(Move("attack", d, 32)),
            move(Move("fly", d, 26, rng.choice([8, 18, 24]))),
            move(Move("slam", d, 56, rng.choice([18, 30, 40]))),
            (Move("button", rng.choice([L1, R1]), 10), Move("move", SWORD, 64)),
        ]
    )
    rng.shuffle(plans)
    return plans


def arena(search, node, limit=220):
    """Keep several attack styles alive and consolidate verified damage."""
    if not node.world.gauge:
        options = [
            (Move("move", m, 96),) for m in (0, RIGHT, LEFT, JUMP, RIGHT | JUMP, SWORD, PUNCH, UP)
        ]
        node = search.expand(node, options[: len(search.games)], 0)
        if not node or not node.world.gauge:
            return None
    n = len(search.games)
    rng = search.rng
    if node.world.remote or any(
        abs(o.z - node.world.z) > 280 and abs(o.x - node.world.x) < 60 for o in node.world.entities
    ):
        # Foreground combat can hide the action that affects a distant adversary.
        from .survival import survival

        result = survival(search, node, limit)
        if result:
            return result
    if not node.world.targets and not any(1 < o.durability < 100 for o in node.world.entities):
        # Some bars appear well before any damageable actors enter the area.
        probes = [
            (Move("move", key, t),) for t in (144, 228, 318, 420) for key in (RIGHT, RIGHT | JUMP)
        ][:n]
        outcomes = list(search.pool.map(search.trial, [(j, node, p) for j, p in enumerate(probes)]))
        search.round += 1
        search.frames += sum(p[0].frames for p in probes)
        viable = [
            (len(v[-1][-1].targets), v[-1][-1].health, j)
            for j, v in enumerate(outcomes)
            if v and v[-1][-1].targets
        ]
        if viable:
            _, _, j = max(viable)
            data = outcomes[j]
            node = snapshot(search.games[j], data[-1][-1], extend(node.history, data))
            search.checkpoint(node)
    best = node
    frontier = [node]
    memory = {}
    visits = Counter()
    since = 0
    skills = experience(search, node)
    print("learned approaches", len(skills.examples), flush=True)
    print("arena", node.world.summary(), node.world.gauge, situation(node.world), flush=True)
    for step in range(limit):
        if (search.folder / "stop").exists():
            break
        group = (
            len(best.world.targets) > 1
            or sum(1 < obj.durability <= 4096 for obj in best.world.entities) > 1
        )
        if (since in (8, 100) or step == 0) and (not group or since == 100):
            from .practice import persist, repeat

            found = persist(search, best) or repeat(search, best)
            if found:
                best = found
                frontier = [best]
                memory.clear()
                since = 0
                search.checkpoint(best)
                if best.world.finished or not best.world.gauge:
                    return best
                continue
        plans = []
        for o in frontier:
            moves = battle_moves(o, rng)
            skill = skills.proposal(o.world, rng)
            if skill and rng.random() < 0.75:
                moves.insert(0, skill)
            for p in moves[: max(2, n // len(frontier) + 1)]:
                plans.append((o, p))
        rng.shuffle(plans)
        plans = plans[:n]
        outcomes = list(
            search.pool.map(search.trial, [(j, o, p) for j, (o, p) in enumerate(plans)])
        )
        search.round += 1
        search.frames += sum(m.frames for o, p in plans for m in p)
        candidates = []
        for j, stages in enumerate(outcomes):
            if not stages:
                continue
            s = stages[-1][-1]
            source = plans[j][0]
            if s.finished:
                return snapshot(search.games[j], s, extend(source.history, stages))
            o = opponent(s)
            dx = abs(s.x - o.x) if o else 100
            dy = o.y - s.y if o else 0
            key = situation(s)
            visits[key] += 1
            novelty = 70 / visits[key] ** 0.5
            penalty = (s.frame - best.world.frame) * 0.012
            score = -s.gauge * 10 + s.health * 0.95 + novelty - penalty - 0.07 * abs(dx - 55)
            if o and (s.targets or o.durability > 1):
                score -= 0.13 * abs(o.z - s.z) + 0.07 * abs(o.y - s.y)
            elif best.world.targets and s.gauge:
                score -= 100
            if o and dy > 30 and dx < 105:
                score += 15
            if s.gauge < source.world.gauge:
                print(
                    "meter",
                    step,
                    source.world.gauge,
                    "to",
                    s.gauge,
                    "shown",
                    s.displayed,
                    "hp",
                    s.health,
                    "act",
                    plans[j][1],
                    key,
                    flush=True,
                )
            if s.gauge > best.world.gauge:
                continue
            child = snapshot(search.games[j], s, extend(source.history, stages))
            candidates.append((score, child))
            if key not in memory or memory[key].world.health < s.health:
                memory[key] = child
            if len(memory) > 90:
                memory.pop(next(iter(memory)))
        if not candidates:
            frontier = [best]
            continue
        candidates.sort(key=lambda v: -v[0])
        top = min([s for _, s in candidates], key=lambda o: (o.world.gauge, -o.world.health))
        if top.world.gauge < best.world.gauge:
            if not skills.examples or len(top.history) - len(best.history) > 2:
                skills.learn(top.history[max(len(best.history), len(top.history) - 8) :])
            best = top
            frontier = [top]
            since = 0
            memory.clear()
            search.checkpoint(best)
            if top.world.gauge == 0:
                return best
            continue
        since += 1
        frontier = [s for _, s in candidates[: max(2, n // 3)]]
        if memory and rng.random() < 0.8:
            frontier.append(rng.choice(list(memory.values())))
        if since % 6 == 0:
            frontier.append(best)
        if step % 8 == 0:
            s = frontier[0].world
            print(
                "fight", step, s.gauge, s.displayed, s.health, len(visits), situation(s), flush=True
            )
            import cv2

            cv2.imwrite(str(search.folder / f"fight-{step}.png"), frontier[0].image[:, :, ::-1])
    if best.world.gauge < node.world.gauge:
        return best
    from .rhythm import pulse_search
    from .survival import survival

    return pulse_search(search, best) or survival(search, best, limit)
