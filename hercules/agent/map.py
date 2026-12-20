"""Exhaust reachable corridors when the short-horizon policy cycles."""

from .moves import DOWN, LEFT, RIGHT, UP, Move
from .navigation import collision
from .recover import extend
from .search import snapshot
from .world import measure


def earlier_branches(search, node, goal):
    """Recover forks passed on the way in, including ones behind a hostile encounter."""
    from .elevation import ancestor

    history = node.history
    bins = {}
    for i in range(len(history) - 1, max(-1, len(history) - 170), -1):
        row = history[i]
        if row["scene"] != node.world.scene or node.world.frame - row["t"] > 4500:
            break
        dist = goal - row["x"]
        if not 340 < dist < 2600:
            continue
        key = (dist // 640, row["z"] // 80)
        if key not in bins or history[bins[key]]["hp"] < row["hp"]:
            bins[key] = i
    if not bins:
        return []
    indices = set(list(bins.values())[:6])
    first = min(indices)
    start = ancestor(search, node, first + 1)
    if not start:
        return []
    g = search.games[0]
    g.resume(start.state)
    result = [start]
    for i in range(first + 1, max(indices) + 1):
        move = Move(*history[i]["move"])
        g.step(move.inputs())
        search.frames += move.frames
        if i in indices:
            w = measure(g)
            if any(history[i][k] != v for k, v in w.summary().items()):
                raise RuntimeError("Fork drift")
            result.append(snapshot(g, w, history[: i + 1]))
    print("recovered forks", [(s.world.x, s.world.z, s.world.health) for s in result], flush=True)
    return result


def corridor(search, source, direction, explored, xmin):
    g = search.games[0]
    g.resume(source.state)
    m = Move("move", direction, 8)
    found = [source]
    overlap = 0
    for i in range(70):
        base = found[-1]
        state, _ = g.step(m.inputs())
        search.frames += m.frames
        w = measure(g)
        if not state.health or w.lives < base.world.lives or not w.hero or w.x < xmin:
            break
        if w.finished:
            found.append(snapshot(g, w, extend(base.history, [(base.world, m, w)])))
            break
        key = (w.x // 60, w.z // 60, w.y // 128)
        if key in explored:
            overlap += 1
        else:
            overlap = 0
        if overlap >= 5:
            break
        if abs(w.x - base.world.x) < 2 and i >= 1:
            break
        found.append(snapshot(g, w, extend(base.history, [(base.world, m, w)])))
    return found


def map_exits(search, node, span=3800):
    """Trace both possible horizontal runs on each newly reachable depth plane."""
    todo = [node]
    seen = set()
    explored = set()
    probes = set()
    goal = node.world.x
    last = node.history[-70:]
    goal = max([goal] + [r["x"] for r in last if r["scene"] == node.world.scene and r["z"] >= 0])
    todo.extend(earlier_branches(search, node, goal))
    n = len(search.games)
    for _ in range(60):
        if not todo or (search.folder / "stop").exists():
            break
        current = max(
            todo,
            key=lambda s: (
                s.world.x - 0.08 * (s.world.frame - node.world.frame) + 2 * s.world.health
            ),
        )
        todo.remove(current)
        cw = current.world
        region = (cw.x // 60, cw.z // 60, cw.y // 128)
        if region in explored:
            continue
        samples = []
        for key in (RIGHT, LEFT):
            passage = corridor(search, current, key, explored, goal - span)
            if key == RIGHT:
                for i, (old, new) in enumerate(zip(passage, passage[1:], strict=False)):
                    if new.world.health < old.world.health:
                        # Pay for more trials only where ordinary travel took a hit.
                        saved = bypass(search, passage[max(0, i - 4) : i + 1], new)
                        if saved:
                            if saved.world.finished or saved.world.x > goal + 132:
                                return saved
                            # Recovery moves can skip an exit between the two endpoints.
                            samples.extend(
                                corridor(search, saved, LEFT, explored, old.world.x - 48)
                            )
                            samples.extend(passage[i + 1 :])
                            passage = passage[: i + 1] + corridor(
                                search, saved, key, explored, goal - span
                            )
                        break
                edge = passage[-1]
                if edge.world.x < goal - 700 and edge.world.z in {s.world.z for s in todo}:
                    samples.extend(passage)
                    continue
                if (
                    edge.world.x <= goal + 132
                    and (edge.world.x // 60, edge.world.z // 60, edge.world.y // 128)
                    not in explored
                ):
                    import zlib

                    import cv2

                    (search.folder / f"lane-{search.round}-{edge.world.z}.z").write_bytes(
                        zlib.compress(edge.state, 1)
                    )
                    cv2.imwrite(
                        str(search.folder / f"lane-{search.round}-{edge.world.z}.png"),
                        edge.image[:, :, ::-1],
                    )
                    from .combat import resolve

                    near = edge.world.nearby
                    edge = resolve(search, edge)
                    if near:
                        samples.extend(corridor(search, edge, LEFT, explored, edge.world.x - 300))
                    alternative = (
                        intercept(search, passage)
                        if near and abs(near.x - edge.world.x) < 210
                        else None
                    )
                    if not alternative:
                        alternative = collision(search, edge)
                    if not alternative and near:
                        alternative = bypass(search, passage[-7:] + [edge], passage[-1])
                    if alternative:
                        if alternative.world.finished or alternative.world.x > goal + 132:
                            return alternative
                        todo.append(alternative)
            for s in passage:
                w = s.world
                if w.finished or w.x > goal + 132:
                    return s
                explored.add((w.x // 60, w.z // 60, w.y // 128))
                samples.append(s)
        print(
            "lane",
            cw.z,
            "extent",
            min(s.world.x for s in samples),
            max(s.world.x for s in samples),
            "queued",
            len(todo),
            flush=True,
        )
        options = []
        for o in sorted(samples, key=lambda s: -s.world.x):
            w = o.world
            for key in (UP, DOWN):
                p = (w.x // 24, w.z // 56, key)
                if p in probes:
                    continue
                probes.add(p)
                options.append((o, (Move("move", key, 126),)))
        for k in range(0, len(options), n):
            batch = options[k : k + n]
            results = list(
                search.pool.map(search.trial, [(j, o, p) for j, (o, p) in enumerate(batch)])
            )
            search.frames += 126 * len(batch)
            search.round += 1
            for j, stages in enumerate(results):
                if not stages:
                    continue
                start, m, w = stages[0]
                if abs(w.z - start.z) < 48:
                    continue
                p = (w.x // 90, w.z // 60, w.y // 128)
                if p in seen or (w.x // 60, w.z // 60, w.y // 128) in explored:
                    continue
                seen.add(p)
                todo.append(snapshot(search.games[j], w, extend(batch[j][0].history, stages)))
        del samples
    print("exhausted", len(explored), len(probes), flush=True)
    return None


def bypass(search, starts, edge):
    """Select a safer crossing from several timings, protecting future attempts."""
    from .moves import JUMP, PUNCH, SWORD

    n = len(search.games)
    winner = None
    for o in reversed(starts[::2]):
        plans = [
            (Move("move", key, 62), Move("move", RIGHT, 84))
            for key in [SWORD, RIGHT | SWORD, RIGHT | JUMP, PUNCH, RIGHT | PUNCH]
        ]
        plans += [(Move("fly", RIGHT, 32, delay), Move("move", RIGHT, 80)) for delay in (6, 16, 26)]
        for i in range(0, len(plans), n):
            batch = plans[i : i + n]
            results = list(search.pool.map(search.trial, [(j, o, p) for j, p in enumerate(batch)]))
            search.round += 1
            search.frames += sum(m.frames for p in batch for m in p)
            for j, stages in enumerate(results):
                if not stages:
                    continue
                w = stages[-1][-1]
                if w.x <= edge.world.x + 32 or w.health < edge.world.health:
                    continue
                score = w.health * 24 + w.x
                if not winner or score > winner[0]:
                    winner = score, snapshot(search.games[j], w, extend(o.history, stages))
        if winner and winner[1].world.health >= starts[0].world.health:
            break
    if winner:
        print("bypass", edge.world.x, winner[1].world.summary(), flush=True)
        return winner[1]
    return None


def intercept(search, passage):
    """Sample several approaches and attack timings when an actor closes a path."""
    from .moves import JUMP, PUNCH, SWORD
    from .search import damage

    edge = passage[-1].world
    n = len(search.games)
    winners = []
    for root in reversed(passage[-4:]):
        plans = [
            (Move("move", key, 60), Move("move", RIGHT, 94))
            for key in (SWORD, PUNCH, RIGHT | JUMP, RIGHT | SWORD, RIGHT | PUNCH)
        ]
        plans.extend(
            [(Move("fly", RIGHT, 32, delay), Move("move", RIGHT, 82)) for delay in (6, 16, 24)]
        )
        for i in range(0, len(plans), n):
            batch = plans[i : i + n]
            results = list(
                search.pool.map(search.trial, [(j, root, p) for j, p in enumerate(batch)])
            )
            search.frames += sum(m.frames for p in batch for m in p)
            search.round += 1
            for j, stages in enumerate(results):
                if not stages:
                    continue
                s = stages[-1][-1]
                if s.x > edge.x + 66 or damage(root.world, s) > 0 or s.finished:
                    score = s.x + 7 * s.health
                    winners.append(
                        (score, snapshot(search.games[j], s, extend(root.history, stages)))
                    )
        if winners and max(a.world.x for _, a in winners) > edge.x + 100:
            break
    if winners:
        best = max(winners, key=lambda item: item[0])[1]
        print("intercept", edge.x, best.world.summary(), flush=True)
        if best.world.x > edge.x + 48:
            return best
    return None
