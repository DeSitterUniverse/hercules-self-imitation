"""Revisit approaches to any stalled frontier. No map or level coordinates."""

from __future__ import annotations

import json
import zlib
from dataclasses import asdict

import cv2

from .moves import DOWN, L1, LEFT, PUNCH, R1, RIGHT, SWORD, UP, Move
from .search import Node, context, interaction_offsets, interactions, snapshot, value
from .world import measure


def anchors(search, node):
    """Use recent branch ancestors across several distances."""
    seen = set()
    for file in reversed(sorted(search.folder.glob("save-*.json"))):
        data = json.loads(file.read_text())
        if not data["path"] or len(data["path"]) >= len(node.history):
            continue
        w = data["world"]
        if node.world.frame - w["t"] > 6500:
            break
        if w["scene"] != node.world.scene or data["path"] != node.history[: len(data["path"])]:
            continue
        dist = node.world.x - w["x"]
        band = dist // 480
        if dist < 150 or dist > 5000 or band in seen:
            continue
        seen.add(band)
        blob = zlib.decompress(file.with_suffix(".z").read_bytes())
        g = search.games[0]
        g.resume(blob)
        yield Node(
            measure(g), blob, data["path"], cv2.imread(str(file.with_suffix(".png")))[:, :, ::-1]
        )


def extend(history, stages):
    data = history.copy()
    for s, m, t in stages:
        data.append(
            dict(
                **t.summary(),
                context=list(context(s)),
                move=list(asdict(m).values()),
                reward=round(value(s, t, [m], 0), 2),
                **({"meters": [s.gauge, t.gauge]} if s.gauge or t.gauge else {}),
            )
        )
    return data


def contact(search, source, goal, travel):
    """Resample the approach densely only near the current frontier."""
    g = search.games[0]
    g.resume(source.state)
    g.last_image = source.image
    s = source.world
    hist = source.history
    last_x = s.x
    samples = []
    elapsed = 0
    while elapsed < 1800:
        distance = goal - s.x
        if distance < 500 and (not samples or s.x - samples[-1].world.x >= 38):
            samples.append(snapshot(g, s, hist))
        if distance < -64:
            break
        if distance > 520:
            m = travel
        else:
            m = Move("move", RIGHT, 12)
        r, _ = g.step(m.inputs())
        elapsed += m.frames
        search.frames += m.frames
        t = measure(g)
        if not r.health or not t.hero or t.scene != s.scene:
            break
        hist = extend(hist, [(s, m, t)])
        if t.x <= last_x and elapsed > 84:
            break
        last_x = t.x
        s = t
    return samples


def options(rng):
    """Independent interventions and forward continuations, shared at every obstacle."""
    probes = [
        Move("button", SWORD, 64),
        Move("button", PUNCH, 56),
        Move("jump", RIGHT, 36),
        Move("charge", 0, 192),
        Move("move", UP, 144),
        Move("move", DOWN, 144),
        Move("button", L1, 24),
        Move("button", R1, 24),
        Move("fly", 0, 32, 12),
        Move("move", 0, 48),
        Move("move", LEFT, 24),
    ]
    continuations = [(Move("jump", RIGHT, k),) * n for k, n in [(32, 4), (72, 3), (118, 2)]]
    continuations.append((Move("move", RIGHT, 80),) * 2)
    # Cover all continuation types early, then try every remaining pairing.
    rng.shuffle(continuations)
    for offset in range(len(continuations)):
        for i, move in enumerate(probes):
            yield (move,) + continuations[(i + offset) % len(continuations)]


def follow_through(search, node):
    """Test whether a distant interaction opens a previously blocked passage."""
    if not interaction_offsets(node.world):
        return None
    settled = search.expand(node, [(Move("move", RIGHT, 90),)], 0)
    if not settled:
        return None
    goal = node.world.x + 64
    if settled.world.finished or settled.world.x > goal:
        return settled
    n = len(search.games)
    for dx in interaction_offsets(settled.world)[:4]:
        # Allow time to get back to the original obstacle, then test for passage.
        travel = Move("move", RIGHT, 80 + max(0, round(-dx / 4)))
        plans = [(*plan, travel) for plan in interactions(dx, search.rng)]
        for offset in range(0, len(plans), n):
            if (search.folder / "stop").exists():
                return None
            batch = plans[offset : offset + n]
            jobs = [(j, settled, p) for j, p in enumerate(batch)]
            outcomes = list(search.pool.map(search.trial, jobs))
            search.round += 1
            search.frames += sum(m.frames for p in batch for m in p)
            winners = []
            for j, stages in enumerate(outcomes):
                if stages:
                    end = stages[-1][-1]
                    if end.finished or end.x > goal:
                        winners.append((end.finished, end.health, end.x, j))
            if winners:
                j = max(winners)[-1]
                stages = outcomes[j]
                return snapshot(search.games[j], stages[-1][-1], extend(settled.history, stages))
    return None


def recover(search, node, limit=108):
    """Learn the consequence of changing an earlier action at various distances."""
    from .interaction import departure
    from .lanes import side_paths

    option = departure(search, node) or follow_through(search, node)
    if option:
        return option
    option = side_paths(search, node)
    revisited = option and any(
        abs(r["z"] - option.world.z) < 35
        and abs(r["x"] - option.world.x) < 230
        and abs(r["y"] - option.world.y) < 180
        for r in node.history[-60:]
    )
    if option and (not revisited or option.world.finished):
        return option
    from .traverse import sustain

    traverse = sustain(search, node)
    if traverse:
        return traverse
    from .climb import climb

    higher = climb(search, node)
    if higher or option:
        return higher or option
    from .elevation import recover_altitude

    option = recover_altitude(search, node)
    if option:
        return option
    return retry_approach(search, node, limit)


def retry_approach(search, node, limit=108):
    """Reconsider the timing of a blocked approach from earlier discoveries."""
    goal = node.world.x
    n = len(search.games)
    trials = 0
    for travel in (Move("move", RIGHT, 80), Move("jump", RIGHT, 40)):
        seen = set()
        for parent in anchors(search, node):
            entries = contact(search, parent, goal, travel)
            if not entries:
                continue
            print(
                "revisit",
                parent.world.x,
                "range",
                entries[0].world.x,
                entries[-1].world.x,
                "forms",
                set(o.world.hero.anim for o in entries),
                flush=True,
            )
            if entries[-1].world.x > goal + 64:
                return entries[-1]
            use = []
            for o in reversed(entries):
                key = (
                    (goal - o.world.x) // 40,
                    o.world.y // 40,
                    o.world.z // 64,
                    o.world.hero.anim,
                )
                if key not in seen:
                    use.append(o)
                seen.add(key)
            if not use:
                continue
            programs = list(options(search.rng))
            plans = [
                (o, p)
                for group in range(0, len(programs), n)
                for o in use
                for p in programs[group : group + n]
            ]
            for i in range(0, len(plans), n):
                if (search.folder / "stop").exists():
                    return None
                batch = plans[i : i + n]
                results = list(
                    search.pool.map(search.trial, [(j, o, p) for j, (o, p) in enumerate(batch)])
                )
                search.frames += sum(m.frames for _, p in batch for m in p)
                search.round += 1
                trials += 1
                wins = []
                for j, stages in enumerate(results):
                    if not stages:
                        continue
                    s = stages[-1][-1]
                    # A new ledge can lead to another jump before any
                    # horizontal improvement. Don't discard such branches.
                    higher = s.y < node.world.y - 115
                    if (
                        s.x > goal + 64
                        or s.scene != node.world.scene
                        or (higher and s.x > goal - 75)
                    ):
                        wins.append((s.x + 5 * s.health, j))
                if wins:
                    _, j = max(wins)
                    o, p = batch[j]
                    stages = results[j]
                    print(
                        "breakthrough", o.world.x, [str(m) for m in p], stages[-1][-1].x, flush=True
                    )
                    return snapshot(search.games[j], stages[-1][-1], extend(o.history, stages))
                if trials >= limit:
                    return None
                if trials % 12 == 0:
                    print("rollback trials", trials, "at", goal, flush=True)
    return None
