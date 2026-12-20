"""Detect new travel axes by probing regularly spaced spots across accessible ground."""

from .moves import DOWN, LEFT, UP, Move
from .recover import extend
from .search import snapshot
from .world import measure


def side_paths(search, node, span=3600, *, only_new=False):
    w = node.world
    g = search.games[0]
    n = len(search.games)
    source = node
    tests = []
    obstacles = 0
    fallback = None
    recent = node.history[-50:]
    for it in range(span // 48):
        if (search.folder / "stop").exists():
            return None
        for key in (UP, DOWN):
            tests.append((source, (Move("move", key, 88),)))
        if len(tests) >= n or obstacles >= 2 or it + 1 == span // 48:
            for off in range(0, len(tests), n):
                batch = tests[off : off + n]
                probes = list(
                    search.pool.map(search.trial, [(j, o, p) for j, (o, p) in enumerate(batch)])
                )
                search.round += 1
                search.frames += sum(p[0].frames for o, p in batch)
                for j, stages in enumerate(probes):
                    if not stages:
                        continue
                    end = stages[-1][-1]
                    start = batch[j][0]
                    if abs(end.z - w.z) > 40 or end.finished:
                        known = any(
                            abs(r["z"] - end.z) < 35
                            and abs(r["x"] - end.x) < 230
                            and abs(r["y"] - end.y) < 180
                            for r in recent
                        )
                        if known and not end.finished:
                            if fallback is None:
                                fallback = snapshot(
                                    search.games[j], end, extend(start.history, stages)
                                )
                            continue
                        print("new direction", start.world.x, end.summary(), flush=True)
                        return snapshot(search.games[j], end, extend(start.history, stages))
            tests = []
            if obstacles >= 2:
                break
        g.resume(source.state)
        m = Move("move", LEFT, 14) if not obstacles else Move("jump", LEFT, 72)
        status, _ = g.step(m.inputs())
        search.frames += m.frames
        s = measure(g)
        if (
            not status.health
            or not s.hero
            or not s.health
            or s.level != w.level
            or s.lives < w.lives
        ):
            break
        if source.world.x - s.x < 10:
            obstacles += 1
        else:
            obstacles = 0
        source = snapshot(g, s, extend(source.history, [(source.world, m, s)]))
    print("lateral probes", w.x, source.world.x, "no change", flush=True)
    return None if only_new else fallback
