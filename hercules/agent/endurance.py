"""Learn survival in continuously scrolling scenes through parallel action trials."""

from .moves import DOWN, JUMP, LEFT, PUNCH, RIGHT, SWORD, UP, Move
from .recover import extend
from .search import snapshot
from .world import measure


def continuous_motion(search, node):
    """Identify scrolling with vertical control by counterfactual joystick inputs."""
    if not node.world.hero or node.world.mode != 1:
        return False
    tests = [(i, node, (Move("move", k, 80),)) for i, k in enumerate([UP, DOWN])]
    trials = list(search.pool.map(search.trial, tests))
    search.frames += 160
    if not all(trials):
        return False
    a, b = (steps[-1][-1] for steps in trials)
    return (
        a.hero
        and b.hero
        and a.y + 150 < b.y
        and abs(a.x - b.x) < 8
        and min(a.x, b.x) - node.world.x > 96
        and a.z == b.z
    )


def rollout(game, node, m):
    game.resume(node.state)
    w = node.world
    st, _ = game.step(m.inputs())
    end = measure(game)
    if not st.health or not end.health or end.lives < w.lives:
        return None
    stages = [(w, m, end)]
    if end.outcome and not end.finished:
        # Reloads and stage exits can report the same phase. Wait for evidence.
        wait = Move("move", 0, 480)
        game.step(wait.inputs())
        result = measure(game)
        if result.mode != 4 or result.lives < w.lives or not result.health:
            return None
        stages.append((end, wait, result))
    return stages


def step(search, node, horizon=96):
    w = node.world
    rng = search.rng
    choices = [
        0,
        LEFT,
        RIGHT,
        JUMP,
        JUMP | LEFT,
        JUMP | RIGHT,
        SWORD,
        PUNCH,
        UP,
        DOWN,
        UP | RIGHT,
        UP | LEFT,
    ]
    rng.shuffle(choices)
    core = [0, JUMP, LEFT, RIGHT]
    if horizon < 80:
        core.extend([JUMP | LEFT, JUMP | RIGHT])
    masks = list(dict.fromkeys(core + choices))
    options = [Move("move", mask, horizon) for mask in masks]
    n = min(len(search.games), len(options))
    for i in range(len(core), n):
        if rng.random() < 0.35:
            options[i] = Move("jump", rng.choice([0, LEFT, RIGHT]), horizon - 12)
    if w.hero:
        axes = [UP, DOWN, 0, LEFT, RIGHT, LEFT | UP, LEFT | DOWN, RIGHT | UP, RIGHT | DOWN]
        options = [Move("move", key | rng.choice([0, SWORD, SWORD]), horizon) for key in axes]
        rng.shuffle(options)
        options += [Move("attack", key, horizon - 6) for key in [UP, DOWN, 0]]
        n = min(len(options), len(search.games))

    tiebreak = [rng.random() for _ in range(n)]
    spent = [horizon] * n

    def trial(j):
        game = search.games[j]
        stages = rollout(game, node, options[j])
        spent[j] = game.frame - w.frame
        if not stages:
            return None
        end = stages[-1][-1]
        score = 100 * (end.health - w.health) + 10 * (end.inventory[4] - w.inventory[4])
        if w.gauge:
            score += 50 * (w.gauge - end.gauge)
        if w.hero and end.hero:
            # Leave time to react to incoming contacts. Keep enough exploration
            # to try a new lane before a hazard has entered melee range.
            separation = min(
                (abs(o.y - end.y) + abs(o.x - end.x) * 0.3 for o in end.targets), default=400
            )
            score += min(separation, 260) * 0.005
        score += tiebreak[j]
        if end.finished:
            score += 10000
        return score, j, end, stages

    results = [r for r in search.pool.map(trial, range(n)) if r]
    search.round += 1
    search.frames += sum(spent)
    if not results:
        return None
    score, j, end, stages = max(results)
    result = snapshot(search.games[j], end, extend(node.history, stages))
    result.history[-1]["reward"] = round(score, 2)
    print(
        search.round,
        "scroll",
        end.frame,
        "hp",
        end.health,
        "lives",
        end.lives,
        "control",
        options[j].direction,
        "scene",
        end.scene,
        "phase",
        end.phase,
        "item",
        end.inventory[4],
        flush=True,
    )
    return result


def endurance(search, node, limit=350, revisit=False):
    previous = [node]
    if revisit and not node.world.hero:
        from .stream import stream

        alternative = stream(search, node, min(limit, 550))
        if alternative:
            search.checkpoint(alternative)
            return alternative
    furthest = node.world.frame
    blocked = 0
    failures = 0
    for _ in range(limit):
        if (search.folder / "stop").exists():
            break
        if node.world.frame > blocked and failures:
            failures = 0
        # Repeated deaths can reflect the timing of a single jump. Refine
        # the decision interval only around the hazardous stretch.
        interval = (96, 48, 32, 24, 36, 28)[min(failures, 5)]
        if node.world.hero:
            interval = min(interval, 64)
        child = step(search, node, interval)
        if not child and failures % 4 == 2 and len(previous) > 1:
            from .timing import sweep

            child = sweep(search, previous, node.world.frame + interval // 2)
            if child:
                previous = [
                    v
                    for v in previous
                    if len(v.history) < len(child.history) - 1
                    and child.history[: len(v.history)] == v.history
                ]
        if not child:
            if len(previous) <= 1:
                from .elevation import ancestor

                index = len(node.history) - 1
                while (
                    index > 0
                    and node.history[index - 1]["scene"] == node.world.scene
                    and node.world.frame - node.history[index - 1]["t"] < 900
                ):
                    index -= 1
                if index >= len(node.history) - 1:
                    break
                anchor = ancestor(search, node, index + 1)
                if not anchor or anchor.world.mode != node.world.mode:
                    break
                previous = [anchor, node]
            failures += 1
            if failures == 12 and not node.world.hero:
                from .stream import stream

                alternative = stream(search, previous[0], limit=100)
                if alternative and alternative.world.frame > node.world.frame:
                    if alternative.world.finished:
                        search.checkpoint(alternative)
                        return alternative
                    previous = [alternative]
                    node = alternative
                    failures = 0
                    continue
            blocked = max(blocked, furthest + 280)
            count = 3 + search.rng.randrange(2, min(14, 4 + failures))
            previous = previous[: -min(count, len(previous) - 1)]
            node = previous[-1]
            print("retry", node.world.summary(), flush=True)
            continue
        w = child.world
        if w.finished or w.mode != node.world.mode or w.level != node.world.level:
            search.checkpoint(child)
            return child
        node = child
        furthest = max(furthest, w.frame)
        previous.append(node)
        previous = previous[-32:]
        if search.round % 12 == 0:
            search.checkpoint(node)
    search.checkpoint(node)
    return node
