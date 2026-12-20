"""Cross score screens and loading screens on the same emulated console."""

import cv2

from .ending import card
from .moves import JUMP, Move
from .recover import extend
from .search import snapshot
from .world import measure


def settle(search, node):
    """Probe a possible automatic exit after an encounter has ended."""
    if not node.history or node.history[-1].get("meters", [None, None])[1] != 0:
        return None
    g = search.games[0]
    g.resume(node.state)
    for ticks in range(120, 1441, 120):
        read, _ = g.step(((0, 120),))
        search.frames += 120
        w = measure(g)
        if not read.health or w.lives < node.world.lives or w.gauge:
            break
        if w.mode == 4:
            history = extend(node.history, [(node.world, Move("move", 0, ticks), w)])
            return snapshot(g, w, history)
    return None


def advance(search, node):
    g = search.games[0]
    g.resume(node.state)
    start = node.world
    first = start.level
    history = node.history
    confirmed = False
    credits = False
    pending = 0
    for k in range(100):
        move = Move("button", JUMP, 114) if confirmed and not credits else Move("move", 0, 120)
        g.step(move.inputs())
        search.frames += move.frames
        w = measure(g)
        pending += 1
        title = card(w, g.last_image)
        if confirmed and title == "credits":
            if not credits:
                history = extend(history, [(start, Move("pulse", JUMP, 120, pending), w)])
                start = w
                pending = 0
                credits = True
                cv2.imwrite(str(search.folder / "credits.png"), g.last_image[:, :, ::-1])
                print("opening credits card", w.frame, flush=True)
            continue
        if credits and title == "the_end":
            history = extend(history, [(start, Move("move", 0, 120 * pending), w)])
            search.round += 1
            final = snapshot(g, w, history)
            search.checkpoint(final)
            print("THE END", w.frame, len(history), "decisions", flush=True)
            return final
        ready = (w.mode == 3 and w.phase) or (w.hero and w.hero.kind)
        playable = w.level != first and w.mode in (1, 2, 3) and not w.loading and ready and w.health
        # A score screen is allowed to finish loading before confirming.
        if (
            not confirmed
            and w.mode == 4
            and (
                w.scene == 1
                or (w.scene == 0 and pending >= 8 and g.last_image[:, :, 2].mean() > 75)
            )
        ):
            print("score screen", w.level, w.lives, flush=True)
            cv2.imwrite(str(search.folder / f"clear-{first:02d}.png"), g.last_image[:, :, ::-1])
            confirmed = True
            history = extend(history, [(start, Move("move", 0, 120 * pending), w)])
            start = w
            pending = 0
        elif playable:
            move = (
                Move("pulse", JUMP, 120, pending) if confirmed else Move("move", 0, pending * 120)
            )
            history = extend(history, [(start, move, w)])
            print("entered", w.level, "mode", w.mode, "phase", w.phase, w.summary(), flush=True)
            search.round += 1
            arrival = snapshot(g, w, history)
            search.checkpoint(arrival)
            return arrival
        if k % 8 == 7:
            print(
                "between stages",
                k,
                w.level,
                w.mode,
                w.phase,
                w.scene,
                w.loading,
                w.health,
                w.hero,
                flush=True,
            )
            cv2.imwrite(
                str(search.folder / f"between-{first:02d}-{k}.png"), g.last_image[:, :, ::-1]
            )
        if confirmed and pending >= 120:
            break
    raise RuntimeError("No new playable scene observed")
