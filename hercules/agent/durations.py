"""A shared, deterministic vocabulary of timed actions. Preserve the prior's indices."""

from dataclasses import replace

OFFSETS = (4, 8, 12, 16, 20, 24, 32, 40)


def adjustable(move):
    return move.key in ("move", "jump") and 12 <= move.hold <= 240


def extend(actions):
    """Allow shorter and longer presses while keeping each move's release phase."""
    merged = dict.fromkeys(actions)
    for move in actions:
        if adjustable(move):
            for delta in OFFSETS:
                for duration in (move.hold - delta, move.hold + delta):
                    if 4 <= duration <= 256:
                        merged[replace(move, hold=duration)] = None
    return list(merged)
