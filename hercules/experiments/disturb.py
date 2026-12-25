"""Reproducible gamepad faults. Every condition spends the same number of ticks."""

from itertools import groupby

from ..sim import LEFT, RIGHT, Action


def disturb(action: Action, kind: str, frames: int) -> Action:
    ticks = [button for button, duration in action for _ in range(duration)]
    if frames < 1 or frames >= len(ticks) or not ticks[0]:
        raise ValueError("Fault requires an active start and a positive, shorter duration")
    if kind == "delay":
        ticks = [0] * frames + ticks[:-frames]
    elif kind == "release":
        # End the final press earlier, even when the macro ends with a release.
        last = len(ticks) - 1
        while not ticks[last]:
            last -= 1
        for i in range(max(0, last - frames + 1), last + 1):
            ticks[i] = 0
    elif kind == "wrong":
        opposite = LEFT if ticks[0] & RIGHT else RIGHT
        ticks[:frames] = [opposite] * frames
    elif kind == "reverse":
        if not all(button & (LEFT | RIGHT) in (LEFT, RIGHT) for button in ticks[:frames]):
            raise ValueError("Reversal requires one horizontal direction on every changed tick")
        ticks[:frames] = [button ^ (LEFT | RIGHT) for button in ticks[:frames]]
    else:
        raise ValueError(f"Unknown input fault {kind}")
    return tuple((key, sum(1 for _ in group)) for key, group in groupby(ticks))
