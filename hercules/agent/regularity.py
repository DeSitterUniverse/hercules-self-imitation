"""Predict new interaction sites from spatial regularity in past rewards."""

from collections import Counter
from dataclasses import dataclass
from math import log2
from statistics import median

from .moves import LEFT, RIGHT, Move


@dataclass(frozen=True)
class Pattern:
    period: float
    offset: float
    occupied: tuple[float, ...]
    actions: tuple[Move, ...]
    poses: tuple[int, ...]
    circumference: float = 0

    def difference(self, goal, x):
        delta = goal - x
        if not self.circumference:
            return delta
        return delta - self.circumference * round(delta / self.circumference)

    def candidates(self, x):
        k = round((x - self.offset) / self.period)
        return [
            position
            for i in range(k - 4, k + 5)
            if (position := self.offset + i * self.period) > 0 or self.circumference
            if all(
                abs(self.difference(position, seen)) > self.period * 0.42 for seen in self.occupied
            )
        ]

    def target(self, x, index):
        sites = sorted(self.candidates(x), key=lambda p: abs(self.difference(p, x)))
        if sites:
            return sites[index % min(len(sites), 3)]
        return None

    def propose(self, x, target, rng):
        from .moves import JUMP, SWORD

        if target is None:
            return None
        dx = self.difference(target, x)
        if abs(dx) < 0.18 * self.period and self.actions:
            return rng.choice(self.actions)
        d = RIGHT if dx > 0 else LEFT
        span = round(abs(dx) / 4)
        return Move(
            "move", d | rng.choice([0, JUMP, SWORD]), min(110, max(8, span + rng.randint(-8, 12)))
        )


def fit_sites(sites):
    """Robustly fit a one-dimensional integer lattice with missing sites."""
    xs = sorted(set(sites))
    if len(xs) < 3:
        return None
    gaps = [b - a for a, b in zip(xs, xs[1:], strict=False)]
    if min(gaps) < 140:
        return None
    # Prefer the largest spacing supported by adjacent rewards.
    for pitch in sorted(set(gaps + [median(gaps)]), reverse=True):
        idx = [round((x - xs[0]) / pitch) for x in xs]
        if len(set(idx)) != len(xs):
            continue
        center = sum(idx) / len(idx)
        pitch = sum((k - center) * x for k, x in zip(idx, xs, strict=True)) / sum(
            (k - center) ** 2 for k in idx
        )
        offset = sum(xs) / len(xs) - center * pitch
        errors = [abs(x - offset - k * pitch) for k, x in zip(idx, xs, strict=True)]
        if max(errors) < pitch * 0.17 and max(idx) < len(xs) * 2:
            return pitch, offset
    return None


def successful_regions(history):
    """Locations just before a reward, with a short window for delayed effects."""
    regions = []
    for i in range(len(history) - 1, -1, -1):
        row = history[i]
        a, b = row.get("meters", (0, 0))
        if not a:
            break
        if a > b:
            xs = sorted(r["x"] for r in history[max(0, i - 4) : i + 1])
            regions.append(xs[len(xs) // 2])
    return regions


def pattern(history):
    sites = successful_regions(history)
    fit = fit_sites(sites)
    if not fit:
        return None
    poses = Counter()
    moves = Counter()
    wraps = []
    for i in range(len(history) - 1, -1, -1):
        row = history[i]
        a, b = row.get("meters", (0, 0))
        if not a:
            break
        if i and history[i - 1].get("meters"):
            jump = abs(history[i - 1]["x"] - row["x"])
            action = Move(*row["move"])
            if jump > max(fit[0] * 3, action.frames * 10):
                wraps.append(jump + action.frames * 4)
        if a <= b:
            continue
        close = history[max(0, i - 6) : i + 1]
        poses.update({r["anim"] // 8 for r in close})
        moves.update(sorted({Move(*r["move"]) for r in close}, key=str))
    important = tuple(k for k, v in poses.most_common(6) if v >= len(sites) * 0.6)
    frequent = tuple(m for m, v in moves.most_common(12) if v >= 2 and m.frames <= 120)
    circumference = 0
    if wraps:
        # Estimate a wrap from discontinuities too large to be normal movement.
        # A binary angular unit is common in fixed-point geometry.
        estimated = median(wraps)
        binary = 2 ** round(log2(estimated))
        circumference = binary if abs(binary - estimated) < estimated * 0.06 else estimated
        pitch, origin = fit
        refined = circumference / round(circumference / pitch)
        offset = sum(x - round((x - origin) / pitch) * refined for x in sites) / len(sites)
        fit = refined, offset
    return Pattern(*fit, tuple(sites), frequent, important, circumference)
