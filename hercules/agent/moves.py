"""Generate timed pad inputs from a shared vocabulary of game controls."""

from __future__ import annotations

from dataclasses import dataclass

from ..sim import DOWN, JUMP, L1, LEFT, PUNCH, R1, RIGHT, SWORD, TRIANGLE, UP


@dataclass(frozen=True)
class Move:
    key: str
    direction: int = 0
    hold: int = 0
    lead: int = 0

    def inputs(self):
        k, d, t, n = self.key, self.direction, self.hold, self.lead
        if k == "move":
            return ((d, t),)
        if k == "button":
            return ((d, 6), (0, t))
        if k == "pulse":
            return ((d, 6), (0, t - 6)) * n
        if k == "jump":
            return ((d | JUMP, t), (d, 12))
        if k == "slam":
            return ((d | JUMP, n), (DOWN, t), (0, 12))
        if k == "fly":
            return ((d | JUMP, n), (d | SWORD, t), (d, 16))
        if k == "charge":
            return ((TRIANGLE, t), (0, 32))
        if k == "attack":
            return ((d | SWORD, 6), (d, t))
        if k == "strike":
            return ((d, n), (SWORD, 6), (0, t))
        if k == "rise":
            return ((d, n), (0, 12), (JUMP, 10), (SWORD, t), (0, 24))
        raise ValueError(k)

    @property
    def frames(self):
        return sum(n for _, n in self.inputs())

    def __str__(self):
        return f"{self.key}/{self.direction}/{self.hold}/{self.lead}"


def movements(rng, d=RIGHT):
    pick = rng.choice
    return [
        Move("move", d, pick([44, 60, 80])),
        Move("jump", d, pick([26, 38, 56, 72])),
        Move("fly", d, pick([12, 24, 32]), pick([8, 16, 24])),
        Move("attack", d, pick([20, 32, 44])),
        Move("strike", d, 30, pick([8, 16, 26])),
        Move("rise", d, 32, pick([12, 18, 26])),
    ]


def sample(rng):
    d = rng.choices([RIGHT, LEFT, 0, UP, DOWN], [40, 20, 16, 12, 12])[0]
    if rng.random() < 0.63:
        return rng.choice(movements(rng, d))
    return rng.choice(
        [
            Move("move", d, rng.choice([16, 32, 80, 124])),
            Move("charge", 0, rng.choice([96, 160, 208])),
            Move("button", rng.choice([PUNCH, SWORD, R1, L1]), 24),
            Move("jump", d, rng.choice([16, 40, 96])),
        ]
    )
