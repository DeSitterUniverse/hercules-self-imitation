"""Checks for the autonomous game-wide learner."""

import random
import struct
from dataclasses import replace

import pytest

from hercules.agent.moves import Move, movements, sample
from hercules.agent.search import (
    Experience,
    FrameBudget,
    FrameLimitReached,
    SearchGame,
    changes,
    damage,
    value,
)
from hercules.agent.world import BASE, Object, World, decode
from hercules.sim import JUMP, RIGHT, Game, Paths


def test_game_controls_are_bounded_and_held_inputs_can_cross_decisions():
    rng = random.Random(1)
    for m in movements(rng) + [sample(rng) for _ in range(200)]:
        assert m.frames > 0
        assert all(0 <= key < 2048 and 0 < n <= 65535 for key, n in m.inputs())
    hold = Move("move", RIGHT | JUMP, 64)
    assert hold.inputs() + hold.inputs() == ((RIGHT | JUMP, 64),) * 2
    assert Move("pulse", JUMP, 120, 4).frames == 480


def test_pointer_cycle_remote_entities_and_signed_positions():
    data = bytearray(2**21)

    def put(addr, x):
        struct.pack_into("<I", data, addr, x)

    def entity(addr, kind, x):
        put(addr, (x << 16) & 0xFFFFFFFF)
        put(addr + 44, kind << 16)
        put(addr + 104, BASE + addr)

    put(0x748F0, BASE + 0x300)
    put(0x74930, BASE + 0x300)
    put(0x73A78, 2)
    put(0x73A7C, BASE + 0x600)
    put(0x73A80, 0xFFFFFFFF)
    entity(0x300, 1, -9)
    entity(0x600, 11, 25)
    w = decode(data, 124)
    assert w.x == -9 and not w.targets and not w.entities
    assert len(w.remote) == 1 and w.remote[0].x == 25
    assert not decode(bytes(2**21), 1).hero


def test_damage_requires_stable_identity_and_real_health_loss():
    hero = Object(10, 1, 100, 200, 128, 3, 0, 1, 65536)
    foe = Object(20, 2, 125, 200, 128, 1, 1, 1, 9 << 16)
    w = World(30, 17, 100, 3, hero, (foe,), (foe,), bytes(12))
    far = replace(w, targets=(), entities=(), remote=(foe,))
    assert changes(w, far) == (0, 0) and damage(w, far) == 0
    assert damage(w, replace(w, entities=(replace(foe, kind=3, param=0),))) == 0
    assert not replace(w, targets=(replace(foe, z=300),)).nearby
    hit = replace(foe, param=3 << 16)
    child = replace(w, targets=(hit,), entities=(hit,))
    assert damage(w, child) == 6
    hit = replace(foe, param=0xFFF90000)
    dead = replace(w, targets=(), entities=(hit,))
    assert damage(w, dead) == 9 and changes(w, dead) == (1, 0)
    assert value(w, dead, [], 0) > value(w, child, [], 0) > value(w, w, [], 0)
    assert value(w, replace(dead, lives=2), [], 0) < 0
    assert not w.finished and not replace(w, phase=3).finished
    assert replace(w, phase=5, outcome=5).finished
    assert not replace(w, phase=2, outcome=2, health=0, lives=2).finished
    assert not replace(w, phase=2, outcome=2).finished
    assert not replace(w, phase=4, outcome=4, health=0).finished


def test_context_transfer_uses_relative_features():
    brain = Experience()
    action = Move("jump", RIGHT, 24)
    brain.add((10, 0, 1, 0), action, 6)
    assert brain.recall((10, 1, 1, 0)) == [action]
    assert not brain.recall((11, 0, 1, 0))
    brain.add((10, 0, 1, 0), action, -21)
    assert not brain.recall((10, 0, 1, 0))


def test_search_budget_stops_at_the_first_move_that_does_not_fit():
    budget = FrameBudget(11)
    budget.reserve(9)
    with pytest.raises(FrameLimitReached):
        budget.reserve(4)
    with pytest.raises(FrameLimitReached):
        budget.reserve(1)
    assert budget.used == 9 and budget.exhausted


@pytest.mark.live
def test_search_budget_counts_executed_frames_across_restores():
    budget = FrameBudget(9)
    with SearchGame(Paths.local(), budget) as game:
        game.step(((0, 4),))
        game.restore()
        game.step(((0, 2), (RIGHT, 3)))
        assert game.frame == 5 and budget.used == 9
        with pytest.raises(FrameLimitReached):
            game.step(((0, 1),))
        assert game.frame == 5 and budget.used == 9


@pytest.mark.live
def test_forward_only_blocks_snapshots():
    with Game(forward_only=True) as game:
        assert game.frame == 0 and not game.slots
        for op in [1, 2, 5, 6]:
            with pytest.raises(RuntimeError, match="forward-only"):
                game._send(bytes([op, 0]))
        assert game.step(((0, 1),))[0].frame == 1
        assert len(game.peek(0x34F10, 32)) == 32
