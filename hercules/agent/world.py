"""Read-only training instrumentation for the PS1 game engine.

Addresses refer to engine variables or linked-object layout, never landmarks.
Entity handles are ephemeral. They only identify changes within one rollout.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass

import cv2

from ..sim import START

U32 = struct.Struct("<I")
XYZ = struct.Struct("<iii")
BASE = 0x80000000
VIEW = (112, 80)


def picture(game):
    return cv2.resize(game.last_image, VIEW, interpolation=cv2.INTER_AREA)


@dataclass(frozen=True, slots=True)
class Object:
    addr: int
    kind: int
    x: int
    y: int
    z: int
    anim: int
    flag: int
    status: int
    param: int

    @property
    def durability(self):
        """Signed fixed-point health on damageable actors."""
        return (self.param if self.param < 2**31 else self.param - 2**32) >> 16


@dataclass(frozen=True, slots=True)
class World:
    frame: int
    scene: int
    health: int
    lives: int
    hero: Object | None
    targets: tuple[Object, ...]
    entities: tuple[Object, ...]
    inventory: bytes
    remote: tuple[Object, ...] = ()
    level: int = 0
    mode: int = 0
    outcome: int = 0
    phase: int = 0
    loading: int = 0
    gauge: int = 0
    displayed: int = 0

    @property
    def finished(self):
        return (
            bool(self.health and self.outcome >= 4 and self.outcome == self.phase) or self.mode == 4
        )

    def engine(self):
        return dict(
            level=self.level,
            mode=self.mode,
            outcome=self.outcome,
            phase=self.phase,
            loading=self.loading,
        )

    @property
    def x(self):
        return self.hero.x if self.hero else 0

    @property
    def y(self):
        return self.hero.y if self.hero else 0

    @property
    def z(self):
        return self.hero.z if self.hero else 0

    @property
    def nearby(self):
        return min(
            (
                o
                for o in self.targets + (self.remote if self.gauge else ())
                if abs(o.z - self.z) < 64 and abs(o.y - self.y) < 220
            ),
            key=lambda o: abs(o.x - self.x) + abs(o.z - self.z) * 2,
            default=None,
        )

    def summary(self):
        return dict(
            t=self.frame,
            x=self.x,
            y=self.y,
            z=self.z,
            hp=self.health,
            lives=self.lives,
            scene=self.scene,
            count=len(self.targets),
            anim=self.hero.anim if self.hero else -1,
            bag=self.inventory.hex(),
        )


def measure(game):
    return decode(game.peek(), game.frame)


def decode(data, frame):
    def word(off):
        return U32.unpack_from(data, off)[0]

    def ptr(off):
        return word(off) - BASE

    def entity(off):
        x, y, z = XYZ.unpack_from(data, off)
        return Object(
            off,
            word(off + 44) >> 16,
            x >> 16,
            y >> 16,
            z >> 16,
            word(off + 52) & 65535,
            word(off + 108),
            word(off + 80),
            word(off + 236),
        )

    def ok(off):
        return 0 < off < len(data) - 308 and off % 4 == 0

    objs = {}
    addr = ptr(0x748F0)
    while ok(addr) and len(objs) < 180 and addr not in objs:
        obj = entity(addr)
        if obj.kind >= 8192:
            break
        objs[addr] = obj
        addr = ptr(addr + 104)
    hero = objs.get(ptr(0x74930))
    # The current-actor slot can point at a temporary effect during encounters.
    # The active sprite list still contains the controlled actor.
    if hero is None or hero.kind != 1:
        hero = next((o for o in objs.values() if o.kind == 1), None)
    targets = []
    remote = []
    count = word(0x73A78)
    if count <= 96 and hero:
        for i in range(count):
            k = ptr(0x73A7C + i * 4)
            if k in objs:
                targets.append(objs[k])
            elif ok(k):
                obj = entity(k)
                if 0 < obj.kind < 8192:
                    remote.append(obj)
    return World(
        frame,
        data[0x100FD8],
        data[0x34F34],
        data[0x34F1C],
        hero,
        tuple(targets),
        tuple(o for o in objs.values() if o != hero),
        data[0x34F20:0x34F2C],
        tuple(remote),
        data[0x34F10],
        data[0x34F1A],
        data[0x34F11],
        data[0x34F12],
        data[0x34F13],
        word(0x74718) >> 16 if data[0x34F1A] in (1, 2) else 0,
        word(0x74718) & 0xFFFF if data[0x34F1A] in (1, 2) else 0,
    )


def new_game(game):
    """Start a regular game from power-on using the default title selection."""
    if game.frame != 0:
        raise ValueError("Start with a fresh powered-on core")
    for _ in range(95):
        s, _ = game.step(((START, 6), (0, 114)))
        # Scene arrival precedes the first player sprite. Waiting for the
        # sprite here would add an extra title pulse during the opening.
        if s.scene == 252:
            game.step(((0, 180),))
            root = measure(game)
            if root.health and root.hero:
                return root
            break
    raise RuntimeError("Failed to reach the playable opening from power-on")
