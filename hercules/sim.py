"""Synchronous Nymashock client. Only Python's scoring code uses the telemetry."""

from __future__ import annotations

import os
import struct
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from threading import Timer

import cv2
import numpy as np
from dotenv import dotenv_values

from .build import EXE, ROOT, build

RIGHT, LEFT, JUMP, SWORD, PUNCH, UP, DOWN, START, R1, L1, TRIANGLE = (1 << i for i in range(11))
Phase = tuple[int, int]
Action = tuple[Phase, ...]
_PACKET = struct.Struct("<iIBIIIB")


@dataclass(frozen=True)
class Readout:
    frame: int
    x: float
    health: int
    remaining: int
    rescued: int
    gate: int
    scene: int


@dataclass(frozen=True)
class Paths:
    home: Path
    rom: Path
    bios: Path
    state: Path

    @classmethod
    def local(cls, state=None):
        env = {**dotenv_values(ROOT / ".env"), **os.environ}
        if not env.get("BIZHAWK_HOME") or not env.get("HERCULES_ROM"):
            raise ValueError("Set BIZHAWK_HOME and HERCULES_ROM in .env (see .env.example)")
        home = Path(env["BIZHAWK_HOME"])
        if state == "opening":
            state = env.get("HERCULES_OPENING") or ROOT / "savestates/hercules-level1-start.State"
        return cls(
            home,
            Path(env["HERCULES_ROM"]),
            Path(env.get("HERCULES_BIOS") or home / "Firmware/scph5501.bin"),
            Path(
                state or env.get("HERCULES_STATE") or ROOT / "savestates/dummy-damage-start.State"
            ),
        )

    def prepare(self, boot=False):
        required = (self.home / "dll/shock.wbx.zst", self.rom, self.bios)
        for path in required if boot else (*required, self.state):
            if not path.is_file():
                raise FileNotFoundError(path)
        marker = EXE.with_suffix(".home")
        if (
            not EXE.is_file()
            or not marker.is_file()
            or marker.read_text() != str(self.home.resolve())
            or not (EXE.parent / "dll/shock.wbx.zst").is_file()
            or any(
                p.stat().st_mtime > EXE.stat().st_mtime
                for p in (
                    ROOT / "host/Hawk.cs",
                    ROOT / "hercules/build.py",
                    self.home / "dll/BizHawk.Emulation.Cores.dll",
                )
            )
        ):
            build(self.home)


class Game:
    def __init__(self, paths=None, display=None, *, boot=False, forward_only=False):
        boot = boot or forward_only
        self.forward_only = forward_only
        paths = paths or Paths.local()
        paths.prepare(boot=boot)
        self.boot = boot
        self.display = display
        self.log = tempfile.TemporaryFile()
        self.proc = subprocess.Popen(
            [
                EXE,
                paths.rom.resolve(),
                paths.bios.resolve(),
                "--forward-only" if forward_only else "-" if boot else paths.state.resolve(),
                paths.home.resolve() / "gamedb",
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self.log,
            cwd=EXE.parent,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        watchdog = Timer(45, self.proc.kill)
        watchdog.start()
        try:
            version, self.frame = struct.unpack("<4si", self._read(8))
            if version != (b"HRF4" if forward_only else b"HRC4"):
                raise RuntimeError(f"Unexpected bridge signature {version!r}")
            self.slots = {}
            if not forward_only:
                self.save(0)
        except BaseException:
            self.close()
            raise
        finally:
            watchdog.cancel()

    def close(self):
        self.proc.stdin.close()
        self.proc.stdout.close()
        try:
            self.proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
        self.log.close()

    def __enter__(self):
        return self

    def __exit__(self, *unused):
        self.close()

    def _read(self, n):
        data = self.proc.stdout.read(n)
        if len(data) != n:
            self.log.seek(0)
            raise RuntimeError(
                "Nymashock stopped\n" + self.log.read()[-1800:].decode(errors="replace")
            )
        return data

    def _send(self, data):
        if self.forward_only and data[0] not in (3, 4):
            raise RuntimeError("Only pad input and observation are available in forward-only mode")
        self.proc.stdin.write(data)
        self.proc.stdin.flush()

    def save(self, slot):
        self._send(bytes([1, slot]))
        (size,) = struct.unpack("<i", self._read(4))
        if size <= 0:
            raise RuntimeError("Empty core state")
        self.slots[slot] = self.frame

    def restore(self, slot=0):
        expected = self.slots[slot]
        self._send(bytes([2, slot]))
        (self.frame,) = struct.unpack("<i", self._read(4))
        if self.frame != expected:
            raise RuntimeError(f"Restore drift {self.frame} != {expected}")

    def peek(self, offset=0, length=2**21):
        """Read-only MainRAM for environment instrumentation."""
        if not (offset >= 0 and length > 0 and offset + length <= 2**21):
            raise ValueError("Outside MainRAM")
        self._send(struct.pack("<BBii", 4, 0, offset, length))
        return self._read(length)

    def export(self, slot):
        """Transfer a local training snapshot between emulator workers."""
        if slot not in self.slots:
            raise KeyError(slot)
        self._send(bytes([5, slot]))
        return self._read(struct.unpack("<i", self._read(4))[0])

    def resume(self, data):
        if not 0 < len(data) <= 64 << 20:
            raise ValueError("Invalid snapshot size")
        self._send(struct.pack("<BBi", 6, 0, len(data)) + data)
        self.frame = struct.unpack("<i", self._read(4))[0]

    def step(self, action: Action, render=True) -> tuple[Readout, np.ndarray | None]:
        if not 1 <= len(action) <= 255 or any(
            not 1 <= n <= 65535 or not 0 <= m < 2048 for m, n in action
        ):
            raise ValueError(action)
        if self.display is None:
            return self._advance(action, render)
        for mask, n in action:
            while n:
                count = min(2, n)
                status, image = self._advance(((mask, count),), True)
                self.display(status, image)
                if not self.boot and not status.health:
                    return status, image
                n -= count
        return status, image

    def _advance(self, action, render):
        payload = b"".join(struct.pack("<HH", mask, n) for mask, n in action)
        self._send(bytes([3, int(render), len(action)]) + payload)
        frame, x, *rest = _PACKET.unpack(self._read(_PACKET.size))
        expected = self.frame + sum(n for _, n in action)
        if frame != expected:
            raise RuntimeError(f"Frame drift {frame} != {expected}")
        self.frame = frame
        image = None
        if render:
            w, h = struct.unpack("<ii", self._read(8))
            if not 0 < w <= 2048 or not 0 < h <= 1024:
                raise RuntimeError(f"Invalid frame dimensions {w} x {h}")
            data = np.frombuffer(self._read(w * h * 4), np.uint8).reshape(h, w, 4)
            image = cv2.cvtColor(data, cv2.COLOR_BGRA2RGB)
            self.last_image = image
        return Readout(frame, x / 65536, *rest), image
