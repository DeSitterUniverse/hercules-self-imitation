"""Validate local firmware, disc and emulator before starting a campaign."""

import hashlib
import re
from pathlib import Path

from .sim import Paths

BIOS = "11052b6499e466bbf0a709b1f9cb6834a9418e66680387912451e971cf8a1fef"
DISC = "8ac297002f8584a45cbb0f325d6dd8044b180464733e8afea80a2a3920b66239"


def sha256(path: Path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def check_files(paths: Paths):
    paths.prepare(boot=True)
    if sha256(paths.bios) != BIOS:
        raise ValueError("Expected the verified US scph5501 BIOS")
    lines = paths.rom.read_text(encoding="utf-8-sig")
    tracks = re.findall(r'^\s*FILE\s+"(.+?)"\s+BINARY', lines, re.I | re.M)
    if len(tracks) != 1 or sha256(paths.rom.parent / tracks[0]) != DISC:
        raise ValueError("Expected a single-track US v1.1 Hercules disc")
