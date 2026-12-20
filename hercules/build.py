"""Build an isolated .NET Framework front end against the user's installed BizHawk."""

import os
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXE = ROOT / ".build/Hawk4.exe"


def build(home: Path) -> Path:
    target = EXE.parent / "dll"
    target.mkdir(parents=True, exist_ok=True)
    source = ROOT / "host/Hawk.cs"
    dll = home / "dll"
    refs = [
        "netstandard",
        "BizHawk.Common",
        "BizHawk.Emulation.Common",
        "BizHawk.Emulation.Cores",
        "BizHawk.Emulation.DiscSystem",
        "BizHawk.Client.Common",
        "System.IO.Compression",
        "System.IO.Compression.FileSystem",
    ]
    config = (
        (home / "EmuHawk.exe.config")
        .read_text(encoding="utf-8-sig")
        .replace(
            "<runtime>",
            '<runtime><assemblyBinding xmlns="urn:schemas-microsoft-com:asm.v1">'
            '<probing privatePath="dll" /></assemblyBinding>',
        )
    )
    EXE.with_suffix(".exe.config").write_text(config, encoding="utf8")
    for path in [*dll.glob("*.dll"), dll / "shock.wbx.zst"]:
        dest = target / path.name
        if not dest.is_file() or path.stat().st_mtime_ns != dest.stat().st_mtime_ns:
            shutil.copy2(path, dest)
    compiler = Path(os.environ["WINDIR"]) / "Microsoft.NET/Framework64/v4.0.30319/csc.exe"
    subprocess.run(
        [
            compiler,
            "/nologo",
            "/optimize+",
            "/platform:x64",
            f"/lib:{target}",
            *[f"/r:{name}.dll" for name in refs],
            f"/out:{EXE}",
            source,
        ],
        check=True,
    )
    EXE.with_suffix(".home").write_text(str(home.resolve()))
    return EXE


if __name__ == "__main__":
    from dotenv import dotenv_values

    build(Path(dotenv_values(ROOT / ".env")["BIZHAWK_HOME"]))
