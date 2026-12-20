"""Re-simulate the agent's own training paths from BIOS to obtain labels.

Check every decision against the training branch before publishing a dataset.
The policy never receives bootstrap or gameplay RAM, savestates, or position.
"""

import hashlib
import json
import zlib
from pathlib import Path

import cv2
import numpy as np

from ..sim import Game, Paths
from ..verify import check_files
from .moves import Move
from .world import measure, new_game, picture


def index(folder):
    return folder / (folder / "latest").read_text().strip()


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _reuse(source, trial, path, g):
    """Continue a previously checked prefix when collecting training labels only."""
    with np.load(source, allow_pickle=False) as data:
        actions = json.loads(str(data["actions"]))
        digest = str(data["source"])
        images = list(data["images"])
    if len(actions) != len(images) or actions != [r["move"] for r in path[: len(actions)]]:
        raise ValueError("Not a continuation of the earlier dataset")
    for f in trial.parent.glob("save-*.json"):
        if file_hash(f) != digest:
            continue
        prefix = json.loads(f.read_text())["path"]
        if prefix != path[: len(actions)]:
            raise ValueError("Prefix outcomes differ")
        g.resume(zlib.decompress(f.with_suffix(".z").read_bytes()))
        g.last_image = cv2.imread(str(f.with_suffix(".png")))[:, :, ::-1]
        if any(prefix[-1][k] != v for k, v in measure(g).summary().items()):
            raise ValueError("Prefix snapshot drift")
        print("continuing training data", len(actions), flush=True)
        return images, actions
    raise FileNotFoundError("No matching prior snapshot in the same exploration")


def collect(trial, output, prefix=None):
    trial = Path(trial)
    if trial.is_dir():
        trial = index(trial).with_suffix(".json")
    info = json.loads(trial.read_text())
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    paths = Paths.local()
    check_files(paths)
    images = []
    labels = []
    with Game(paths, boot=True, forward_only=prefix is None) as g:
        if prefix is None:
            start = new_game(g)
            print("fresh game", start.summary(), len(info["path"]), "decisions", flush=True)
        else:
            images, labels = _reuse(prefix, trial, info["path"], g)
        for i, row in enumerate(info["path"][len(labels) :], start=len(labels)):
            images.append(picture(g))
            labels.append(row["move"])
            m = Move(*row["move"])
            g.step(m.inputs())
            obs = measure(g)
            mismatches = {k: (row[k], v) for k, v in obs.summary().items() if row[k] != v}
            if mismatches:
                raise ValueError(f"Failed replay at decision {i}: {mismatches}")
            if i % 100 == 99:
                print("verified", i + 1, "of", len(info["path"]), obs.summary(), flush=True)
        if measure(g).summary() != info["world"]:
            raise ValueError("Final training state mismatch")
        if not cv2.imwrite(str(output.with_suffix(".png")), g.last_image[:, :, ::-1]):
            raise OSError(output)
    np.savez_compressed(
        output,
        images=np.stack(images),
        actions=json.dumps(labels),
        source=file_hash(trial),
        resumed=prefix is not None,
        last=json.dumps(info["world"]),
    )
    print("verified", len(labels), "decisions and outcomes", info["world"], flush=True)
