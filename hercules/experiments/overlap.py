"""Post-training comparison of the reserved handoffs and the actual training corpus."""

import hashlib
import json

import numpy as np
import torch

from ..agent.dataset import file_hash
from ..agent.policy import Controller
from ..agent.world_model import FORMAT, rgb
from .adapt import SHIFTS, translate
from .learning import correction_examples
from .routes import check_bank, digest


def color(image):
    return hashlib.sha256(rgb(image).tobytes()).digest()


def overlap(ref, model, bank, initial, corrections, branches, timing, output):
    manifest = bank / "manifest.json"
    data = json.loads(manifest.read_text())
    check_bank(data, ref)
    checkpoint = torch.load(model, weights_only=True, map_location="cpu")
    meta = checkpoint["experiment"]
    prior = torch.load(initial, weights_only=True, map_location="cpu")
    if (
        checkpoint["format"] != FORMAT
        or meta["reference"] != data["reference"]
        or file_hash(initial) != meta["prior"]
        or prior["experiment"]["corrections"] != file_hash(corrections)
    ):
        raise ValueError("Expected the planner's original training sources")
    recovered = correction_examples(ref, corrections).context
    gray = {digest(im) for im in ref.images}
    colors = {color(im) for im in ref.images}
    # Include all possible translations, even if only a subset was sampled.
    for dx, dy in SHIFTS:
        altered = translate(ref.pixels[:, 0], dx, dy)
        gray.update(hashlib.sha256(im.tobytes()).digest() for im in altered.numpy())
    for name, folder in (("branches", branches), ("timing", timing)):
        source = folder / "report.json"
        if file_hash(source) != meta[name]:
            raise ValueError("Different training branches")
        for trial in json.loads(source.read_text())["trials"]:
            path = folder / f"{trial['step']:04}-{trial['rank']}.npz"
            if file_hash(path) != trial["sha256"]:
                raise ValueError("Damaged training archive")
            with np.load(path, allow_pickle=False) as archive:
                # Include terminal targets in the comparison too.
                for image in archive["images"]:
                    gray.add(digest(image))
                    colors.add(color(image))
    points = []
    for route in data["routes"]:
        for p in route["points"]:
            path = bank / (p["name"] + ".npz")
            if file_hash(path) != p["sha256"]:
                raise ValueError("Damaged handoff archive")
            with np.load(path, allow_pickle=False) as archive:
                images = archive["images"]
            controller = Controller(model)
            for im in images:
                controller.observe(im)
            # Earlier Adapt recoveries were stored as CNN features only.
            match = torch.isclose(recovered, controller.history, atol=1e-5, rtol=1e-5)
            points.append(
                dict(
                    name=p["name"],
                    new_gray=sum(digest(im) not in gray for im in images),
                    new_rgb=sum(color(im) not in colors for im in images),
                    recovery_matches=int(match.flatten(1).all(1).sum()),
                )
            )
    report = dict(
        bank=file_hash(manifest),
        sha256=file_hash(model),
        corrections=file_hash(corrections),
        recovery_histories=len(recovered),
        distinct_gray=len(gray),
        distinct_rgb=len(colors),
        points=points,
    )
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(
        "Checked", len(points), "handoffs against", len(gray), "gray and", len(colors), "RGB views"
    )
