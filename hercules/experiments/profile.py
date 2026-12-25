"""Check DirectML placement, CPU agreement at handoffs and policy-only latency."""

import json
from collections import Counter
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

from ..agent.dataset import file_hash
from ..agent.gpu import DirectML
from ..agent.policy import Controller
from .routes import check_bank


def handoffs(ref, bank):
    path = bank / "manifest.json"
    data = json.loads(path.read_text())
    check_bank(data, ref)
    points = []
    for route in data["routes"]:
        for p in route["points"]:
            source = bank / (p["name"] + ".npz")
            if file_hash(source) != p["sha256"]:
                raise ValueError("Changed handoff archive")
            with np.load(source, allow_pickle=False) as archive:
                points.append((p["name"], archive["images"]))
    return file_hash(path), points


def parity(model, session, points):
    rows = []
    for name, images in points:
        cpu, device = Controller(model), Controller(model)
        # Each new controller owns its own history. Attach the same profiled
        # session so the timings below can use a separate unprofiled session.
        device.session = session
        for image in images[:-1]:
            cpu.observe(image)
            device.observe(image)
        cpu.choose(images[-1])
        device.choose(images[-1])
        rows.append(dict(name=name, cpu=cpu.hist.recent[0], gpu=device.hist.recent[0]))
    return rows


def measure(model, images, gpu):
    def run(batch):
        policy = Controller(model, gpu=gpu)
        labels = []
        start = perf_counter()
        for im in batch:
            policy.choose(im)
            labels.append(policy.hist.recent[0])
        return round((perf_counter() - start) * 1000, 3), labels

    run(images[:32])
    samples, labels = zip(*(run(images) for _ in range(3)), strict=True)
    if any(row != labels[0] for row in labels[1:]):
        raise ValueError("Repeated inference gave different moves")
    return dict(elapsed_ms=samples, median_ms=round(median(samples) / len(images), 3)), labels[0]


def profile(ref, models, banks, output):
    if len({m.name.casefold() for m in models}) != len(models):
        raise ValueError("Use distinct model names")
    suites = [handoffs(ref, bank) for bank in banks]
    images = ref.images[:512]
    results = []
    for model in models:
        fingerprint = file_hash(model)
        with TemporaryDirectory() as folder:
            session = DirectML(Controller(model), profile=Path(folder) / "placement")
            checks = [
                dict(bank=bank, points=parity(model, session, points)) for bank, points in suites
            ]
            profile_file = Path(session.session.end_profiling())
            events = json.loads(profile_file.read_text())
            nodes = Counter(e["args"]["provider"] for e in events if e["cat"] == "Node")
            if set(nodes) != {"DmlExecutionProvider"}:
                raise ValueError("Unexpected DirectML profile")
        cpu, host = measure(model, images, False)
        gpu, device = measure(model, images, True)
        if file_hash(model) != fingerprint:
            raise ValueError("Model changed during measurement")
        result = dict(
            model=model.name,
            sha256=fingerprint,
            backend=session.info,
            nodes=nodes,
            handoffs=checks,
            cpu=cpu,
            gpu=gpu,
            clean_agreement=sum(x == y for x, y in zip(host, device, strict=True)),
        )
        results.append(result)
        print(model.name, "CPU", cpu["median_ms"], "ms, GPU", gpu["median_ms"], "ms", flush=True)
    output.write_text(
        json.dumps(
            dict(
                reference=ref.meta["trace"],
                torch=torch.__version__,
                threads=torch.get_num_threads(),
                warmup=32,
                decisions=len(images),
                results=results,
            ),
            indent=2,
        )
        + "\n"
    )
