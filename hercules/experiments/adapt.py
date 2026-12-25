"""Train Adaptive mode from a verified Classic campaign and disturbed practice views."""

from pathlib import Path

import torch
from torch.nn import functional as F

from ..agent.dataset import file_hash
from ..agent.temporal import HISTORY
from .learning import correction_examples, pretrain, save
from .recovery import harvest
from .reference import reference

SHIFTS = tuple((dx, 0) for dx in (-6, -3, -1, 1, 3, 6)) + ((0, -2), (0, 2))


def translate(pixels, dx, dy):
    """Translate without wrapping pixels from the opposite edge."""
    y = (torch.arange(pixels.size(-2)) - dy).clamp(0, pixels.size(-2) - 1)
    x = (torch.arange(pixels.size(-1)) - dx).clamp(0, pixels.size(-1) - 1)
    return pixels.index_select(-2, y).index_select(-1, x)


@torch.no_grad()
def feature_bank(ref):
    # A view occurs in three consecutive CNN inputs. Change each copy from
    # the same boundary onwards, including partially shifted input stacks.
    bank = []
    for dx, dy in SHIFTS:
        altered = ref.pixels.clone()
        features = [ref.clean.context[:, -1]]
        for channel in range(3):
            altered[:, channel] = translate(ref.pixels[:, channel], dx, dy)
            features.append(torch.cat([ref.network(x)[0] for x in altered.split(128)]))
        bank.append(torch.stack(features))
    return torch.stack(bank)


def shifted_contexts(bank, ids, shift, length):
    """For each decision, shift the last 'length' views by a single offset."""
    age = torch.arange(HISTORY, -1, -1)
    index = (ids[:, None] - age).clamp_min(0)
    channels = (length[:, None] - age).clamp(0, 3)
    return bank[shift[:, None], channels, index]


def adapt(ref, corrections, output, *, epochs=32, seed=421, threads=3, warmup=40):
    """Preserve clean actions while combining synthetic shifts and real recoveries."""
    if min(epochs, threads, warmup) < 1:
        raise ValueError("Expected positive epochs and threads")
    extra = correction_examples(ref, corrections)
    if not len(extra.labels):
        raise ValueError("Expected verified recovery examples")
    torch.set_num_threads(threads)
    head = pretrain(ref, epochs=warmup)
    torch.manual_seed(seed)
    bank = feature_bank(ref)
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    for epoch in range(epochs):
        for ids in torch.randperm(len(ref.labels)).split(96):
            sample = torch.randint(len(extra.labels), (len(ids) // 3,))
            shift = torch.randint(len(bank), ids.shape)
            length = torch.randint(1, HISTORY, ids.shape)
            shifted = shifted_contexts(bank, ids, shift, length)
            x = torch.cat((ref.clean.context[ids], shifted, extra.context[sample]))
            labels = torch.cat((ref.labels[ids], ref.labels[ids], extra.labels[sample]))
            # Anchor both the standalone memory and its combination with vision.
            delta = head(x[:, :-1])
            scores = ref.network.classify(x[:, -1]) + delta
            loss = F.cross_entropy(scores, labels) + F.cross_entropy(delta, labels)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            optimizer.step()
        schedule.step()
        if (epoch + 1) % 4 == 0:
            print("Adapted", epoch + 1, "of", epochs, flush=True)
    return save(
        ref,
        head.eval(),
        output,
        method="shift-augmentation",
        seed=seed,
        epochs=epochs,
        warmup_epochs=warmup,
        corrections=file_hash(Path(corrections)),
        correction_examples=len(extra.labels),
    )


def train(folder, model, audit, workers, practice=None):
    """Rebuild the head without depending on any retired checkpoints."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    ref = reference(practice or folder / "reference", model, audit)
    corrections = folder / "corrections.pt"
    harvest(ref, corrections, workers)
    output = folder / "adapt.pt"
    adapt(ref, corrections, output)
    return output
