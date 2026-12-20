# Can the policy recover from a mistake?

The [baseline](RESULTS.md) reproduced its own successful play exactly. This experiment changes a controller input and lets the agent respond to the new screen. It separates recovery from clean play and from discovering a solution in a new training run.

## Protocol

1. Run the campaign CNN from power-on. Take practice snapshots at randomly selected decisions within each stage. Verify the full observation and action digest against the original campaign audit before using the archive.
2. Divide each stage into disjoint windows. Reserve every third window, starting at the second, for testing. Use the first eligible active input at or after each sampled point. Skip a window if none fits. The training sites get three- or nine-frame changes. All test sites get six-frame changes. Every site gets all three types of fault.
3. **Delay** inserts neutral frames before the move and trims its end. **Release** clears the end of the last press. **Wrong direction** replaces the first few frames with a horizontal input against the intended direction, or right when there is no horizontal input. All three preserve the total time of the affected move.
4. Resume each snapshot with the same clean visual history. The injected action is fixed across policies. Let the model choose the next eight moves from pixels. A life loss, zero health or a command longer than 300 frames ends the trial. Long waits are reported separately. Clean controls use the same snapshots without injecting a fault.
5. Count a **visible change** when the first 64 × 48 view after the fault differs from the reference. Count a **recovery** only among those changed trials. At each of the last three decisions, the image and measured level, phase, mode, scene, position, health, lives and inventory must match the clean game. A different successful route can fail this strict test. Matching these observations does not guarantee identical hidden emulator state.

The clean images for all stages are available during imitation learning. The holdout is the **location of the disturbance** and its duration. The protocol does not hold out whole levels. Snapshot trials measure local recovery. Only the [campaign evaluator](../hercules/agent/evaluate.py) and [auditor](../hercules/agent/audit.py) can establish a full-game win.

## Models and supervision

- **CNN** is the frozen default network with 492 timed actions.
- **History** keeps that CNN and adds a 160-unit gated recurrent unit (GRU). It reads the preceding six visual feature vectors and predicts a correction to the current action scores. Its inputs cover up to nine decision boundaries. A single global multiplier limits the correction to preserve every clean prediction. It receives no step index, stage ID or reward.
- **Recovery** retrains the same GRU with additional examples. At training sites the [search](../hercules/experiments/recovery.py) tests the agent's own earlier successful controls, then tries an alternative move proposed by the CNN with a preference for comparable duration. It keeps new examples only if the game visibly returns to the reference. The proposals are for training only.
- **PPO** fine-tunes the History model with new emulator trials on training sites. It uses [clipped policy updates](https://arxiv.org/abs/1707.06347) and [generalized advantage estimation](https://arxiv.org/abs/1506.02438). Each step rewards screen similarity and agreement with measured state, with penalties for lost health or a different phase of play. Death or a long wait ends the episode with a penalty. Updates include a clean imitation loss. The critic stays in training.

## Reproduce

Follow the [Windows setup](../README.md#watch-the-model). Use a fresh output directory. The study runs on the local game and creates a practice archive under `runs/`. None of the following commands modifies the released checkpoints.

```powershell
$root = "runs/study"
uv run --frozen python -m hercules.experiments prepare "$root/ref"
uv run --frozen python -m hercules.experiments fit "$root/ref" "$root/history.pt"
uv run --frozen python -m hercules.experiments harvest "$root/ref" "$root/corrections.pt"
uv run --frozen python -m hercules.experiments fit "$root/ref" "$root/recovery.pt" --corrections "$root/corrections.pt"
uv run --frozen python -m hercules.experiments ppo "$root/ref" "$root/ppo.pt" --initial "$root/history.pt"
$models = @("checkpoints/campaign.pt", "$root/history.pt", "$root/recovery.pt", "$root/ppo.pt")
uv run --frozen python -m hercules.experiments benchmark "$root/ref" "$root/paired.json" @models
uv run --frozen python -m hercules.experiments stress "$root/ref" "$root/power-on.json" @models
uv run --frozen python -m hercules eval "$root/history.pt" "$root/full"
uv run --frozen python -m hercules audit "$root/history.pt" "$root/full"
```

The longer `stress` test boots a fresh forward-only console per trial. The policy chooses every move, including the one modified at the first held-out site. The pre-fault views and decisions must match. Each trial then continues for up to 64 decisions. A clean control runs alongside the three faults.

## Starting without demonstrations

For a separate test, give each search its own empty directory and random seed. These are bounded attempts. Search rounds can include many emulator rollouts, so the actual amount of work varies. A pause in stage one is an incomplete search. A new model must still pass uninterrupted evaluation.

```powershell
uv run --frozen python -m hercules learn runs/cold-37 --seed 37 --workers 6 --batches 3 --rounds 450
uv run --frozen python -m hercules learn runs/cold-79 --seed 79 --workers 6 --batches 3 --rounds 450
```
