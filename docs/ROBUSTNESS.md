# Can the policy recover from a mistake?

The [baseline](RESULTS.md) reproduced its own successful play exactly. This experiment changes one controller input and lets the agent respond to the new screen. A short visual memory helped in three cases. Most errors still took the model off its familiar path.

The [stage completion study](STAGE_RECOVERY.md) follows these disturbances all the way to a visible clear, death or a time limit. It also tests pure horizontal reversals at new locations.

## Results

The four policies faced the same 87 errors across ten stages. **52 changed the next image.** For those 52 cases, recovery required the agent to match the clean screen and measured game state on the last three of its next eight decisions.

| Policy | All recoveries | Delay | Early release | Wrong direction | Survived all eight decisions¹ |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Campaign CNN](../checkpoints/campaign.pt) | 13/52 (25.0%) | 7/22 | 3/6 | 3/24 | 83/87 |
| [History GRU](../checkpoints/history.pt) | **16/52 (30.8%)** | 7/22 | 3/6 | **6/24** | 84/87 |
| [GRU with recovery examples](../checkpoints/recovery.pt) | 16/52 (30.8%) | 7/22 | 3/6 | 6/24 | 84/87 |
| [GRU with PPO](../checkpoints/ppo.pt) | 16/52 (30.8%) | 7/22 | 3/6 | 6/24 | 84/87 |

¹ Survival includes every injected input, even when the screen stayed the same. Another eight cases first changed a later image, and each policy recovered on two of those. The remaining 27 never changed a measured view. The CNN passed all 86 clean controls.

The [paired trial records](../results/robustness/paired.json) show the same three extra recoveries for each recurrent model, in stages 1, 3 and 6. No baseline recovery disappeared. The 87 cases share 29 starting points in one deterministic game. The difference is small and concentrated in one error type.

### What happens over a longer stretch?

![Three simultaneous stage-one runs showing a clean game and two responses to a six-frame directional error](media/recovery.gif)

*The runs share the same clock. After the fault each block compares one decision with the corresponding clean decision. A checkmark indicates a match and a cross indicates a difference. The two models can choose moves of different lengths. The animation shows the first eight decisions at 2× speed.*

In a [second test](../results/robustness/power-on.json), each trial ran directly from BIOS. We injected an error on decision 96, the earliest held-out site, then watched up to 64 more decisions. Every model matched all 64 in the clean control and after early release.

- **Wrong direction.** All four survived. The CNN matched 32 of 64 states and finished off the reference path. Each recurrent model matched 63 of 64 and finished aligned.
- **Delay.** The CNN, History and Recovery policies died after 61, 51 and 38 decisions respectively. PPO lasted all 64 with 26 health, matching zero reference states. This single trial shows why survival and exact recovery are separate measurements.

These short tests end well before the first stage clear.

### Could the models take over on the other route?

The [two-path policy](../checkpoints/branches.pt) had already shown it could play two versions of stage nine. We let it choose the second path with seed 1. The [test](../hercules/experiments/transfer.py) automatically located the first different controller command and the first phase absent from the original path. At each point we gave every model the same saved position and preceding eight images. After the handoff each model chose its highest-scoring action. The test stopped at a life loss, zero health, a visible stage clear, 320 decisions or 24,000 frames.

| When the new player took over | Campaign | History | Recovery | PPO | Two-path control |
| --- | ---: | ---: | ---: | ---: | ---: |
| After the first different input, 103 health | 1 move | 1 move | 1 move | 1 move | Cleared in 262 |
| At the first unfamiliar phase, 13 health | 6 moves | 4 moves | 5 moves | 6 moves | Cleared in 229 |

For the first four columns the number is the count of moves through the first loss. In the [ten handoffs](../results/robustness/transfer.json), only the model trained on both routes cleared the stage. It reached the same score screen at frame 210,382 both times. The other policies had seen the original route during training. They failed even when they took over just one decision after the paths split.

### Clean campaigns from power-on

Each new recurrent policy also played one uninterrupted game without an injected error. All three reached ten visible **LEVEL COMPLETE** headings, **CREDITS** and **THE END**, finishing with nine lives and 124 health. The [History](../results/robustness/history-forward.json), [Recovery](../results/robustness/recovery-forward.json) and [PPO](../results/robustness/ppo-forward.json) audits all report 3,244 decisions over 224,363 frames. Each observation and action matched the same successful exploration in training.

## Protocol

1. Run the campaign CNN from power-on. Take practice snapshots at randomly selected decisions within each stage. Verify the full observation and action digest against the original campaign audit before using the archive.
2. Divide each stage into disjoint windows. Reserve every third window, starting at the second, for testing. Use the first eligible active input at or after each sampled point. Skip a window if none fits. The training sites get three- or nine-frame changes. All test sites get six-frame changes. Every site gets all three types of fault.
3. **Delay** inserts neutral frames before the move and trims its end. **Release** clears the end of the last press. **Wrong direction** replaces the entire button mask for the first few frames with a horizontal input against the intended direction, or right when there is no horizontal input. It can also cancel a jump or attack. All three preserve the total time of the affected move.
4. Resume each snapshot with the same clean visual history. The injected action is fixed across policies. Let the model choose the next eight moves from pixels. A life loss, zero health or a command longer than 300 frames ends the trial. Long waits are reported separately. Clean controls use the same snapshots without injecting a fault.
5. Count a **visible change** when the first 64 × 48 view after the fault differs from the reference. Count a **recovery** only among those changed trials. At each of the last three decisions, the image and measured level, phase, mode, scene, position, health, lives and inventory must match the clean game. The field `matching_views` in these reports counts matches of both the image and those fields. A different successful route can fail this strict test. Matching these observations does not guarantee identical hidden emulator state.

The clean images for all stages are available during imitation learning. The holdout is the **location of the disturbance** and its duration. The protocol does not hold out whole levels. Snapshot trials measure local recovery. Only the [campaign evaluator](../hercules/agent/evaluate.py) and [auditor](../hercules/agent/audit.py) can establish a full-game win.

## Models and supervision

- **CNN** is the frozen default network with 492 timed actions.
- **History** keeps that CNN and adds a 160-unit gated recurrent unit (GRU). It reads the preceding six visual feature vectors and predicts a correction to the current action scores. Its inputs cover up to nine decision boundaries. A single global multiplier limits the correction to preserve every clean prediction. It receives no step index, stage ID or reward.
- **Recovery** retrains the same GRU with additional examples. At training sites the [search](../hercules/experiments/recovery.py) tests the agent's own earlier successful controls, then tries an alternative move proposed by the CNN with a preference for comparable duration. It keeps new examples only if the game visibly returns to the reference. The proposals are for training only.
- **PPO** fine-tunes the History model with new emulator trials on training sites. It uses [clipped policy updates](https://arxiv.org/abs/1707.06347) and [generalized advantage estimation](https://arxiv.org/abs/1506.02438). Each step rewards screen similarity and agreement with measured state. Lost health and differences in level or mode incur penalties. A phase difference removes the exact-match bonus. Death or a long wait ends the episode with a penalty. Updates include a clean imitation loss. The critic stays in training.

The [recovery search](../results/robustness/corrections.json) tried 258 continuations on 171 training cases at 57 sites. It retained 191 new examples from 25 recoveries at 18 sites. In every retained case, the original follow-up moves worked from a changed visual history. The search found no successful new first response that added examples. The [PPO training log](../results/robustness/ppo.json) covers 1,234 sampled decisions over eight updates, each with 20 short trials. Both experiments preserved every clean action.

## Alternative demonstrations

Can the CNN learn a different set of moves at many places in the same game? The [dataset builder](../hercules/experiments/diversify.py) chose one variation at each of the 18 training sites. It re-ran each one and required the last three full-color observations and measured game states to agree with the reference. It recorded each new button press as a separate visual decision, then combined the segments with the unchanged portions of the game.

The [composition manifest](../results/robustness/variation.json) spans stages 2 through 9. A new CNN trained from random weights on 3,267 decisions and 512 timed actions. This is a test of combining local changes on an existing route. It reuses the original exploration. These examples were never supplied to the three recurrent policies.

The [18-change model](../checkpoints/variation.pt) classified every training example correctly. In its [uninterrupted game](../results/robustness/variation-forward.json), it cleared three stages and lost six lives in stage four. The failed model is included so the experiment can be repeated.

**Why the local check can miss a difference.** We replayed the original controls from each practice snapshot and compared all 2 MiB of main memory with the state after the altered inputs. At 15 of the 18 sites at least one byte differed, even though the final three views and measured fields agreed. A byte difference need not change future gameplay. Exact agreement can also miss differences elsewhere in the emulator.

We then [tested each change on its own](../results/robustness/drift.json). With the original inputs held fixed, four of the 18 changes produced a different grayscale view again between decisions 9 and 96. One stage-four change resurfaced 23 decisions later. All four had failed the memory check. Eleven others failed it without affecting the observed views over that interval.

The [stricter dataset](../results/robustness/matched.json) kept only the three cases with identical main memory. The [new CNN](../checkpoints/matched.pt) learned 3,247 decisions and 497 timed actions. Only the dataset builder reads memory for this check. Each deployed CNN still receives three grayscale images.

| Training set | Training errors | Stages cleared from power-on | Full games won |
| --- | ---: | ---: | ---: |
| [18 local changes](../results/robustness/variation-forward.json) | 0 / 3,267 | 3 | 0/1 |
| [3 changes with identical main memory](../results/robustness/matched-forward.json) | 0 / 3,247 | 10 | 1/1 |

The second CNN finished with nine lives and 124 health. It changed the controller input on 21 frames across stages 6, 8 and 9 and reached the same ten clear screens at the original times. Every view and action matched its own composed dataset. This shows that the three small changes worked together on a familiar route. With fewer changes as well as stricter filtering, this comparison cannot isolate the effect of the memory check.

## Reproduce

Follow the [Windows setup](../README.md#watch-the-model). The [training guide](TRAINING.md) covers the individual steps. The [research notes](RESEARCH.md) explain how to interpret these tests. To check the released recurrent models from power-on, use a fresh directory for each. These commands need no training archive.

```powershell
foreach ($name in "history", "recovery", "ppo") {
    uv run --frozen python -m hercules eval "checkpoints/$name.pt" "runs/verify-$name"
    uv run --frozen python -m hercules audit "checkpoints/$name.pt" "runs/verify-$name"
}
```

To train the models and measure recovery, use a new directory under `runs/`. The practice archive includes emulator snapshots and stays local. The default seeds are fixed. Model hashes can differ between training environments. The original audit files include a comparison against the private campaign dataset. The commands above verify the new games without requiring that dataset.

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
uv run --frozen python -m hercules.experiments transfer "$root/ref" "$root/transfer.json" @models checkpoints/branches.pt
```

To test the published weights directly, run `prepare`, set `$models` to the four checkpoint paths in the results table, then run `benchmark`, `stress` and `transfer`. Only `stress` boots a fresh console for each disturbance and rejects divergence before the fault.

Train and verify the two alternative demonstrations after `harvest`. They use different action vocabularies and are evaluated separately.

```powershell
uv run --frozen python -m hercules.experiments diversify "$root/ref" "$root/variation.npz" --report "$root/corrections.json"
uv run --frozen python -m hercules.experiments diversify "$root/ref" "$root/matched.npz" --report "$root/corrections.json" --match-ram
uv run --frozen python -m hercules.experiments drift "$root/ref" "$root/drift.json" --report "$root/corrections.json"
foreach ($name in "variation", "matched") {
    uv run --frozen python -m hercules fit "$root/train-$name.pt" "$root/$name.npz" --seed 28 --epochs 60 --threads 4
    uv run --frozen python -m hercules export "$root/train-$name.pt" "$root/$name.pt"
    uv run --frozen python -m hercules eval "$root/$name.pt" "$root/$name-forward"
    uv run --frozen python -m hercules audit "$root/$name.pt" "$root/$name-forward" "$root/$name.npz"
}
```

## Starting without demonstrations

Two [bounded searches](../results/robustness/cold-starts.json) on [the baseline revision](https://github.com/DeSitterUniverse/hercules-self-imitation/tree/4262ab21fe2298275f10a86abf5e0baaa1450a3c) started with empty directories. Both paused in stage one, with 913,826 and 757,458 recorded search frames respectively. Neither reached policy training. The released wins do not establish how often an unattended run can discover the entire campaign.

Each command gives the explorer three batches. A search round can include several emulator trials, and the explorer can stop a batch early at an obstacle.

```powershell
uv run --frozen python -m hercules learn runs/cold-37 --seed 37 --workers 6 --batches 3 --rounds 450
uv run --frozen python -m hercules learn runs/cold-79 --seed 79 --workers 6 --batches 3 --rounds 450
```

### Did changing the search help?

The baseline could discard an interaction because its benefit was still invisible at the end of the move. The updated [recovery search](../hercules/agent/recover.py) lets the player return to the obstruction and tests whether it can now get past it. The search also tries four different follow-up patterns for each of eleven interventions, within its retry budget. Neither change depends on a specific stage or position.

We retested the same two stalled snapshots during development. With seed 79, the interaction test passed the obstacle in two search rounds. The resumed search extended the saved path from 133 to 291 decisions with all three lives. Seed 37 still stalled after 108 retry rounds. Both tests reuse known trouble spots. A fair estimate of how often a new search succeeds would require fresh runs.

To repeat the continuation, switch back to this branch after the baseline runs. Copy the archive to keep the original for comparison.

```powershell
Copy-Item -LiteralPath runs/cold-79 -Destination runs/resumed-79 -Recurse
uv run --frozen python -m hercules search runs/resumed-79 --workers 6 --seed 79 --rounds 120 --revisit
```
