# Training the Hercules policies

Follow the [Windows setup](../README.md#watch-the-model) and run these commands from the repository root. The trainer uses the US v1.1 PlayStation disc in BizHawk’s Nymashock core. It can branch from its own emulator snapshots during training. Only gamepad inputs change play.

| Goal | Starting point |
| --- | --- |
| Find a route without demonstrations | [Start a new search](#run-unattended) |
| Train a CNN on an existing discovery | [Run the steps separately](#run-the-steps-separately) |
| Train a recurrent policy or try PPO | [Start with the campaign CNN](#train-a-recurrent-policy) |
| Fine-tune History and measure recovery through a visible clear | [Run the stage completion study](STAGE_RECOVERY.md#reproduce) |
| Train a world model and test planning on unfamiliar paths | [Run the route handoffs](WORLD_MODEL.md#reproduce) |
| Compare CPU and GPU inference across 43 starts, including interrupted inputs | [Run the DirectML checks](DIRECTML.md#reproduce) |
| Compare local variations on a route | [Build alternative demonstrations](#build-alternative-demonstrations) |
| Watch trained weights immediately | [Use the player](../README.md#watch-the-model) |

The [research notes](RESEARCH.md) explain what the experiments established. The [campaign audits](RESULTS.md) and [recovery report](ROBUSTNESS.md) contain the measurements.

## How training works

1. **Explore.** The trainer reads game state and images. It compares real emulator rollouts from the same parent. It measures health changes, pickups, changes in attackable objects, damage, movement and survival. The value of each proposed action is updated in a table indexed by the type and relative position of a nearby opponent. This allows reuse when an opponent approaches from another direction.
2. **Recover.** When progress stalls, the trainer tries alternative lanes, jump timing, sustained controls and changes in elevation. A local map stores outcomes of successful movements. The [updated search](../hercules/agent/recover.py) also tests whether an interaction at a distance lets the player pass the original obstruction when it returns. It can revisit an earlier, healthier state. While the screen scrolls, it compares survival over short horizons and can keep several survivors at once.
3. **Learn long interactions.** A second health bar supplies delayed feedback. The explorer tests combinations that preceded damage and tries mirrored approaches or different spacing. When rewards occurred at regular intervals in space, a regression estimates that spacing and predicts unvisited locations. These estimates come from the current exploration.
4. **Collect.** The collector can replay the agent's chosen branches continuously from BIOS. It verifies the observed state after every action and records the screen **before** the action. During development an optional prefix cache resumes collection using an earlier verified dataset, a matching training history and its snapshot. No evaluation command accepts a prefix or a saved game.
5. **Train.** Three successive 64 by 48 grayscale views form the input channels of a convolutional network. It learns a distribution over timed inputs by weighted cross-entropy with AdamW. If successful explorations disagree at an identical stack of views, both labels receive credit. The optional sampler uses one confidence threshold fitted to the gap between supported and unsupported logits. It never sees a branch identifier or a list of branch points.
6. **Export and test.** Export keeps network weights, the set of available controls and training metadata. It removes the image archive, example labels, recent actions and retrieval data. In fresh games the controller picks an action from the screen, including on score screens. The host rejects snapshot commands in this mode. Read-only game state goes to the evaluator for logging and verification.

The engine handles and input conventions are game-specific. The explorer favors moving right on foot and tests other directions when stalled. The deployed policies receive images. They have no list of stage solutions, coordinates, emulator snapshots or stored sequences of gameplay commands. The player’s stage counter and button display are readouts for the viewer.

## Run unattended

```powershell
uv run --frozen python -m hercules learn runs/new --workers 8 --rounds 500 --seed 17
```

The command continues across batches. It changes the exploration seed and revisits earlier choices when a batch makes little progress. After reaching the end it collects a full dataset, trains the controller and checks three fresh starts. It leaves exported weights in `runs/new/vision.pt` and reports in `runs/new/evaluation-*`. Check the audit to see whether a candidate passed.

**Budget for stalls.** The released explorations grew over multiple batches and revisions to the search. In [two bounded searches from empty directories](ROBUSTNESS.md#starting-without-demonstrations), seeds 37 and 79 both stalled in stage one. With the revised search, the saved seed-79 attempt advanced from 133 to 291 decisions. Neither search reached training. For a short first run, append `--batches 1 --rounds 100`.

To pause exploration at a search boundary, create `runs/new/stop`. Remove that file before resuming. To run a limited number of exploration batches, set `--batches`. Each round can include a multi-step search of its own. A round count is not a time limit. Keep working space for the training checkpoints.

## Run the steps separately

```powershell
uv run --frozen python -m hercules search runs/new --workers 8 --rounds 500
uv run --frozen python -m hercules collect runs/new runs/new.npz
uv run --frozen python -m hercules fit runs/training.pt runs/new.npz --epochs 60 --threads 5
uv run --frozen python -m hercules export runs/training.pt runs/vision.pt
uv run --frozen python -m hercules play --model runs/vision.pt --headless --folder runs/test
uv run --frozen python -m hercules audit runs/vision.pt runs/test runs/new.npz
```

Repeat `search` to continue exploring. Use `--revisit` to explore earlier choices at a stall. The collector can also take a particular checkpoint JSON as input. Fitting on an incomplete run yields a partial policy. The number of learned decisions is a playback budget. The game itself determines victory.

## Train a recurrent policy

Start with [campaign.pt](../checkpoints/campaign.pt) and a new output directory. The first command runs the baseline from power-on, checks its observations and actions against the [reference audit](../results/campaign.json) and creates a local practice archive. It takes a full game. The later commands expect unused output paths.

```powershell
$root = "runs/study"
uv run --frozen python -m hercules.experiments prepare "$root/ref"
uv run --frozen python -m hercules.experiments fit "$root/ref" "$root/history.pt"
uv run --frozen python -m hercules.experiments harvest "$root/ref" "$root/corrections.pt"
uv run --frozen python -m hercules.experiments fit "$root/ref" "$root/recovery.pt" --corrections "$root/corrections.pt"
uv run --frozen python -m hercules.experiments ppo "$root/ref" "$root/ppo.pt" --initial "$root/history.pt"
```

The [recurrent head](../hercules/agent/temporal.py) uses a gated recurrent unit (GRU) to adjust the CNN’s action scores. The CNN stays frozen. The GRU reads six earlier feature vectors, so the combined policy can use up to nine views. The player shows the latest three views that feed the CNN.

- `history.pt` learns from the original clean game. Export scales the adjustment to preserve all 3,244 clean predictions.
- `recovery.pt` trains a new GRU with extra examples from successful practice attempts. The published [harvest](../results/robustness/corrections.json) retained 191 examples from 18 sites.
- `ppo.pt` starts from `history.pt`. Proximal policy optimization (PPO) updates the GRU using rewards from fresh practice trials. The shipped run used [eight updates and 1,234 decisions](../results/robustness/ppo.json). The value network stays in training.

To verify one of the new policies, use its output path in both commands.

```powershell
uv run --frozen python -m hercules eval "$root/history.pt" "$root/history-forward"
uv run --frozen python -m hercules audit "$root/history.pt" "$root/history-forward"
```

The [experiment commands](ROBUSTNESS.md#reproduce) also compare all four policies on held-out controller errors, longer trials from power-on and two handoffs on the alternate route. The local recovery and handoff tests use snapshots. Only uninterrupted games can count as full campaign wins.

## Build alternative demonstrations

After `harvest`, build a training set from the local changes that restored the same main memory as the original play. Train a fresh CNN because splitting a changed input into individual presses changes the available actions.

```powershell
uv run --frozen python -m hercules.experiments diversify "$root/ref" "$root/matched.npz" --report "$root/corrections.json" --match-ram
uv run --frozen python -m hercules fit "$root/train-matched.pt" "$root/matched.npz" --seed 28 --epochs 60 --threads 4
uv run --frozen python -m hercules export "$root/train-matched.pt" "$root/matched.pt"
uv run --frozen python -m hercules eval "$root/matched.pt" "$root/matched-forward"
uv run --frozen python -m hercules audit "$root/matched.pt" "$root/matched-forward" "$root/matched.npz"
```

In the [published comparison](ROBUSTNESS.md#alternative-demonstrations), the stricter filter retained three changes and the CNN cleared all ten stages. Without `--match-ram`, the 18-change model cleared three stages. Both had zero training errors. Use `drift` to test for later visual changes under the original inputs. Run each variant in its own files.

## Training history of the two original models

The following paths describe the original experiments. The repository includes exported networks and compact audits. Raw observations, snapshots, input traces and training archives stay local. For a fresh checkout, use the commands above to generate a new dataset.

The two accepted histories live under `runs/wild17` and `runs/wild15`. They were generated using the gamepad through the emulator. The current training datasets are `runs/campaign.npz` and `runs/alternate.npz`. To independently recheck the histories without a snapshot cache, run

```powershell
uv run --frozen python -m hercules collect runs/wild17/save-006540.json runs/recheck-a.npz
uv run --frozen python -m hercules collect runs/wild15/save-007608.json runs/recheck-b.npz
```

To refit the two controllers from the existing verified examples, run

```powershell
uv run --frozen python -m hercules fit runs/refit.pt runs/campaign.npz --epochs 60 --threads 5 --seed 28
uv run --frozen python -m hercules export runs/refit.pt runs/refit-vision.pt
uv run --frozen python -m hercules fit runs/refit-both.pt runs/campaign.npz runs/alternate.npz --epochs 58 --threads 5 --seed 28
uv run --frozen python -m hercules export runs/refit-both.pt runs/refit-branches.pt
```

These local histories and datasets are only needed for training or comparison. A new fit may have different floating-point weights. Verify the new model in the emulator. See [evaluation and limits](RESULTS.md) for the end-card checks and comparison procedure.
