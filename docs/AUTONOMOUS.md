# Training from power-on

The [campaign learner](../hercules/agent) plays the US v1.1 PlayStation disc in BizHawk's Nymashock core. See the [setup instructions](../README.md) and [research notes](AUTONOMOUS_RESEARCH.md). It starts a new game at the title screen. Training can branch from its own emulator snapshots. The gamepad is the only way the agent changes gameplay.

## What learns

1. **Explore.** The trainer reads game state and images. It compares real emulator rollouts from the same parent. It measures health changes, pickups, changes in attackable objects, damage, movement and survival. The value of each proposed action is updated in a table indexed by the type and relative position of a nearby opponent. This allows reuse when an opponent approaches from another direction.
2. **Recover.** When progress stalls, the trainer tries alternative lanes, jump timing, sustained controls and changes in elevation. A local map stores outcomes of successful movements. The trainer can return to a less damaged ancestor and explore a different approach. While the screen scrolls it compares survival over short horizons, refines input timing after failures and can keep several survivors at once.
3. **Learn long interactions.** A second health bar supplies delayed feedback. The explorer tests combinations that preceded damage and tries mirrored approaches or different spacing. When rewards occurred at regular intervals in space, a regression estimates that spacing and predicts unvisited locations. These estimates come from the current exploration.
4. **Collect.** The collector can replay the agent's chosen branches continuously from BIOS. It verifies the observed state after every action and records the screen **before** the action. During development an optional prefix cache resumes collection using an earlier verified dataset, a matching training history and its snapshot. No evaluation command accepts a prefix or a saved game.
5. **Train.** Three successive 64 by 48 grayscale views form the input channels of a convolutional network. It learns a distribution over timed inputs by weighted cross-entropy with AdamW. If successful explorations disagree at an identical stack of views, both labels receive credit. The optional sampler uses one confidence threshold fitted to the gap between supported and unsupported logits. It never sees a branch identifier or a list of branch points.
6. **Export and test.** Export keeps network weights, the set of available controls and training metadata. It removes the image archive, example labels, recent actions and retrieval data. In fresh games the controller picks an action from the screen, including on score screens. The host rejects snapshot commands in this mode. Read-only game state goes to the evaluator for logging and verification.

The engine handles and input conventions are game-specific. The explorer has a bias toward moving right on foot. It tests actions in other directions when stalled. There is no table of level solutions, enemy-specific strategy or stored sequence of gameplay commands in either deployed policy.

## Run unattended

```powershell
uv run --frozen python -m hercules learn runs/new --workers 8 --rounds 500 --seed 17
```

The command continues across batches. It changes the exploration seed and revisits earlier choices when a batch makes little progress. After reaching the end it collects a full dataset, trains the controller and checks three independent fresh starts. It leaves the resulting weights in `runs/new/vision.pt` and reports in `runs/new/evaluation-*`. The supplied models were developed incrementally with multiple search batches and restarts as the search methods improved. A new search can take a different path, stall or take much longer. The unattended command has been tested for short startup and resume batches. Its total success rate across new training seeds is unknown.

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

## Training history of the released models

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
