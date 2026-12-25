# Training and evaluation

The [player](../README.md) loads one checkpoint. Classic uses its CNN. Adaptive combines the same CNN scores with a recurrent correction. Each mode has its own DirectML graph and each game has its own visual history.

Run the commands in PowerShell at the repository root. Complete the [Windows setup](../README.md#play-on-windows) first. Choose a new output folder for each training or benchmark run. Only the practice folder is designed for reuse.

## Rebuild Adaptive

```powershell
uv run --frozen python -m hercules train runs/rebuild --reference runs/practice --workers 6
uv run --frozen python -m hercules benchmark runs/check --model runs/rebuild/adapt.pt --reference runs/practice
```

The first command rebuilds the recurrent part of [adapt.pt](../checkpoints/adapt.pt). It leaves the distributed file unchanged.

1. **Reproduce Classic.** From BIOS, run the CNN through the ending. Compare the observations and moves with the [audited campaign](../results/classic-cpu.json). Save local snapshots at separated practice and test positions. Reusing a practice folder requires compatible weights and exact clean predictions.
2. **Collect recoveries.** Disturb inputs only at training positions. The emulator checks the next eight decisions, including changes to the measured game state. Keep verified recoveries that rejoin the original path for the last three decisions. A training correction never comes from a held-out position.
3. **Train the GRU.** Initialize the recurrent head in memory with 40 epochs on clean play. Train for another 32 epochs on clean, shifted and recovered examples. Set a global correction scale that preserves the original clean actions. Save the frozen CNN, action vocabulary and GRU together as `runs/rebuild/adapt.pt`.

A correct training prediction does not establish that a stage can be finished. The second command tests the candidate in the emulator. The reference always supplies comparable starting positions, even when the evaluated file is a new candidate.

## Compare the modes

```powershell
uv run --frozen python -m hercules benchmark runs/full --reference runs/practice
```

Without `--reference`, each benchmark that needs snapshots creates its own local practice folder. Use `--mode classic` or `--mode adaptive` to select one mode. Omit it to compare both. For DirectML, put `--extra gpu` after `--frozen` and add `--gpu` after the benchmark arguments. CPU training and emulator execution are unchanged.

| Suite | What it tests |
| --- | --- |
| `all` (default) | Campaign, routes and primary stage disturbances |
| `campaign` | An uninterrupted game from BIOS for each selected mode |
| `routes` | 55 starts on nine alternative paths, including handoffs during button presses |
| `stages` | 29 clean controls and 87 input errors across all ten stages |
| `nearby` | Three controls and nine errors near the stage-one recovery site |
| `reverse` | 25 controls and 25 direction reversals at new positions |

The campaign host rejects all snapshot commands. The audit checks action durations, ten ordered **LEVEL COMPLETE** headings, the credits and **THE END**. Find each audit in `campaign/<mode>/audit.json`.

For the other suites, the evaluator restores a start once per attempt. If two modes make identical decisions during a disturbance test, they may share that continuation. Upon disagreement the other mode restarts at the original position with fresh history. A clear requires the correct stage and a visible heading before death, life loss, a stage exit, 750 decisions or 50,000 frames. Each suite writes `<suite>/<mode>/report.json` plus individual action logs and screenshots.

The [route fixture](../hercules/experiments/routes.json) contains only the historical donor inputs after each split, start descriptions and verification hashes. The evaluator replays these paths to their original visible clears and checks each handoff against its recorded state and nine views. The policy receives only those views. All actions after the handoff are new predictions. Neither training nor ordinary play reads the route fixture.

To repeat selected tests directly from BIOS with restores disabled, use a start name or a zero-based disturbance site.

```powershell
uv run --frozen python -m hercules benchmark runs/handoff --suite routes --boot-point release-016 --reference runs/practice
uv run --frozen python -m hercules benchmark runs/fault --suite stages --boot-step 270 --reference runs/practice
```

## Explore from scratch

```powershell
uv run --frozen python -m hercules learn runs/new --workers 8 --rounds 500 --seed 17
```

The explorer tries moves in parallel from the same game state. It reads telemetry to score survival, movement, damage and pickups. Stalls trigger retries and rewinds. Decisions, snapshots and training data stay in the run folder. A fresh search can stall in stage one. For a short experiment add `--batches 1 --rounds 100`. To pause at a batch boundary, create `runs/new/stop`. Remove that file and repeat the command to resume.

After finding the ending, the learner replays the successful branch from BIOS. It trains the CNN on the views immediately preceding each move, then checks three clean games by default. The verified CNN feeds the same Adaptive training procedure above. The learner tests Adaptive in fresh games and writes the combined model under `training-<timestamp>/attempt-<n>/adaptive/adapt.pt`.

For an existing successful exploration, run the individual steps as needed.

```powershell
uv run --frozen python -m hercules collect runs/new runs/verified.npz
uv run --frozen python -m hercules fit runs/classic.pt runs/verified.npz
uv run --frozen python -m hercules eval runs/classic.pt runs/base-check
uv run --frozen python -m hercules audit runs/classic.pt runs/base-check runs/verified.npz
uv run --frozen python -m hercules train runs/custom --model runs/classic.pt --audit runs/base-check/audit.json
```

The intermediate Classic file is CPU or GPU playable on its own. The final checkpoint supports both modes. Use the original Classic reference for the published route comparison. A different clean trajectory requires its own verified practice positions.
