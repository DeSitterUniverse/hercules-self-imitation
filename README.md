# Hercules

One [2.45 MB checkpoint](checkpoints/adapt.pt) plays all ten stages of *Disney’s Hercules* for PlayStation. Both modes choose timed gamepad commands from grayscale images. **Classic** is the default. **Adaptive** also uses recent visual history to recover from mistakes.

![Classic mode in the Windows player during stage three, showing the active buttons and recent views](docs/media/player.png)

| Mode | Active parameters | Visual input | Unfamiliar starts cleared |
| --- | ---: | --- | ---: |
| Classic | 386,820 | Three 64 × 48 views | 25/55 |
| Adaptive | 605,552 | The same CNN with a GRU spanning nine views | 28/55 |

The 55 test starts share nine paths across four stages. Both modes reproduce the same clean campaign. [Results and limitations](docs/RESULTS.md) cover stage completion, recovery and earlier experiments.

## Play on Windows

Use Windows x64, [uv](https://docs.astral.sh/uv/), Python 3.13 and [BizHawk 2.11.1](https://github.com/TASEmulators/BizHawk/releases/tag/2.11.1). Supply your own single-track US v1.1 disc image and US `scph5501.bin` firmware. The [verifier](hercules/verify.py) checks both files. The emulator host builds on first use with the Windows .NET Framework compiler.

```powershell
git clone https://github.com/DeSitterUniverse/hercules-self-imitation.git
cd hercules-self-imitation
Copy-Item .env.example .env
```

Set the paths in [`.env`](.env.example) to your local files. Run these commands from the repository root.

```powershell
uv sync --frozen
uv run --frozen python -m hercules play
```

The host starts a new game from BIOS. The network takes over at the playable opening. A normal game lasts about 62 minutes. The window is silent.

| Goal | PowerShell command |
| --- | --- |
| Watch Adaptive at 4× | `uv run --frozen python -m hercules play --mode adaptive --speed 4` |
| Run Classic without a window | `uv run --frozen python -m hercules play --headless --folder runs/demo` |
| Check the saved stage and ending screens | `uv run --frozen python -m hercules audit checkpoints/adapt.pt runs/demo` |
| Use DirectML | `uv run --frozen --extra gpu python -m hercules play --mode adaptive --gpu` |

For Classic on the GPU, omit `--mode adaptive`. DirectML runs the neural network on adapter 0 with CPU fallback disabled. Emulation, preprocessing and training run on CPU.

| Control | Action |
| --- | --- |
| Space / Right arrow | Pause or resume / finish one move and pause |
| 1, 2, 4 | Set playback speed |
| I / S | Toggle the input panel / save a screenshot |
| F, F11 or double click | Toggle full screen |
| Esc / Q | Leave full screen or close / quit |

## Train and evaluate

[Training and evaluation](docs/TRAINING.md) explains how to explore from scratch, rebuild the recurrent head and compare both modes on identical starts. For the full comparison, choose an unused output directory.

```powershell
uv run --frozen python -m hercules benchmark runs/comparison --workers 6
```

The campaign test disables restores. Separate route and disturbance tests use local snapshots to put both modes in the same situation. After a handoff the network receives images only. A stage counts when the emulator displays **LEVEL COMPLETE**.

## Development checks

```powershell
uv run --frozen ruff check hercules tests
uv run --frozen ruff format --check hercules tests
uv run --frozen pytest -q
uv run --frozen --extra gpu pytest -q -m live
```

The default tests run without the game. Live checks use your configured emulator and optionally DirectML. Keep firmware, game files, practice snapshots and training data local.
