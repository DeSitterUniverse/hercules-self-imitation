# Hercules — A self-taught PlayStation agent

![Python 3.13](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white) ![PyTorch 2.x](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white) ![Windows x64](https://img.shields.io/badge/Windows-x64-0078D4) [![Checkpoint size 2.45 MB](https://img.shields.io/badge/Checkpoint-2.45_MB-26775B)](checkpoints/adapt.pt)

In [four verified runs](docs/RESULTS.md#full-campaign) from power-on, this agent cleared **all ten stages of *Disney’s Hercules* without losing a life**. It learned by imitating its own successful moves, without human demonstrations. During play, it chooses moves from pixels alone.

![The agent plays all ten stages of Hercules, with its gamepad inputs and grayscale views alongside the action](https://raw.githubusercontent.com/DeSitterUniverse/hercules-self-imitation/7aca162a6bb453ab75888f188db82c548eef8896/docs/media/policy.gif)

*Highlights from all ten stages of one uninterrupted game, shown at 2× speed. Orange buttons show what the agent presses.*

[Play on Windows](#play-on-windows) · [View a still](docs/media/player.png) · [Results and limitations](docs/RESULTS.md)

## How it learned

1. [**Explore.**](hercules/agent/search.py) The agent tries different moves from the same emulator snapshot and uses game state to score progress, damage and survival.
2. [**Imitate.**](hercules/agent/policy.py) The agent pairs images from a successful run with the moves that followed. A convolutional neural network (CNN) learns to choose among 492 timed gamepad commands.
3. [**Recover.**](hercules/experiments/adapt.py) A gated recurrent unit (GRU) learns to adjust the CNN’s scores using shifted images and examples of successful recoveries after input errors.

## Classic and Adaptive

Both modes share [one checkpoint](checkpoints/adapt.pt). **Classic** runs by default and uses the CNN scores directly. **Adaptive** adjusts those scores using [visual memory](hercules/agent/temporal.py) from the previous six decisions to help [recover from mistakes](docs/RESULTS.md#recovery-near-a-known-mistake).

```mermaid
flowchart LR
    accTitle: How Hercules chooses a move
    accDescr: The CNN scores 492 moves from three grayscale views. Classic uses those scores directly. Adaptive adds a correction from earlier views. Both play the highest-scoring move.
    view("<b>Screen</b><br/>3 grayscale<br/>64 × 48 views"):::shared --> cnn("<b>Shared CNN</b><br/>Score 492<br/>timed moves"):::shared
    cnn --> classic("<b>Classic</b><br/>CNN scores<br/>from 3 views"):::classic
    cnn --> adapt("<b>Adaptive</b><br/>CNN + GRU<br/>across 9 views"):::adaptive
    classic --> play("<b>Gamepad</b><br/>Play the move<br/>ranked first"):::shared
    adapt --> play

    classDef shared fill:#21354a,stroke:#7890a9,color:#ffffff
    classDef classic fill:#e0f2fe,stroke:#0284c7,color:#0c4a6e,stroke-width:2px
    classDef adaptive fill:#ffedd5,stroke:#ea730e,color:#7c2d12,stroke-width:2px
```

One [jump](hercules/agent/moves.py) holds **Right + Jump** for 24 frames, then **Right** for 12. When the move ends, the agent takes a new screenshot and scores the moves again.

| Mode | Active parameters | Recent views | Campaign stages | Unfamiliar starts cleared |
| --- | ---: | ---: | ---: | ---: |
| Classic | 386,820 | 3 | [10/10](results/classic-cpu.json) | [25/55](results/classic-routes.json) |
| Adaptive | 605,552 | 9 | [10/10](results/adaptive-cpu.json) | [28/55](results/adaptive-routes.json) |

Both modes followed the same campaign route on CPU and GPU. In a [separate test](docs/RESULTS.md#finishing-unfamiliar-routes), each took over at 55 unfamiliar positions and tried to finish the stage. Adaptive cleared six starts that Classic missed, and Classic cleared three that Adaptive missed. These starts cover nine paths in four familiar stages. Performance on unseen levels remains untested.

## Play on Windows

Use Windows x64, [uv](https://docs.astral.sh/uv/), Python 3.13 and [BizHawk 2.11.1](https://github.com/TASEmulators/BizHawk/releases/tag/2.11.1). Supply your own single-track US v1.1 disc image and US `scph5501.bin` firmware.

```powershell
git clone https://github.com/DeSitterUniverse/hercules-self-imitation.git
cd hercules-self-imitation
Copy-Item .env.example .env
```

Edit `.env` using the [example paths](.env.example). Set `BIZHAWK_HOME` to the emulator directory and **`HERCULES_ROM` to the `.cue` file** that references the disc’s `.bin` file. Set `HERCULES_BIOS` if your BIOS is outside BizHawk’s `Firmware` folder.

```powershell
uv sync --frozen
uv run --frozen python -m hercules play
```

On first use, the player [checks the game files](hercules/verify.py) and builds the emulator host with the Windows .NET Framework compiler. It boots from BIOS and hands control to the network when play begins. Playback is silent and takes about 62 minutes at normal speed.

| Goal | PowerShell command |
| --- | --- |
| Watch Adaptive at 4× | `uv run --frozen python -m hercules play --mode adaptive --speed 4` |
| Run Classic headless | `uv run --frozen python -m hercules play --headless --folder runs/demo` |
| Audit the headless run | `uv run --frozen python -m hercules audit checkpoints/adapt.pt runs/demo` |
| Run Adaptive on DirectML | `uv run --frozen --extra gpu python -m hercules play --mode adaptive --gpu` |

For Classic on the GPU, omit `--mode adaptive`. DirectML runs inference on adapter 0 with CPU fallback disabled. Emulation, preprocessing and training run on CPU.

<details>
<summary>Player controls</summary>

| Control | Action |
| --- | --- |
| Space | Pause or resume |
| Right arrow | Finish one move and pause |
| 1, 2, 4 | Set playback speed |
| I | Toggle the input panel |
| S | Save a screenshot |
| F, F11 or double-click | Toggle full screen |
| Esc | Leave full screen or close the window |
| Q | Quit |

</details>

## Train and evaluate

[Explore from scratch](docs/TRAINING.md#explore-from-scratch) · [Rebuild Adaptive](docs/TRAINING.md#rebuild-adaptive) · [Compare both modes](docs/TRAINING.md#compare-the-modes)

Run the full benchmark in a new directory. Campaign runs disable restores. Route and recovery tests use snapshots to give both modes the same starts. A clear requires a visible **LEVEL COMPLETE** screen.

```powershell
uv run --frozen python -m hercules benchmark runs/comparison --workers 6
```

<details>
<summary>Development checks</summary>

```powershell
uv run --frozen ruff check hercules tests
uv run --frozen ruff format --check hercules tests
uv run --frozen pytest -q
uv run --frozen --extra gpu pytest -q -m live
```

The default tests run without the game. Live checks use your configured emulator and optionally DirectML. Keep firmware, game files, practice snapshots and training data local.

</details>
