# Hercules

A 1.57 MB neural network plays all ten stages of *Disney’s Hercules* on PlayStation. It learns by imitating its own successful attempts in an emulator. At each decision it sees three grayscale images and picks a timed gamepad input.

![The Windows player in all ten stages of a single game, followed by the final score, credits and ending](docs/media/policy.gif)

*Ten clips from one uninterrupted game. The player was set to 16× during capture. The GIF shows gameplay at 2× so you can follow the orange button presses and the three grayscale views behind each move.* [View a still](docs/media/player.png) · [See every stage clear](docs/RESULTS.md#full-campaign-in-the-player)

[Run the player](#watch-the-model) · [Training](docs/TRAINING.md) · [Research](docs/RESEARCH.md) · [Campaign results](docs/RESULTS.md) · [Stage recovery](docs/STAGE_RECOVERY.md)

## Eight games, two learned paths

| Visual policy | Parameters | Timed actions | Headless wins | Player wins | Distinct paths |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Campaign](checkpoints/campaign.pt) | 386,820 | 492 | [5 / 5](results/campaign.json) | [1 / 1](results/player.json) | 1 |
| [Branches](checkpoints/branches.pt) | 391,077 | 525 | [2 / 2](results/branches.json) | — | 2 |

Each game started at BIOS on Medium with three lives. The host pressed Start to begin a new game. The policy took over at the playable opening and reached the ending with nine lives. The emulator disabled restores throughout each test.

In the Windows player, **all 3,244 decisions matched the headless campaign**. The model cleared the [tenth stage](docs/media/player/clear-10.png) and reached the [credits](docs/media/player/credits.png) and [ending](docs/media/player/the_end.png) without losing a life.

The second policy learned two successful continuations. Its runs agreed for 2,862 decisions before diverging in stage nine.

![Two stage-nine paths with distinct game phases and total decision counts](docs/media/paths.png)

The emulator is deterministic. Every observation and action in these eight games matched one of two training histories. These trials demonstrate reproducible play from a fixed start.

## What happens after a wrong input?

In the [stage completion study](docs/STAGE_RECOVERY.md), the [History GRU](checkpoints/history.pt) cleared **55 of 87** disturbed stages. After training on shifted camera views and recovery examples, [Adapt](checkpoints/adapt.pt) cleared **57 of 87**. Both extra clears came at one stage-one position. We repeated them from power-on after a [six-frame delay](docs/media/recovery/adapt-delay.png) and an [early release](docs/media/recovery/adapt-release.png). History and Adapt tied on 25 new direction reversals and both failed on the alternate stage-nine route.

[Adapt + PPO](checkpoints/adapt-ppo.pt) also cleared 57 of 87, including a stage-ten mistake that killed both other models. In the [full-game follow-up](docs/STAGE_RECOVERY.md#playing-on-after-the-disturbed-stage), it recovered and reached the ending with nine lives. It also lost a stage-one case that History and Adapt cleared.

**Can planning help on unfamiliar paths?** A [4.02M-parameter world model](checkpoints/latent.pt) took over from other controllers at [19 positions on three alternate paths](docs/WORLD_MODEL.md). It cleared **8 of 19**, tying Adapt. History GRU cleared 5 and the same world model with search disabled cleared 7. Planning gained [one stage-one clear](docs/media/world/latent-release-096.png) over Adapt and lost [another](docs/media/world/adapt-left-096.png). All four failed on the alternate stage-nine path.

The [expanded comparison](docs/DIRECTML.md) adds 12 starts on three more paths and 12 interruptions partway through a button press. Across all 43 starts, Campaign cleared **20**, Adapt **22** and the first world model (V1) **23**. Each model made the same moves on CPU and GPU. These positions come from just two stages, and each model lost at least one case another solved.

The earlier [eight-decision test](docs/ROBUSTNESS.md) asked whether the screen and game state soon matched the clean route. Adding visual memory to the CNN improved that score from **13 to 16 out of 52** errors that immediately changed the screen. All three gains followed an input that replaced the held buttons with a horizontal direction.

![Stage one, synchronized from power-on. After the same six-frame error, the CNN matches none of the next eight reference decisions and the recurrent model matches seven.](docs/media/recovery.gif)

*One of the three improvements, shown at 2× speed. Each mark compares the screen and game state after a decision with the clean run. Moves can last different numbers of frames.*

The [earlier report](docs/ROBUSTNESS.md) covers 348 short trials, longer tests from power-on and two attempts to learn from empty archives.

**Can perfect training accuracy predict a win?** Two new CNNs learned [different variations on the campaign](docs/ROBUSTNESS.md#alternative-demonstrations) with zero training errors. One cleared three stages. The other finished all ten.

## How it learns

1. **Explore in the emulator.** The [explorer](hercules/agent/search.py) tries alternative moves from the same snapshot. It uses read-only game state to score progress, damage and survival. It can revisit earlier decisions and reuse successful actions in similar situations.
2. **Learn from successful attempts.** The [collector](hercules/agent/dataset.py) pairs each observation with the move that followed it. A [convolutional network](hercules/agent/policy.py) learns to predict those moves. Export removes the collection of training examples.
3. **Play from power-on.** The player receives three 64 × 48 views. It has no access to game memory, level IDs, a route or a clock. The [auditor](hercules/agent/audit.py) checks input timing, ten visible stage clears and both ending cards.

## Watch the model

Use PowerShell on Windows x64 with [uv](https://docs.astral.sh/uv/), Python 3.13 and [BizHawk 2.11.1](https://github.com/TASEmulators/BizHawk/releases/tag/2.11.1). The emulator host compiles on first use with the Windows .NET Framework compiler.

Supply your own US scph5501 firmware and single-track US v1.1 disc image. These files and BizHawk are excluded from the repository. The [file checks](hercules/verify.py) identify the exact versions used for evaluation.

```powershell
git clone https://github.com/DeSitterUniverse/hercules-self-imitation.git
cd hercules-self-imitation
Copy-Item .env.example .env
```

Set the paths in `.env` using the [example](.env.example), then run

```powershell
uv sync --frozen
uv run --frozen python -m hercules play
```

The player starts [campaign.pt](checkpoints/campaign.pt) from power-on. The host selects New Game. The controller display comes to life when the network takes over. The window is silent. A normal playthrough takes about 62 minutes including the title screens and credits. Add `--speed 4` to start at 4× or `--headless` to run without a window or playback delay.

| Control | Action |
| --- | --- |
| Space | Pause or resume |
| Right arrow | Finish the current move and pause. Press again for the next move. |
| 1, 2, 4 | Change playback speed. The toolbar also offers half speed. |
| I | Hide or show the input panel |
| S | Save a PNG of the player in the trial’s `screenshots/` folder |
| F, F11 or double-click | Toggle full-screen gameplay |
| Esc | Leave full screen or close the window |
| Q | Quit |

For example, `uv run --frozen python -m hercules play --folder runs/demo` saves player captures in `runs/demo/trial-000/screenshots/`. The evaluator keeps the original game images separately for [verification](#verify-a-model).

To watch the adapted recurrent policy, run `uv run --frozen python -m hercules play --model checkpoints/adapt.pt`. Its clean game follows the original campaign. The [recovery commands](docs/STAGE_RECOVERY.md#reproduce) introduce mistakes.

Campaign on CPU remains the default. To run V1 with [DirectML planning](docs/DIRECTML.md) on Windows x64, use

```powershell
uv run --frozen --extra gpu python -m hercules play --model checkpoints/latent.pt --gpu
```

Omit `--model checkpoints/latent.pt` to run Campaign on the GPU. Use `--model checkpoints/adapt.pt` for Adapt. The GPU extra is optional for all three models.

[branches.pt](checkpoints/branches.pt) learned from two successful explorations. The seed is only consulted when the network gives multiple actions sufficiently similar scores. To try its two learned continuations, use the same command with seeds 0 and 1.

```powershell
uv run --frozen python -m hercules play --model checkpoints/branches.pt --sample-seed 0 --speed 4
```

## Verify a model

```powershell
uv run --frozen python -m hercules eval checkpoints/campaign.pt runs/check --decisions 3244 --runs 3 --workers 3
uv run --frozen python -m hercules audit checkpoints/campaign.pt runs/check
```

The evaluator saves event screenshots, per-decision traces and a summary. A win requires ten score screens followed by the opening credits card and the game's **THE END** card. The decision count is an upper limit. All trials start with a fresh emulator. Deterministic trials can follow exactly the same path.

## Train a new model

```powershell
uv run --frozen python -m hercules learn runs/new --workers 8
```

The search can take a long time or stall. After discovering the ending, the trainer collects examples from a fresh boot, trains an image policy and checks it on three new games. Use an empty directory to start over or the same directory to resume. To bound the initial search, add `--batches 1 --rounds 100`. The [training guide](docs/TRAINING.md) also covers recurrent training and PPO. The [research notes](docs/RESEARCH.md) explain where each approach helped and where it failed.

## Development checks

```powershell
uv run --frozen python -m pytest -q
uv run --frozen python -m pytest -q -m "live or not live"
uv run --frozen ruff check hercules tests
```

The default tests run without game files. The second command includes live emulator tests. Game imagery in the documentation comes from local gameplay and illustrates the model’s behavior. This is an independent research project.
