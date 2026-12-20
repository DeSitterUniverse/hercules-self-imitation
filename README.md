# Hercules · Self-imitation learning

A 1.57 MB neural network plays all ten stages of *Disney’s Hercules* on PlayStation. It learns from its own experiments in an emulator. At each decision it sees three grayscale images and picks a timed gamepad input.

![Stage one gameplay with the model’s three inputs, chosen action and button timing](docs/media/policy.gif)

*Recorded at 2× playback speed. The input strip updates when the network makes a decision. The bar tracks how long the selected move lasts.*

[Quick start](#watch-the-model) · [Training guide](docs/AUTONOMOUS.md) · [Research notes](docs/AUTONOMOUS_RESEARCH.md) · [Evidence for every level](docs/RESULTS.md)

**Experiments branch** · [Can the agent recover from a mistake?](#what-happens-after-a-wrong-input) · [Results and reproduction guide](docs/ROBUSTNESS.md)

## Seven games, two learned paths

| Visual policy | Parameters | Timed actions | Full games won | Distinct paths |
| --- | ---: | ---: | ---: | ---: |
| [Campaign](checkpoints/campaign.pt) | 386,820 | 492 | 5 / 5 | 1 |
| [Branches](checkpoints/branches.pt) | 391,077 | 525 | 2 / 2 | 2 |

Each game started at BIOS with the default Medium difficulty and three lives. The host pressed Start to begin a new game. The policy took over at the playable opening and reached the ending with nine lives. The emulator disabled restores throughout each test.

The second policy learned two successful continuations. Its runs agreed for 2,862 decisions before diverging in stage nine. Both reached the [final score](docs/media/proof/event-3241.png), [credits](docs/media/proof/credits.png) and [ending](docs/media/proof/the_end.png).

![Two stage-nine paths with distinct game phases and total decision counts](docs/media/paths.png)

The emulator is deterministic. Every observation and action in these seven games matched one of two training histories. These trials demonstrate reproducible play from a fixed start.

## What happens after a wrong input?

Adding a short visual memory improved recovery from **13 to 16 out of 52** controller errors that immediately changed the screen. All three extra recoveries followed a wrong-direction input. Training on recovery examples and fine-tuning with PPO produced the same 16 recoveries.

![Stage one, synchronized from power-on. After the same six-frame error, the CNN matches none of the next eight reference decisions and the recurrent model matches seven.](docs/media/recovery.gif)

*One of the three improvements, shown at 2× speed. Each block compares the screen and game state after a decision with the clean run. Green indicates a match and gold indicates a difference. Moves can last different numbers of frames.*

All three recurrent models also finished the clean game. When asked to take over on the other stage-nine route, [only the model trained on both paths cleared it](docs/ROBUSTNESS.md#could-the-models-take-over-on-the-other-route). The [full report](docs/ROBUSTNESS.md) covers all 348 fault trials, longer tests from power-on and two attempts to learn from empty archives.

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
git switch experiments/robustness
Copy-Item .env.example .env
```

Set the paths in `.env` using the [example](.env.example), then run

```powershell
uv sync --frozen
uv run --frozen python -m hercules play
```

The default player uses [campaign.pt](checkpoints/campaign.pt). Add `--speed 4` for four times normal speed or `--headless` for unpaced evaluation. The window is silent. Press Q or Escape to close it. A normal playthrough takes about 62 minutes including the title screens and credits.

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

This is a long-running experiment. It searches until it finds the end, collects the examples again from a fresh boot, trains an image policy and checks it on three fresh games. Use an empty directory to start over. Use the same directory to resume exploration. To bound the initial search, add `--batches 1 --rounds 100`. Further details and the individual training commands are in [the training guide](docs/AUTONOMOUS.md).

## Development checks

```powershell
uv run --frozen python -m pytest -q
uv run --frozen python -m pytest -q -m "live or not live"
uv run --frozen ruff check hercules tests
```

The default tests run without game files. The second command includes live emulator tests. Game imagery in the documentation comes from local gameplay and illustrates the model’s behavior. This is an independent research project.
