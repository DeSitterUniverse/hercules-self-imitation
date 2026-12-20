# Campaign verification

The test uses the US v1.1 disc and the US scph5501 BIOS in BizHawk 2.11.1. A new game uses the original title menu defaults of Medium and three lives. The [PlayStation manual](https://www.videogamemanual.com/ps1/Disney%27s%20Hercules%20Action%20Game%20%28USA%29.pdf#page=9) describes the difficulty options.

## Results from fresh starts

The [default controller](../checkpoints/campaign.pt) won **6 of 6** uninterrupted games. The [five headless trials](../results/campaign.json) and [one Windows player trial](../results/player.json) reached the credits and ending at the same frames. Every timed input and every policy observation matched the successful exploration used for training.

| Model and selection | Wins | Decisions per game | Frames from power-on | Final health | Final lives |
| --- | ---: | ---: | ---: | ---: | ---: |
| campaign.pt, headless | 5/5 | 3,244 | 224,363 | 124 | 9 |
| campaign.pt, Windows player | 1/1 | 3,244 | 224,363 | 124 | 9 |
| branches.pt, seed 0 | 1/1 | 3,244 | 224,363 | 124 | 9 |
| branches.pt, seed 1 | 1/1 | 3,270 | 226,345 | 128 | 9 |

The [second controller](../checkpoints/branches.pt) won **2 of 2**. Its [audit](../results/branches.json) found two distinct trajectories with the same first 2,862 decisions. In stage nine the network gave two movements similar scores. The sampler selected a different one in each game. The first run passed through phases 1, 2 and 4. The second run passed through phases 1, 3 and 5, dropped as low as 7 health after the split and reached the ending 1,982 frames later. No trial recorded a decrease in lives.

Both continuations were present in training. Seed 0 matched the default controller's path and seed 1 matched the alternate exploration, including all observations and actions. Across the eight games there are two distinct successful paths. The sampling seeds change how the controller chooses between learned actions. They do not randomize the game.

## Full campaign in the player

We captured the [Windows player](../hercules/play.py) from power-on through the ending with playback set to 16×. That setting changes the time between frames on the desktop. Each move still lasts the same number of frames in the emulator. The [README montage](../README.md) shows short excerpts at 2× game speed.

The [player audit](../results/player.json) recorded the same sequence of observations, moves and game states as the [headless audit](../results/campaign.json). We also checked the three input images displayed at the end of every decision. All 9,732 matched the corresponding grayscale views from the training run.

Each row links to screenshots of gameplay, the **LEVEL COMPLETE** screen in the player and the same clear in the emulator. The ten clears and both ending cards match the original pixels after removing the emulator border and accounting for the player’s 2× enlargement. [Two tests](../tests/test_reports.py) check the published results and screenshots without a disc.

| Stage | Engine ID | Gameplay frame | Decision showing LEVEL COMPLETE | Raw clear frame |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | [13,225](media/player/stage-01.png) | [527](media/player/clear-01.png) | [37,449](media/proof/event-526.png) |
| 2 | 2 | [40,465](media/player/stage-02.png) | [673](media/player/clear-02.png) | [53,553](media/proof/event-672.png) |
| 3 | 3 | [64,873](media/player/stage-03.png) | [1,296](media/player/clear-03.png) | [83,872](media/proof/event-1295.png) |
| 4 | 5 | [101,845](media/player/stage-04.png) | [1,823](media/player/clear-04.png) | [118,816](media/proof/event-1822.png) |
| 5 | 6 | [122,340](media/player/stage-05.png) | [1,910](media/player/clear-05.png) | [126,001](media/proof/event-1909.png) |
| 6 | 7 | [138,228](media/player/stage-06.png) | [2,247](media/player/clear-06.png) | [148,247](media/proof/event-2246.png) |
| 7 | 8 | [151,045](media/player/stage-07.png) | [2,546](media/player/clear-07.png) | [174,511](media/proof/event-2545.png) |
| 8 | 9 | [185,257](media/player/stage-08.png) | [2,806](media/player/clear-08.png) | [193,095](media/proof/event-2805.png) |
| 9 | 10 | [195,397](media/player/stage-09.png) | [3,096](media/player/clear-09.png) | [208,523](media/proof/event-3095.png) |
| 10 | 11 | [214,621](media/player/stage-10.png) | [3,242](media/player/clear-10.png) | [218,843](media/proof/event-3241.png) |

The game skips engine ID 4. The player counts stages in play order and numbers decisions from 1. The trace and raw image filenames start at 0.

The final two decisions displayed [CREDITS](media/player/credits.png) at frame 219,323 and [THE END](media/player/the_end.png) at frame 224,363. The corresponding [raw credits](media/proof/credits.png) and [raw ending](media/proof/the_end.png) also match the original headless run.

## Protocol

Each trial starts a new, deterministic Nymashock process. Start pulses select the default new game. From the playable opening, the network takes over, including score screens. The emulator accepts pad and read-only observation commands. Training snapshots, intermediate saves and manual play are disabled. The exported neural network receives grayscale pictures. It cannot query a route, its position, its stage, the elapsed time or the evaluator.

The first nine clears each require a result screen followed by a different playable stage. The last clear requires the final result, the **CREDITS** card and **THE END** in order. [Screen recognition](../hercules/agent/ending.py) matches digests of the displayed text region captured on this game version. The audit requires a visible **LEVEL COMPLETE** heading for each of the ten stages in order, including stages that briefly show a black screen in results mode. It rechecks the end cards, input durations, frames and stage transitions. It can also compare the actual actions and image hashes with both training histories. None of these checks select actions for the player.

## Repeat the tests

After [setup](../README.md#watch-the-model), run a new game in the player. Let the window close at the ending before starting the audit.

```powershell
uv run --frozen python -m hercules play --model checkpoints/campaign.pt --speed 16 --folder runs/repeat-player
uv run --frozen python -m hercules audit checkpoints/campaign.pt runs/repeat-player
```

The audit reads the original emulator images saved automatically during play. Press **S** to save additional full-window captures. Those go into the trial’s `screenshots/` folder.

Run the headless trials separately.

```powershell
uv run --frozen python -m hercules eval checkpoints/campaign.pt runs/repeat-a --runs 5 --workers 5
uv run --frozen python -m hercules eval checkpoints/branches.pt runs/repeat-b --runs 2 --workers 2 --sample-seed 0
uv run --frozen python -m hercules audit checkpoints/campaign.pt runs/repeat-a
uv run --frozen python -m hercules audit checkpoints/branches.pt runs/repeat-b
```

The published audit includes comparisons to the training examples. The commands above verify fresh trials without requiring the original datasets. With the original data, append the training `.npz` paths to the audit command to compare observations and actions. For a single emulator, set `--workers 1`. The first controller has 386,820 trainable parameters and 492 possible timed pad actions. The second has 391,077 parameters and 525 actions.

## How much does the network use the screen?

The exact examples stay local. For a new experiment, substitute your own checkpoint and observations below. This [offline sensitivity check](../results/vision.json) measures agreement with the default model's own training actions. It changes the network inputs without changing what the emulator did next. It cannot measure win rates under perturbations.

| Input to the default model | Matching decisions out of 3,244 |
| --- | ---: |
| Three original frames | 3,244 |
| Uniform integer noise up to ±8 grayscale values | 3,244 |
| Uniform integer noise up to ±32 grayscale values | 3,185 |
| Current frame repeated in all three channels | 1,211 |
| Current frame missing | 843 |
| All frames blank | 8 |

```powershell
uv run --frozen python -m hercules.agent.probe checkpoints/campaign.pt runs/campaign.npz runs/probe.json
```

## Limits

The emulator repeats the same initial conditions. These tests measure reproducibility from the normal start. Reproducing a successful training trajectory does not establish reliable recovery from arbitrary new mistakes, external controller input, changed game speed inside the emulator, different difficulty settings or another game version. Search can recover by trying other branches during training. The exported policies have no such facility in play.

The models came from [incremental exploration](TRAINING.md) across multiple batches, with revisions to the search methods during development. Both datasets reused previously verified prefixes while collecting training examples. In [two later searches from empty archives](ROBUSTNESS.md#starting-without-demonstrations), both runs paused in the first stage. The probability of discovering a full solution in a new, unattended training run is unknown.
