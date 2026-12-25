# Can the controller finish the stage after a mistake?

**Adapt cleared 57 of 87 disturbed stages, up from 55 for History.** It kept every baseline clear and added two at one stage-one position. Extra PPO training reached the same total with different wins and a regression. The evidence supports better recovery in a small part of the game. Transfer to unfamiliar mistakes and routes remains limited.

| Controller | Disturbed stages cleared | Next view changed | Delays | Early releases | Button replacements |
| --- | ---: | ---: | ---: | ---: | ---: |
| [History GRU](../checkpoints/history.pt) | [55/87](../results/stages/primary-history.json) | 25/52 | 18/29 | 22/29 | 15/29 |
| [Adapt](../checkpoints/adapt.pt) | [57/87](../results/stages/primary-adapt.json) | 27/52 | 19/29 | 23/29 | 15/29 |
| [Adapt + PPO](../checkpoints/adapt-ppo.pt) | [57/87](../results/stages/primary-adapt-ppo.json) | 27/52 | 17/29 | 23/29 | 17/29 |

Each fraction counts visible stage clears. The 52 cases that immediately changed the controller's view are a subset of the 87. In the other 35 cases, all three policies cleared 30. Each cleared all 29 unmodified controls. The overall gain is 2.3 percentage points. The 87 trials share 29 starting positions.

The [eight-decision test](../results/stages/short.json) gave History and Adapt the same 16 recoveries out of 52. Adapt + PPO scored 17 by also recovering the stage-ten button replacement. All of these short recoveries led to clears. History cleared nine more stages that the short test missed, Adapt eleven and Adapt + PPO ten. On both of Adapt's new wins, **none** of its first eight observations matched the clean screen and measured game state together.

The regular game remained intact. [History](../results/robustness/history-forward.json), [Adapt](../results/stages/adapt-forward.json) and [Adapt + PPO](../results/stages/adapt-ppo-forward.json) each completed a clean campaign from BIOS. All ten clear screens, credits and the ending appeared. Each run took 3,244 decisions and 224,363 frames, matched training exactly and finished with nine lives and 124 health.

## How far did the gains transfer?

| Separate test | History | Adapt | Adapt + PPO |
| --- | ---: | ---: | ---: |
| Nearby copies of the same move in stage one | [1/9](../results/stages/nearby-history.json) | [3/9](../results/stages/nearby-adapt.json) | [0/9](../results/stages/nearby-adapt-ppo.json) |
| Left/right reversals at new positions across nine stages | [15/25](../results/stages/reverse-history.json) | [15/25](../results/stages/reverse-adapt.json) | [15/25](../results/stages/reverse-adapt-ppo.json) |
| [Other stage-nine route](../results/stages/transfer.json) | 0/2 | 0/2 | 0/2 |

**Nearby timing.** After seeing the gains at step 270, we tested the same three errors at steps 271, 277 and 283 with the weights frozen. History and Adapt both handled early release at 271. At 277 only Adapt recovered from delay and early release. Both took 309 more decisions and reached the [same clear screen](media/recovery/adapt-nearby.png) at frame 39,773. Every other disturbed trial ended in death. These nine exploratory trials share one window and stay separate from the primary comparison.

**Unfamiliar inputs.** Every model cleared the same 15 reversals, including 9 of the 19 that immediately changed the screen. All models passed the 25 reversal controls and the three nearby controls.

**Unfamiliar route.** The three recurrent policies each lost a life after one decision at the first handoff and four at the second. The controller trained on both routes cleared both times, in 262 and 229 decisions.

## Repeating the stage-one recoveries from power-on

At decision 271 the intended move was 12 frames to the right. The delay changes this to six neutral frames then six right. Early release puts those same inputs in the opposite order. The third error substitutes six frames to the left for the start of the move. We selected this site after seeing a difference in local play, then repeated the test independently from BIOS. The [History](../results/stages/boot-history.json), [Adapt](../results/stages/boot-adapt.json) and [Adapt + PPO](../results/stages/boot-adapt-ppo.json) runs used fresh consoles with snapshot commands disabled. Counts exclude the disturbed move.

| Input | History | Adapt | Adapt + PPO |
| --- | --- | --- | --- |
| Unmodified | Clear in 256 | Clear in 256 | Clear in 256 |
| Six-frame delay | [Death after 103](media/recovery/history-delay.png) | [Clear in 394](media/recovery/adapt-delay.png) | Death after 182 |
| Six-frame early release | [Death after 74](media/recovery/history-release.png) | [Clear in 495](media/recovery/adapt-release.png) | [Clear in 407](media/recovery/adapt-ppo-release.png) |
| Six frames left | Death after 230 | Death after 259 | [Clear in 367](media/recovery/adapt-ppo-wrong.png) |

The clean run cleared at frame 37,449. Adapt cleared at frames 42,165 and 46,501, taking 4,716 and 9,052 extra frames. These repeat runs verify the outcomes at one site. They do not add independent test positions to the totals.

PPO also changed two other primary results. With a six-frame delay during the jump at step 448, History and Adapt cleared in 78 and 80 decisions. PPO reached the 750-decision limit.

In stage ten at step 3,115 the error replaced jump and punch with right for six frames. Only Adapt + PPO cleared the stage, at the same frame as the clean control. These captures show the last screen of each trial.

| History, death after 18 | Adapt, death after 36 | Adapt + PPO, clear in 126 |
| --- | --- | --- |
| ![History with an empty health bar](media/recovery/history-stage-ten.png) | ![Adapt with an empty health bar](media/recovery/adapt-stage-ten.png) | ![Adapt plus PPO reaches LEVEL COMPLETE](media/recovery/adapt-ppo-stage-ten.png) |

## Playing on after the disturbed stage

**Adapt + PPO finished the game after the stage-ten mistake.** It cleared the tenth stage at frame 218,843, reached the [credits](media/proof/credits.png) and [ending](media/proof/the_end.png), and finished at frame 224,363 with nine lives and 124 health. Both cards matched the clean campaign captures byte for byte. History and Adapt each cleared nine stages before dying in the tenth.

The [campaign follow-up](../hercules/experiments/finish.py) selects every primary input where at least one model cleared and one failed. All three models played all five cases from BIOS. Each of the [15 runs](../results/stages/finish.json) recorded the intended move and the actual pad input separately. It checked the clean prefix against the reference, then compared the observations and actions through the original stage outcome, terminal frame and screenshot against the stage report.

After a successful stage, the controller continued in the same forward-only emulator until it lost a life, reached the ending or hit a whole-game cap of 4,096 decisions or 300,000 frames. A win requires ten ordered clear screens, credits and the ending without a life loss. Each failure in the original stage retains the original stopping rule. The five cases were selected for differences between models. They cannot estimate the probability of winning a disturbed game.

The four stage-one errors all led to a loss or timeout by stage three. This table counts consecutive visible stage clears before the run stopped.

| Stage-one input | History | Adapt | Adapt + PPO |
| --- | ---: | ---: | ---: |
| Delay at 270 | 0 | 2 | 0 |
| Early release at 270 | 0 | 1 | 2 |
| Button replacement at 270 | 0 | 0 | 2 |
| Delay at 448 | 2 | 2 | 0 (decision limit) |

**A failure two stages later.** After the delay at 270, Adapt cleared stage one at step 664. It then repeated all 146 moves to the second clear in 16,104 frames. The measured fields also agreed with the clean run throughout this interval. At the 40th decision after the second clear the vertical coordinate was 575 instead of 576. The first different command came at decision 58 and the life loss at 69. The difference in position is an early sign of divergence. Its cause is unknown.

To inspect this sequence locally, compare steps 665–810 of `finish/adapt/0270-delay/trace.json` with rows 527–672 of the clean reference. Align both runs at the second clear and compare level, phase, mode, scene, position, health, lives and inventory. The absolute emulator clocks differ by 4,716 frames.

## How the comparison works

The [original experiment](ROBUSTNESS.md) measured whether the agent returned to the same screen and measured game state within eight decisions. The [stage evaluator](../hercules/experiments/stages.py) lets the agent continue. A clear requires the visible **LEVEL COMPLETE** heading in results mode for the original stage. A black transition screen earns no credit. A life loss, zero health during a move, leaving the stage without a visible clear, 750 subsequent decisions or 50,000 subsequent frames ends the attempt. Long scoring moves are legal.

The [History GRU](../checkpoints/history.pt) is the baseline. The original CNN supplies the audited clean game and practice positions. All three recurrent policies share its frozen visual encoder and vocabulary. Each starts with the same visual history and must agree on the intended action before injection. Every later action comes from the controller's own pixels. No policy receives a fault label, a clock, a reference action sequence or game memory.

| Test | What varies | What stays fixed |
| --- | --- | --- |
| Original faults | A six-frame delay, early release or replacement with a horizontal input at each of 29 reserved sites | Same [87 disturbances](../results/robustness/paired.json) across ten stages, including 52 that immediately changed the next view |
| Horizontal reversals | The first eight frames of left or right at a new position, preserving other buttons | First eligible later action inside each reserved window. Four windows have none, leaving 25 positions across nine stages |
| Nearby positions | The same three six-frame errors at steps 271, 277 and 283 | First, middle and last later occurrence of the identical move in the reserved window for step 270 |
| Clean controls | No disturbance | One control at each test position |
| Power-on check | A selected position played independently from BIOS | Restores disabled. All images and intended actions through injection must match the clean run |
| Alternate route | Two handoffs during the other stage-nine continuation | Same donor, limits and stopping rules as the [original handoff test](ROBUSTNESS.md#could-the-models-take-over-on-the-other-route) |

The first four tests begin at practice snapshots. For reversals and nearby positions the emulator first replays the clean prefix from its held-out snapshot and verifies each view. When comparing several models in one command, they may share the emulator while their chosen inputs agree exactly. At the first disagreement each diverging model starts over from the original test position with a fresh controller. Each trial saves its own final PNG, pad commands and a digest of observed images and inputs. Only uninterrupted games from BIOS count as campaign wins.

All models saw the clean campaign in training. The held-out variables are the disturbed positions, durations and, for reversals, the type of input change. Several tests share a starting state and all come from one deterministic game. The reversal set provides a separate check of transfer to new mistakes on a familiar route. Neither set estimates general performance on unseen levels.

## Training

1. **Adapt** starts with History. The [trainer](../hercules/experiments/adapt.py) shifts the most recent one to five views horizontally by one, three or six pixels in either direction or vertically by two pixels. A translated view stays consistent across overlapping CNN inputs. Each batch mixes these synthetic examples, clean observations and the [191 earlier recovery examples](../results/robustness/corrections.json). Only the GRU and its output layers change over 32 epochs.
2. **Adapt + PPO** starts with Adapt. The [expanded search](../results/stages/alternatives.json) tried up to six continuations per training fault. It ran 602 trials and retained 215 examples from 28 local recoveries at 19 positions. In three stage-eight cases, changing the first response helped restore alignment. The [PPO run](../results/stages/adapt-ppo-training.json) used 24 updates, 480 short practice episodes and 3,689 sampled decisions. Its imitation loss gives equal weight to clean and recovered examples. Only new on-policy decisions enter the PPO objective. The training reward still favors short-term agreement with the reference.

Both models use the existing six-vector memory. At export a single multiplier protects the clean action predictions. The deployed checkpoints contain no training examples, critic or lookup table.

## Which model to build on

Use **Adapt** as the next experimental starting point and keep History as the comparison. Adapt preserved all 55 baseline wins and picked up two nearby recoveries in the follow-up. PPO's stage-ten gain is useful, but it lost a baseline win and failed all nine nearby cases. Neither version improved on the new direction reversals or the alternate route.

The most useful new training data would come from more than one successful continuation after a mistake, including the next stage transition. Reserve fresh positions and a separate route for the next comparison. The player still defaults to the original campaign CNN.

## Search from an empty archive

The [independent search experiment](../hercules/experiments/discovery.py) measures route discovery separately from playing with trained weights. A shared counter charges the duration of each input sent to any worker, including the boot sequence, discarded branches and replay after a restore. The search stops before issuing a whole action that would exceed the cap. A checkpoint can precede the last trial. The report records both frame counts. Old search archives retain a label indicating that their initial counts include estimates.

Both [fresh searches](../results/stages/discovery.json) started with four workers, an empty archive, a 500-round ceiling and a cap of 200,000 frames per seed. Both reached the frame cap during stage one. Neither produced a clear. These two attempts provide no estimate of discovery reliability at larger budgets.

| Seed | Frames used | Frames at last checkpoint | Decisions on saved path | Last saved stage |
| ---: | ---: | ---: | ---: | ---: |
| 131 | 199,810 | 22,072 | 33 | 1 |
| 227 | 199,954 | 44,532 | 76 | 1 |

## Reproduce

Use the [Windows setup](../README.md#watch-the-model) and a new output folder. The reference archive takes a full clean campaign to prepare. Saved states, source images and controller traces stay local.

```powershell
$root = "runs/stage-study"
uv run --frozen python -m hercules.experiments prepare "$root/ref"
$models = @("checkpoints/history.pt", "checkpoints/adapt.pt", "checkpoints/adapt-ppo.pt")
uv run --frozen python -m hercules.experiments benchmark "$root/ref" "$root/short.json" @models --workers 3
uv run --frozen python -m hercules.experiments stages "$root/ref" "$root/primary" @models --workers 8
uv run --frozen python -m hercules.experiments finish "$root/ref" "$root/finish" @models --reports "$root/primary" --workers 12
uv run --frozen python -m hercules.experiments stages "$root/ref" "$root/reverse" @models --reverse --workers 4
uv run --frozen python -m hercules.experiments stages "$root/ref" "$root/nearby" @models --nearby-step 270 --workers 4
uv run --frozen python -m hercules.experiments stages "$root/ref" "$root/boot" @models --boot-step 270 --workers 2
uv run --frozen python -m hercules.experiments transfer "$root/ref" "$root/transfer.json" @models checkpoints/branches.pt
```

Trace indices start at zero. The player labels step 270 as decision 271. For a single model the evaluator writes `report.json` directly in the output folder. For multiple models it creates a folder per model.

To retrain the new models, use the same reference and fresh destinations. The original correction archive used two attempts per training case.

```powershell
uv run --frozen python -m hercules.experiments harvest "$root/ref" "$root/corrections.pt" --attempts 2
uv run --frozen python -m hercules.experiments adapt "$root/ref" "$root/adapt.pt" --initial checkpoints/history.pt --corrections "$root/corrections.pt"
uv run --frozen python -m hercules.experiments harvest "$root/ref" "$root/alternatives.pt" --attempts 6 --workers 4
uv run --frozen python -m hercules.experiments ppo "$root/ref" "$root/adapt-ppo.pt" --initial "$root/adapt.pt" --corrections "$root/alternatives.pt" --updates 24 --batch 20 --workers 4
foreach ($name in "adapt", "adapt-ppo") {
    uv run --frozen python -m hercules eval "$root/$name.pt" "$root/$name-forward"
    uv run --frozen python -m hercules audit "$root/$name.pt" "$root/$name-forward"
}
```

The published campaign audits also compare observations against the local training dataset. That optional comparison requires the original dataset. Model hashes may differ on other training environments.

To repeat the independent searches, run the following command in an unused directory.

```powershell
uv run --frozen python -m hercules.experiments discover "$root/discovery" --seeds 131 227 --frames 200000 --workers 4
```
