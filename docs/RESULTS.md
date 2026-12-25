# What the model can finish

## Full campaign

All four runs started from BIOS on Medium with restores disabled. Each audit checked the ten [visible level headings](media/proof), [credits](media/proof/credits.png) and [ending](media/proof/the_end.png). All four matched the original successful exploration at every decision, including the observations.

| Mode | CPU audit | DirectML audit | Decisions | Frames | Lives left | Health |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Classic | [10/10](../results/classic-cpu.json) | [10/10](../results/classic-gpu.json) | 3,244 | 224,363 | 9 | 124 |
| Adaptive | [10/10](../results/adaptive-cpu.json) | [10/10](../results/adaptive-gpu.json) | 3,244 | 224,363 | 9 | 124 |

Repeating a deterministic campaign verifies that consolidation preserved the original behavior. The following tests ask how the controller performs when the game diverges from its training path.

## Finishing unfamiliar routes

Both modes took control at each of 55 positions in the same emulator. The controller saw nine consecutive views, with Classic using the most recent three. DirectML ran both networks on an AMD Radeon RX 6700 XT. Each attempt ran until a visible clear, a failure or a limit of 750 decisions or 50,000 frames.

| Mode | Original | Additional | Interrupted | First 43 | Extra | All starts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Classic](../results/classic-routes.json) | 7/19 | 12/12 | 1/12 | 20/43 | 5/12 | **25/55** |
| [Adaptive](../results/adaptive-routes.json) | 8/19 | 12/12 | 2/12 | 22/43 | 6/12 | **28/55** |

The first 43 starts cover six paths in stages one and nine. All 86 mode and position combinations reproduced their previous action traces and final screenshots. The extra starts add four positions each in stages two, eight and nine, six of them partway through a press.

Both modes cleared 22 positions. Classic alone cleared three, Adaptive alone cleared six. Both failed every start on the alternate stage-nine path, including four interrupted presses. The 55 positions share nine paths in familiar stages, so those counts give limited evidence about new levels or other games.

On a separate [CPU run from BIOS](../results/adaptive-boot.json), Adaptive took over at `release-016` with restores disabled. It matched the GPU trial through the stage clear at frame 46,501. This repeats one of the 55 positions.

## Recovery near a known mistake

The [Classic](../results/classic-nearby.json) and [Adaptive](../results/adaptive-nearby.json) CPU runs each cleared all three unmodified controls in stage one. After a six-frame input error, Classic cleared **0/9** and Adaptive cleared **3/9**. Adaptive recovered from an early release at decisions 271 and 277 and a delay at 277. Neither mode recovered from any of the three wrong directions. These trials share one small section of the level.

## Rebuilding the checkpoint

The simplified training command collected 191 correction examples from 25 recoveries in 258 emulator attempts. It initialized the recurrent head on clean play and retrained it with shifted views. All 27 CNN state entries, all eight recurrent state entries, the correction scale and the vocabulary matched the shipped file. The training metadata changed, so the serialized files have different hashes.

## Earlier experiments

One [compressed JSON archive](../results/history.json.gz) preserves all 87 original reports. Keys are the original paths relative to `results/`. The [earlier revision](https://github.com/DeSitterUniverse/hercules-self-imitation/tree/7aca162a6bb453ab75888f188db82c548eef8896) contains the code and retired weights.

| Previous model | Clean wins | Disturbed stages | Route clears | Disposition |
| --- | ---: | ---: | ---: | --- |
| Campaign CNN | 8/8 | — | 20/43 | Shared CNN in Classic mode |
| Adapt | 2/2 | 57/87 | 22/43 | Shared CNN plus the GRU in Adaptive mode |
| Branches CNN | 2/2 | — | — | Supplied the alternate stage-nine path |
| Matched CNN | 1/1 | — | — | Three verified route variations |
| Variation CNN | 0/1 | — | — | Lost six lives in stage four |
| History GRU | 1/1 | 55/87 | 5/19 | Rebuilt in memory during training |
| Recovery GRU | 1/1 | — | — | Tied History on short recoveries |
| PPO GRU | 1/1 | — | — | Tied History on short recoveries |
| Adapt + PPO | 1/1 | 57/87 | — | Supplied eight evaluation paths |
| World Model V1 | 2/2 | — | 23/43 | One more clear than Adapt with 6.64 times the parameters |

Dashes indicate missing comparable results. The 19-start comparison is a subset of the original 43. The eight Campaign wins include five headless games, one player run and two integration checks. Adapt and V1 each include a GPU repeat.

The earlier primary disturbance study used 29 positions across ten stages. Adapt cleared two more errors than History at one stage-one site. All three recurrent variants in that study cleared 15/25 later reversals. Adapt + PPO also reached the ending after a stage-ten input error. Among six models tested over just eight decisions, the Campaign CNN recovered 13/52 changed views, History, Recovery, PPO and Adapt each recovered 16/52, and Adapt + PPO recovered 17/52.

To inspect an archived report without extracting the collection, run this from the repository root.

```powershell
uv run --frozen python -c "import gzip,json; print(json.load(gzip.open('results/history.json.gz'))['stages/primary-adapt.json']['summary'])"
```

[Reproduce the current tests](TRAINING.md#compare-the-modes) · [Back to the player](../README.md)
