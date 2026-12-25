# Planning after a route change

**The [4,022,014-parameter planner](../checkpoints/latent.pt) tied Adapt at 8 clears in 19 attempts.** Each controller took over at the same positions on three unfamiliar paths through two familiar stages. It had to finish the current stage from the images alone. Planning recovered one case that the same weights lost with search disabled. The largest remaining gap was stage nine, where all four controllers died within 23 decisions.

| Controller | Stage one, early release | Stage one, left input | Stage nine, alternate | Total clears | CPU per decision |
| --- | ---: | ---: | ---: | ---: | ---: |
| [History GRU](../results/world/history.json) | 3 / 6 | 2 / 6 | 0 / 7 | 5 / 19 | 1.29 ms |
| [Adapt](../results/world/adapt.json) | 4 / 6 | **4 / 6** | 0 / 7 | **8 / 19** | 1.30 ms |
| [World model, search disabled](../results/world/no-search.json) | 4 / 6 | 3 / 6 | 0 / 7 | 7 / 19 | 2.82 ms |
| [World model, search enabled](../results/world/latent.json) | **5 / 6** | 3 / 6 | 0 / 7 | **8 / 19** | 6.59 ms |

Each of the 76 trials ended in a visible clear or a death. Together they covered 8,779 actions and 483,260 emulated frames after handoff. These handoffs use a different test from the [87 single-input disturbances](STAGE_RECOVERY.md).

The [DirectML comparison](DIRECTML.md) repeats the original 19 starts with Campaign, Adapt and this planner (V1), then adds 24 more starts. It also measures the cost of inference on each device.

**The familiar campaign still works.** In a separate [uninterrupted run from BIOS](../results/world/forward.json) the planner cleared all ten stages, reached the credits and displayed **THE END** at frame 224,363 with nine lives. The audit verified the ten headings and both ending cards. All 3,244 actions and observations matched the training campaign, as in the earlier [Adapt](../results/stages/adapt-forward.json) and [History](../results/robustness/history-forward.json) audits. This checks that the original behavior was preserved.

**Keep Adapt as the baseline.** The planner took about 5.1 times as long per decision for the same clear count. The [timing measurement](../results/world/latency.json) used one PyTorch CPU thread on an i7-12700K. After 32 warm-up views, a fresh controller processed all 3,244 in-memory clean observations in order. The table reports the median of three full passes divided by 3,244, excluding model loading and emulator steps. Every action matched the reference. The campaign ran concurrently, so the timings are approximate.

## Where planning helped and hurt

The table shows the six positions where the planner's outcome differed from at least one other controller. A number is the emulator frame displaying **LEVEL COMPLETE**. All other starting positions had the same outcome across the four controllers.

| Handoff | History GRU | Adapt | Search disabled | Search enabled |
| --- | ---: | ---: | ---: | ---: |
| Early release +16 | [Death](media/world/history-release-016.png) | [46,501](media/world/adapt-release-016.png) | [42,577](media/world/no-search-release-016.png) | [39,931](media/world/latent-release-016.png) |
| Early release +48 | 44,067 | Death | Death | Death |
| Early release +96 | [Death](media/world/history-release-096.png) | [Death](media/world/adapt-release-096.png) | [Death](media/world/no-search-release-096.png) | [42,225](media/world/latent-release-096.png) |
| Early release +160 | Death | 43,727 | 45,051 | 45,051 |
| Left input +96 | Death | [41,167](media/world/adapt-left-096.png) | Death | [Death](media/world/latent-left-096.png) |
| Left input +160 | Death | 41,529 | 41,529 | 41,529 |

The planner gained four clears and lost one relative to History. Against Adapt it gained early release +96 and lost left input +96. Against its own no-search control, planning changed nine of the 19 action and observation traces. Only early release +96 changed the final result. The planner overruled Adapt's proposed move 93 times in 2,369 decisions on its own paths.

### One decision changed the outcome

All four controllers repeated early release +16 and +96 from power-on with restores disabled. Each of the eight continuations exactly matched its original trace, action count, ending frame and screenshot. The donor played up to the handoff. These checks are separate from the 19 scored starts per model.

At +96 the world model played the same 79 moves with and without planning. At frame 28,977, search chose a rightward jump and sword attack lasting 64 frames. Without search the controller moved left for 16 frames. Two more power-on trials toggled planning **only for that decision** and then continued from the resulting live observations. The two intervention logs have the same prefix hash.

| Search on the 80th decision | Search on every other decision | Moves after handoff | Outcome and frame |
| --- | --- | ---: | --- |
| [Off](../results/world/boot96-no-search.json) | Off | 142 | [Death at 31,355](media/world/no-search-release-096.png) |
| [On](../results/world/swap-no-search.json) | Off | 302 | **[Clear at 43,135](media/world/swap-no-search.png)** |
| [Off](../results/world/swap-latent.json) | On | 113 | [Death at 30,195](media/world/swap-latent.png) |
| [On](../results/world/boot96-latent.json) | On | 282 | **[Clear at 42,225](media/world/latent-release-096.png)** |

On this particular start, changing that decision flipped the outcome in both directions. We selected the example after seeing the difference. It demonstrates how planning could help here and gives no estimate of how often this will happen elsewhere.

### What the planner could consider

The [candidate check](../results/world/candidates.json) independently reconstructs each donor's first move after handoff. It requires the visible history to admit a unique choice under the donor's sampling rule. It compares the full button sequence and duration to the six proposals available to search.

On both stage-one routes the first choice from Adapt matched the donor at every handoff. The agents could still fail later. On stage nine, **only one of seven** donor choices was available to the planner. Five were in the vocabulary but ranked 18th, 47th, 443rd, 456th or 460th. The remaining move was absent from the vocabulary. Other successful moves might exist.

The next experiment should let the world model propose some actions independently of Adapt and vary the timing of those actions. It should also collect more cases where a different input turns a death into a clear. Use fresh donor paths to evaluate those changes, since the failure patterns here are now known.

## What counts as recovery?

A donor reaches a different path through a familiar stage. A fresh controller takes over at a fixed position on that path. After the handoff the controller chooses every move until the emulator displays **LEVEL COMPLETE** for that stage, the character dies, play leaves the stage, or the run exhausts 750 decisions or 50,000 frames. The evaluator rejects any move that would exceed the frame budget. A result transition with no visible heading earns no credit.

The [handoff collector](../hercules/experiments/routes.py) starts from a held-out practice snapshot and verifies the common prefix. It records each position **after** the donor has made the specified move. It requires the donor to reach its previously verified clear frame before admitting the path. The [manifest](../results/world/routes.json) includes the snapshot hashes, starting measurements and timestamps. Each model receives the same nine consecutive images, including the current one. It receives no donor commands, route ID, emulator state, game clock or fault flag. The only restore in a model's test is the initial handoff.

| Path | Donor | Handoff offsets after the first different input | Verified donor clear frame |
| --- | --- | --- | ---: |
| Stage one, early release | Adapt + PPO | 16, 48, 96, 160, 224, 288 | 43,163 |
| Stage one, six frames left | Adapt + PPO | 16, 48, 96, 160, 224, 288 | 41,529 |
| Stage nine, alternate continuation | Branches, seed 1 | 0, 16, 33, 64, 112, 160, 208 | 210,382 |

The first two paths begin with different [stage-one mistakes at step 270](STAGE_RECOVERY.md#repeating-the-stage-one-recoveries-from-power-on). The third begins at step 2,862 and enters a phase absent from the original campaign. Offsets 0 and 33 repeat the [previous stage-nine handoffs](ROBUSTNESS.md#could-the-models-take-over-on-the-other-route). The other 17 are additional starting points.

The [overlap check](../results/world/overlap.json) found that **all nine views were new at 18 handoffs**. At the stage-nine fork itself the current view was new and the eight earlier views were familiar. We checked exact equality against 39,343 distinct grayscale images at 64 × 48 and 13,448 RGB images at 96 × 72. This includes the original campaign, all eight grayscale translations available to Adapt and every image from the new training branches. Adapt's 191 old recovery examples were available only as CNN features. None matched an entire handoff history within absolute and relative tolerances of 0.00001.

Small rendering differences can make an image new by this definition. These are **19 correlated positions on three paths through two familiar stages**. The paths were chosen because a donor could finish them. The results measure takeover. They cannot establish independent discovery of new paths or generalization to unseen levels.

## What the model learns

The [world model](../hercules/agent/world_model.py) uses a compact internal state to predict the consequences of candidate moves. It borrows latent dynamics, action search, return prediction and multi-step training from [EfficientZero V2](https://arxiv.org/html/2403.00564v2). This hybrid uses offline emulator branches for supervision and a short, deterministic search. It omits the paper's sampling-based Gumbel search and online policy improvement loop.

| Component | Role |
| --- | --- |
| Frozen Adapt network, 605,552 parameters | Proposes timed moves from recent grayscale views and supplies visual features. |
| Trainable world model, 3,416,462 parameters | Processes a 96 × 72 RGB view, the last seven CNN feature vectors and the controller's own previous move. At each handoff the previous move is unknown. |
| Latent dynamics | Embed the action family, button mask, hold, lead and duration. A GRU and residual layers predict a new 384-dimensional state. |
| Prediction heads | Predict action scores, reward, remaining return and next visual features. The feature projection provides a training signal. |

**Training.** First learn from the original campaign, ending each target sequence at the independently audited stage heading. Then add [four emulator trials](../hercules/experiments/branches.py) per eligible training position. The new branch collection excludes stages one and nine. The frozen Adapt prior retains its [earlier training history](STAGE_RECOVERY.md#training), including recovery examples on the original stage-nine path. No alternate donor trace or handoff is used to fit or calibrate the model.

The main collection applies one nine-frame input error. It tries Adapt's response, a timing alternative when available, and two other high-scoring moves. A second exercise interrupts a press at eight of the same positions. One of the four responses can finish the original input exactly. Adapt continues each branch from the images it actually receives.

| Training exercise | Positions | Continuations | Clears | Deaths | Limits | Decisions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Nine-frame faults](../results/world/branches.json) | 45 | 180 | 46 | 128 | 6 | 14,752 |
| [Partial moves](../results/world/timing.json) | 8 | 32 | 7 | 25 | 0 | 574 |

In four groups a different first move saved a run that Adapt would have lost. Three came from the interrupted presses. The sample is heavily skewed toward examples of how to lose an existing win.

Rollouts record the observations, executed labels, damage and terminal outcome. Only verified wins supply imitation labels. A confirmed clear gives +1, death gives −1, and other damage costs up to 0.15 per decision. The discount is 0.997 per 60 frames. Timeouts receive no terminal value or ranking target.

The [trainer](../hercules/experiments/world_training.py) unrolls three steps without crossing episode boundaries. In addition to fitting recorded returns it compares successful and fatal actions from identical inputs. It penalizes ranking the fatal move above the successful one. It never rewards matching the clean image or protagonist coordinates. Game measurements provide training targets and evaluation checks only.

The [warm-up](../results/world/warm.json) ran for 12 epochs on 3,242 decisions through the last stage heading. The two ending decisions were omitted from the reward targets. [Six further epochs](../results/world/training.json) used 18,568 decisions, oversampling the first moves and endings of branches. The one-step return estimate ranked the successful move higher in 64 of 69 win/death pairs across 22 training positions. Those pairs contributed to the loss, so this measures training fit.

**Playing.** Start with six candidates from Adapt, reserving a slot for another duration of the leading move when available. Estimate immediate reward plus the discounted value of the next latent state. Keep three candidates, then two, rolling out the learned policy for survivors. Each root receives the mean of its available return estimates. The final score adds 0.35 times the new action log probability and 5 times the imagined return to Adapt's logit. Both weights passed a check preserving all 3,244 clean decisions. The no-search control uses the same checkpoint and candidates but omits simulated rewards and future values. No emulator branches run during inference.

This version retains the 492 timed moves. It can change durations by choosing a different move. Once a move starts it runs to completion.

## Reproduce

Use the [Windows setup](../README.md#watch-the-model), the supplied checkpoints and an unused directory. The preparation step verifies the clean campaign from BIOS. The generated archives, states, images and traces stay local.

```powershell
$root = "runs/world-study"
$ref = "$root/ref"
uv run --frozen python -m hercules.experiments prepare $ref
uv run --frozen python -m hercules.experiments reserve $ref "$root/bank" --workers 3
uv run --frozen python -m hercules.experiments branches $ref "$root/branches" --workers 10
uv run --frozen python -m hercules.experiments branches $ref "$root/timing" --partial
uv run --frozen python -m hercules.experiments world $ref "$root/warm.pt" --epochs 12
uv run --frozen python -m hercules.experiments world $ref "$root/latent.pt" --branches "$root/branches" --timing "$root/timing" --warm-start "$root/warm.pt" --epochs 6 --threads 1
```

To evaluate the included checkpoint, only the preparation and route reservation steps are needed. To test new weights, set `$model` to `"$root/latent.pt"`. Each comparison checks the hashes of the bank's files. The emulator workers require memory and CPU, so reduce `--workers` if necessary.

```powershell
$model = "checkpoints/latent.pt"
uv run --frozen python -m hercules.experiments routes $ref "$root/test" checkpoints/history.pt checkpoints/adapt.pt $model --bank "$root/bank" --workers 4
uv run --frozen python -m hercules.experiments routes $ref "$root/direct" $model --bank "$root/bank" --no-search --workers 4
uv run --frozen python -m hercules.experiments candidates $ref "$root/options.json" $model --bank "$root/bank"
uv run --frozen python -m hercules.experiments routes $ref "$root/boot" checkpoints/history.pt checkpoints/adapt.pt $model --bank "$root/bank" --boot-point release-016 --boot-point release-096 --workers 3
uv run --frozen python -m hercules.experiments routes $ref "$root/boot-direct" $model --bank "$root/bank" --boot-point release-016 --boot-point release-096 --no-search --workers 2
uv run --frozen python -m hercules.experiments routes $ref "$root/once-off" $model --bank "$root/bank" --boot-point release-096 --swap-at 79
uv run --frozen python -m hercules.experiments routes $ref "$root/once-on" $model --bank "$root/bank" --boot-point release-096 --swap-at 79 --no-search
uv run --frozen python -m hercules eval $model "$root/forward" --decisions 3244
uv run --frozen python -m hercules audit $model "$root/forward"
```

The power-on checks play the donor from BIOS with the emulator's restore commands disabled. The evaluator compares all nine live views and the measured start to the original handoff before passing control to the new policy. For the clean audit, optionally append the original `runs/campaign.npz` to compare the full action and observation history.

The optional overlap audit requires the exact archives used for training, including the [original Adapt corrections](STAGE_RECOVERY.md#reproduce). If you retrained the model, point the command at the matching checkpoint and archives. The report and dataset hashes identify the artifacts from each run.

```powershell
uv run --frozen python -m hercules.experiments overlap $ref "$root/overlap.json" $model --bank "$root/bank" --branches "$root/branches" --timing "$root/timing" --corrections runs/robustness/corrections.pt
```
