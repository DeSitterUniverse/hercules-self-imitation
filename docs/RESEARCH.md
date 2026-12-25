# What the Hercules policies learned

A controller can finish the game from power-on and still lose a life one move after another controller hands it the game. The distinction matters when interpreting a perfect record on the default start.

[Training guide](TRAINING.md) · [Campaign audits](RESULTS.md) · [Experiment protocol and results](ROBUSTNESS.md)

## Three different questions

| Question | Test | What happened |
| --- | --- | --- |
| Can a trained controller finish the game? | Start a new Medium game from BIOS with restores disabled. Require all ten visible clears and both ending cards. | The campaign CNN won [5/5 headless games](../results/campaign.json) and [1/1 in the player](../results/player.json). The [two-path CNN](../results/branches.json) won 2/2. The eight games followed two training histories. |
| Can it recover from an unfamiliar input? | Change one move at each of 29 held-out locations, then let the model play. | Of the 52 cases that changed the next view, the CNN recovered in 13. Adding visual memory raised that to 16. |
| Can an empty training archive produce another winner? | Give two searches different seeds and three batches each. | [Both searches](../results/robustness/cold-starts.json) paused in stage one. Neither reached policy training within that budget. |

## How the agent finds examples

The [explorer](../hercules/agent/search.py) tries gamepad inputs from its own emulator snapshots. A failed jump late in a run can be retried from a nearby discovery. That choice draws on [Go-Explore](https://arxiv.org/abs/2004.12919). Separating the explorer from the network that learns its moves follows the idea behind [Expert Iteration](https://arxiv.org/abs/1705.08439).

Training has access to images and read-only game state. The explorer measures movement, pickups, damage and survival. It remembers which actions worked near opponents at similar relative positions. Slow interactions can require multiple moves before a health bar changes. During scrolling sections, keeping several surviving branches gives the trainer more choices when a seemingly safe move leads to a later fall.

The [collector](../hercules/agent/dataset.py) pairs the screen **before** each decision with the move the agent took. A [convolutional neural network](../hercules/agent/policy.py) learns those labels. At play time it receives three 64 × 48 grayscale views. The network has no stage number, timer, coordinates or emulator restore command. The player window displays the chosen buttons and input images after the choice.

## How much history helps

An [offline test](../results/vision.json) repeated the latest image in all three channels. Agreement with the campaign model’s own training moves fell from 3,244 to 1,211. Replacing all three images with blank frames left eight matches. This measures dependence on visual information. It does not tell us whether the agent could survive the next move.

For the [controller experiments](ROBUSTNESS.md#protocol), we changed an input in the emulator itself. We reserved 29 sites across all ten stages and trained on 57 others. The models had seen the clean route at every site. The held-out variables were the error location and duration. Each model faced a delay, early release and wrong direction at every test site. All four saw the same 87 cases.

The baseline had to match both the reference image and measured state on the last three of eight decisions after a visible error. We used the same rule for three additional policies.

| Change to the campaign CNN | Eight-decision recoveries | Clean headless campaign |
| --- | ---: | ---: |
| Original three views | 13/52 | [5/5](../results/campaign.json) |
| Add a gated recurrent unit (GRU) | 16/52 | [1/1](../results/robustness/history-forward.json) |
| Fit the GRU with recovery examples | 16/52 | [1/1](../results/robustness/recovery-forward.json) |
| Fine-tune the original GRU with PPO | 16/52 | [1/1](../results/robustness/ppo-forward.json) |

The [recurrent head](../hercules/agent/temporal.py) adds information from six preceding feature vectors. It can use up to nine views. All three gains came after wrong-direction inputs, one each in stages 1, 3 and 6. The [paired trials](../results/robustness/paired.json) share starting points within a deterministic game, so a three-case gain is limited evidence.

The [recovery search](../results/robustness/corrections.json) contributed 191 new examples at 18 locations. In every retained recovery, the original follow-up moves worked from a changed screen history. The agent got more examples of familiar responses. It did not discover a new first response in that sample.

The [PPO run](../results/robustness/ppo.json) used 1,234 sampled decisions over eight updates. It fine-tuned the GRU using [clipped policy updates](https://arxiv.org/abs/1707.06347) and [generalized advantage estimation](https://arxiv.org/abs/1506.02438). The reward favored returning to the familiar path. In a [64-decision test from power-on](../results/robustness/power-on.json), only PPO survived a particular stage-one delay. It finished with 26 health and matched none of the 64 reference states. A strict path comparison can miss a useful alternative. One trial cannot establish that PPO generally improves survival.

## What happened on an unfamiliar route

The two learned paths share 2,862 decisions. The [handoff test](../results/robustness/transfer.json) used the two-path controller to take the other route through stage nine. We gave each recipient the same game snapshot and eight preceding images.

- After the first different move, all four single-route policies lost a life on their first decision. The two-path controller cleared the stage in 262 decisions.
- At the first unfamiliar phase, the single-route policies lasted four to six decisions before a life loss. The two-path controller cleared in 229.

The two successful controls reached the same score screen. These are local tests of a particular route. Training on both routes also changed the action vocabulary, so the experiment cannot isolate which training difference mattered most.

## Why a local recovery can fail later

The [first composed dataset](../results/robustness/variation.json) combined 18 variations across eight stages. Each returned to the same three final color observations and measured game states after a short trial. The CNN classified every training example correctly. In [actual play](../results/robustness/variation-forward.json), it cleared three stages and lost six lives in stage four.

Two checks helped explain the gap.

1. In [15 of the 18 cases](../results/robustness/matched.json), some bytes in main memory still differed from the clean run.
2. Replaying each variation separately with the original follow-up controls produced [four later visual differences](../results/robustness/drift.json) within 96 decisions. One stage-four difference reappeared after 23 decisions. All four had failed the memory check.

Keeping only the three exact memory matches yielded a [new CNN that finished](../results/robustness/matched-forward.json). Its pad inputs differed from the original on 21 frames. All ten clear screens appeared at the original times. This is a small variation on a known route. Main memory does not contain the entire emulator state, and filtering also reduced the number of changes from 18 to three.

## Can the search start over?

The original campaigns grew across multiple search batches while the explorer was under development. In the [cold-start tests](ROBUSTNESS.md#starting-without-demonstrations), seeds 37 and 79 accumulated roughly 914,000 and 757,000 search frames respectively. Both stopped in stage one.

One issue was how early the search judged an interaction. The [revised explorer](../hercules/agent/recover.py) tries moving back to the obstruction to see whether it can now pass. It also gives all four follow-up patterns a chance within its retry budget. Retesting the two saved positions helped seed 79 extend its path from 133 to 291 decisions. Seed 37 remained blocked. These positions informed development, so the next reliability test needs new seeds.

## Following mistakes through stage completion

The [stage completion study](STAGE_RECOVERY.md) extends the local comparison to the end of each stage. It starts with History, tests a GRU trained on shifted camera views and repeats PPO with a larger sample. The study separates original errors from pure direction reversals and checks selected recoveries from BIOS. It also runs fresh searches under a frame cap.

## Experiments still to run

The following ideas are proposals. The measurements above come from the implementation in this repository.

- **Compare discovery strategies under a fixed budget.** Extend the [two new searches](STAGE_RECOVERY.md#search-from-an-empty-archive) to more seeds and larger budgets. Compare visit counts with [width-based planning](https://arxiv.org/abs/2101.06177) or [uncertainty-guided search](https://arxiv.org/abs/2603.22273). Test whether adaptive allocation across short and long rollouts, as in [Agent57](https://arxiv.org/abs/2003.13350), earns its cost.
- **Find actions that matter.** Compare neutral and active inputs from the same snapshots. Use [contingency-aware exploration](https://arxiv.org/abs/1811.01483) or [Never Give Up](https://arxiv.org/abs/2002.06038) as baselines. Test [learned action sequences](https://arxiv.org/abs/1910.02876) only when several independent branches support them.
- **Teach different responses.** Start practice near failures and move earlier as the agent improves, following the idea of a [backward curriculum](https://arxiv.org/abs/1812.03381). Search from states the policy actually visits, following [DAgger](https://arxiv.org/abs/1011.0686). Track whether any new response reaches a later clear. [Hindsight experience replay](https://arxiv.org/abs/1707.01495) suggests a way to retain progress toward shorter goals.
- **Score progress as well as agreement.** Compare equal numbers of changes with and without the memory filter. Hold out routes, repeat disturbances from power-on and measure later stage clears alongside exact recovery. The [Arcade Learning Environment evaluation study](https://arxiv.org/abs/1709.06009) discusses why testing only a fixed start can be misleading.
