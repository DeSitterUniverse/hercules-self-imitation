# GPU planning and recovery on unfamiliar paths

Campaign on CPU is still the default. The [Campaign](../checkpoints/campaign.pt), [Adapt](../checkpoints/adapt.pt) and [V1](../checkpoints/latent.pt) checkpoints also run on Windows DirectML. V1 cleared three more starts than Campaign in this comparison. It still failed a start that Campaign solved.

## Stage completion

| Controller | [Original paths](../results/world/routes.json) | [Additional paths](../results/directml/fresh-routes.json) | [Interrupted presses](../results/directml/mid-routes.json) | Total |
| --- | ---: | ---: | ---: | ---: |
| Campaign | [7 / 19](../results/directml/old-campaign.json) | [12 / 12](../results/directml/fresh-campaign.json) | [1 / 12](../results/directml/mid-campaign.json) | **20 / 43** |
| Adapt | [8 / 19](../results/directml/old-adapt.json) | [12 / 12](../results/directml/fresh-adapt.json) | [2 / 12](../results/directml/mid-adapt.json) | **22 / 43** |
| V1 with search | [8 / 19](../results/directml/old-latent.json) | [12 / 12](../results/directml/fresh-latent.json) | [3 / 12](../results/directml/mid-latent.json) | **23 / 43** |

Each start comes from a successful playthrough by another controller. The evaluator restores that position once and supplies nine views. The agent receives no donor commands, stage number, game memory or clock. The emulator then runs forward until a visible **LEVEL COMPLETE**, a death, a stage exit or a limit of 750 decisions or 50,000 frames. A timeout counts as a failure.

The [original study](WORLD_MODEL.md) used two stage-one recoveries and a different route through stage nine. The additional paths start after four- and eight-frame delays at a later stage-one position and a twelve-frame wrong turn late in stage nine. The interrupted tests return control partway through a button press on each original path. The donor also finishes each split input to confirm that the stage can still be cleared.

The 43 positions share six paths in two familiar stages. They are correlated, and the models have already seen the clean campaign. All three solved the twelve additional starts. All three failed every handoff along the alternate stage-nine path, including four interrupted presses. The gains are concentrated in stage one.

**A specific recovery.** At `mid-release-144`, Campaign died and Adapt exhausted the frame budget. V1 cleared the stage in 233 moves. A [replay from BIOS](../results/directml/boot-mid-latent.json) reproduced the [clear at frame 42,311](media/world/latent-mid-release-144.png). V1 also lost two starts Adapt cleared, `left-096` and `mid-left-080`.

## Verification

Four fresh games started from BIOS with restores disabled. The [default CPU player](../results/directml/default.json), [GPU Campaign](../results/directml/campaign.json), [GPU Adapt](../results/directml/adapt.json) and [GPU V1](../results/directml/latent.json) each displayed ten stage headings, credits and **THE END** at frame 224,363 with nine lives. All 3,244 actions and views matched the training campaign. These runs verify that the original behavior survived the changes.

The 129 GPU handoffs matched the corresponding CPU runs over 12,896 actions and 765,413 frames. The [report tests](../tests/test_directml_reports.py) compare hashes of the inputs, observation and action sequences, and final screenshots. The CPU comparison uses the original [Adapt](../results/world/adapt.json) and [V1](../results/world/latent.json) reports for the first 19 starts, alongside [seven more control reports](../results/directml/cpu).

Separate power-on checks also verified [V1's early-release recovery](../results/directml/boot-latent.json) and [Adapt's stage-one responses](../results/directml/boot-adapt.json). Adapt finished the clean, delayed and early-release attempts and died after the wrong direction. These checks do not add to the table.

## Inference cost

On an Intel Core i7-12700K and AMD Radeon RX 6700 XT, the [profile](../results/directml/profile.json) measured the following median times per decision.

| Controller | CPU | DirectML | Speedup |
| --- | ---: | ---: | ---: |
| Campaign | 0.545 ms | 0.256 ms | 2.13× |
| Adapt | 0.898 ms | 0.420 ms | 2.14× |
| V1 with search | 4.988 ms | 1.042 ms | 4.79× |

Each measurement used one PyTorch CPU thread, 32 warm-up decisions and three passes over the first 512 clean views. Timing excludes model loading, graph compilation, emulator steps and display. Actual game speed also depends on emulation. For each controller the devices agreed on all 512 actions and the first choice at all 43 handoffs. In a separate placement check, ONNX Runtime 1.24.4 attributed every profiled graph node to DirectML.

The GPU option requires the `gpu` extra and a compatible Windows x64 adapter. DirectML runs the visual network and any recurrent head. For V1 it also runs the image encoder, dynamics, reward and value estimates, and candidate selection at all three search depths. ONNX Runtime uses adapter 0 with CPU fallback disabled. The emulator, image preparation, history bookkeeping and training remain on CPU. Workers share compiled sessions and serialize access to the adapter. Each controller retains its own history.

## Reproduce

Follow the [Windows x64 setup](../README.md#watch-the-model). Select an unused directory. The commands below prepare local emulator states from the supplied checkpoints, run the paired stage tests and compare CPU and GPU inference.

```powershell
$root = "runs/directml"
$ref = "$root/ref"
$models = "checkpoints/campaign.pt", "checkpoints/adapt.pt", "checkpoints/latent.pt"
uv run --frozen --extra gpu python -m hercules.experiments prepare $ref
uv run --frozen --extra gpu python -m hercules.experiments reserve $ref "$root/old"
uv run --frozen --extra gpu python -m hercules.experiments reserve $ref "$root/fresh" --fresh
uv run --frozen --extra gpu python -m hercules.experiments reserve $ref "$root/mid" --interrupted
foreach ($bank in "old", "fresh", "mid") {
    uv run --frozen --extra gpu python -m hercules.experiments routes $ref "$root/cpu-$bank" @models --bank "$root/$bank" --workers 4
    uv run --frozen --extra gpu python -m hercules.experiments routes $ref "$root/gpu-$bank" @models --bank "$root/$bank" --workers 4 --gpu
}
uv run --frozen --extra gpu python -m hercules.experiments profile $ref "$root/profile.json" @models --bank "$root/old" --bank "$root/fresh" --bank "$root/mid"
```

To repeat the power-on checks, keep the same reference and route folders. For each handoff the donor plays from BIOS. The evaluator verifies all nine rendered views and the measured game state before switching controllers.

```powershell
uv run --frozen --extra gpu python -m hercules.experiments stages $ref "$root/boot-adapt" checkpoints/adapt.pt --gpu --boot-step 270
uv run --frozen --extra gpu python -m hercules.experiments routes $ref "$root/boot-v1" checkpoints/latent.pt --gpu --bank "$root/old" --boot-point release-096
uv run --frozen --extra gpu python -m hercules.experiments routes $ref "$root/boot-mid" checkpoints/latent.pt --gpu --bank "$root/mid" --boot-point mid-release-144
uv run --frozen --extra gpu python -m hercules play --headless --folder "$root/default"
uv run --frozen --extra gpu python -m hercules audit checkpoints/campaign.pt "$root/default"
foreach ($model in $models) {
    $name = [IO.Path]::GetFileNameWithoutExtension($model)
    uv run --frozen --extra gpu python -m hercules play --gpu --headless --model $model --folder "$root/$name"
    uv run --frozen --extra gpu python -m hercules audit $model "$root/$name"
}
```

Append the original `runs/campaign.npz` to an audit command to compare every action and view with training. The archive stays local. The optional `uv run --frozen python -m hercules.experiments practice $ref "$root/practice"` command collects short timing variations and paired outcomes on training windows outside stages one and nine. Its data is separate from the shipped V1 training set.
