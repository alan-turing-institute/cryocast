# Evaluate a model

This guide shows how to evaluate a trained checkpoint, save the predictions and find the results.
For all the options of the command, see the [`evaluate` command reference](../user-guide/commands.md#evaluate).

## Prerequisites

- [Install](../user-guide/installation.md) CryoCast.
- Get a trained checkpoint.

## 1. Get a checkpoint

To use a checkpoint from your own training run, see [Find the checkpoints](train.md#4-find-the-checkpoints).
After [multistage training](train-multistage.md), use the `finetune.*.ckpt` checkpoint.

There are also pre-trained checkpoints on the shared storage of the HPC platforms.
Ask a team member for the path.

!!! note "Diffusion checkpoints and timestep zero"
    The first diffusion timestep (`t=0`) now uses the same noise coefficients in forward corruption and in the velocity target.
    Older weights still load. With the same weights and random state, the samples do not change.
    Training and resumed training can change, because the corrected noisy input applies when `t=0` occurs.
    This change is a mathematical correction. It is not evidence of better forecasts.
    Use a checkpoint only with the beta schedule that it was trained with.
    The change of the short linear-chain schedule is in [#591](https://github.com/alan-turing-institute/cryocast/pull/591).

## 2. Create a local config

If you do not have a local config, create one.
For the procedure, see [Train a model](train.md#2-create-a-local-config).

CryoCast uses the model, `variables` and `window` settings that are stored with the checkpoint, except `window.batch_size`.
All other settings, for example `data` and `evaluate`, come from your config and overrides.

## 3. Run the evaluation

Run this command:

```bash
uv run cryocast evaluate --config-name <your-name>.local --checkpoint PATH_TO_CHECKPOINT
```

### Change the plots

The `evaluate.callbacks.media_logging` section controls the plots.

| Key | Default | Effect |
|-----|---------|--------|
| `make_static_plots` | `true` | Make static images of the forecast. |
| `make_video_plots` | `true` | Make videos of the forecast. |
| `make_input_plots` | `false` | Also plot the raw input data, as static images, videos or both. |

For example, to stop the videos, add this to your local config:

```yaml
evaluate:
  callbacks:
    media_logging:
      make_video_plots: false
```

### Save the predictions as NetCDF

Add `--save-predictions` to write the predictions for the test period to a NetCDF file:

```bash
uv run cryocast evaluate --config-name <your-name>.local --checkpoint PATH_TO_CHECKPOINT --save-predictions
```

CryoCast writes the file during the evaluation, so it does not keep all the predictions in memory.
The file is `files/predictions.nc` in the run directory. W&B also shows it under **Files**.

| Contents | Description |
|----------|-------------|
| Coordinates | `forecast_reference_time`, `lead_time`, `valid_time`, latitude and longitude |
| One variable for each target | The prediction, in the scale of the source data. Sea-ice concentration is `ice_conc`, with CF `sea_ice_area_fraction` metadata. |
| `<target>_observed` | The ground truth for each target, for example `ice_conc_observed` |
| `land_mask`, `active_mask` | Static masks on the `(y, x)` grid, if the target dataset has masks. `1` is ocean or active, `0` is land or inactive. |

Masked models output zero on land. Use the masks to tell land from open water.

The file size increases with `n_forecast_steps`. For a 90-day forecast, refer to [Prediction file size](../user-guide/forecast-rollout.md#prediction-file-size).

The export uses the date ranges in `data.split.test`. Do not run a separate prediction pass.

To export a shorter period, change `data.split.test`.

The export supports only one process.
If the evaluation uses more than one device, add the override `train.trainer.devices=1`.
`evaluate.trainer` copies `train.trainer`, so this override applies to the evaluation.

## 4. Check the results in W&B

When the evaluation is complete, the run appears in the W&B project `evaluate` under the `turing-seaice` entity at [wandb.ai](https://wandb.ai).

| Key | Contents |
|-----|----------|
| `output_static` | Static images of the forecast at the first and last lead times |
| `output_video` | Videos of the forecast |
| `input_static` | Static images of the raw input data, if `make_input_plots: true` |
| `input_video` | Videos of the raw input data, if `make_input_plots: true` |
| `Custom Charts` | Each metric for each forecast day |

Two plot settings select the lead times of the static images:

| Setting | Default |
|---------|---------|
| `show_first_lead` | `true` |
| `show_last_lead` | `true` |

Training and evaluation use the same defaults.
The static input images (`input_static`) use the same lead times.

To change a setting, override it on the command line.
For training runs, use `train` in place of `evaluate`:

```bash
uv run cryocast evaluate ... ++evaluate.callbacks.media_logging.plot_spec.show_first_lead=false
```

If `make_static_plots` is `true`, set at least one of the two settings to `true`.
If not, the callback stops with a `ValueError`.

The charts and the videos show different views of the same evaluation:

- The `Custom Charts` show the mean of each metric over all start dates in the evaluation period, for each forecast day. For example, the value at day 3 is the mean skill 3 days after each start date.
- The videos show the full forecast for a small number of start dates. These are spaced equally across the evaluation period. Each video has one frame for each forecast step, for example 7 frames when `n_forecast_steps` is 7.

Use the charts to find how skill decreases with lead time.
Use the videos to examine some example forecasts.
