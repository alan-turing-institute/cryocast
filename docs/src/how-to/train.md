# Train a model

This guide shows how to train a full model in one stage, and how to resume a run that stopped.
Single-stage training is the default and works for all model architectures.
To train an `EncodeProcessDecode` model one component at a time, see [Train a model in multiple stages](train-multistage.md).

!!! note "Processors that calculate their loss in latent space"
    Some processors, for example `DiffusionProcessor`, calculate their loss in latent space.
    For these processors, single-stage training needs `loss_weights.reconstruction` or `loss_weights.prediction` above `0`.
    If both weights are `0` (the class default), training raises a `ValueError`.
    The diffusion model configs set both weights to `1.0`.
    For more information, see [Loss in latent space](add-a-processor.md#loss-in-latent-space).

## Prerequisites

- [Install](../user-guide/installation.md) CryoCast.
- Get a [Weights & Biases account](https://docs.wandb.ai/models/quickstart) and log in, as shown in the [`train` command reference](../user-guide/commands.md#train).

## 1. Get data

On a shared platform, the datasets are already on shared storage.
The supported platforms are `azure`, `baskerville`, `isambardai`, `jasmin` and `spark`.
Go to [step 2](#2-create-a-local-config).

On a local machine, download the data with [`datasets create`](../user-guide/commands.md#datasets-create).

## 2. Create a local config

Create the file `cryocast/config/<your-name>.local.yaml`:

```yaml
defaults:
  - base
  - _self_

base_path: /path/to/your/data
```

On a shared platform, do not set `base_path`.
Add the `platform` override to the command in [step 3](#3-run-training) instead.

To change the dataset or the model, see [Configuration](../user-guide/configuration.md).

To use the config of an earlier run, download **Files > `model_config.yaml`** from the W&B run page.
Save it as your local config, then change `base_path` for your machine.

## 3. Run training

Run this command:

```bash
uv run cryocast train --config-name <your-name>.local
```

On a shared platform, add the `platform` override:

```bash
uv run cryocast train --config-name <your-name>.local platform=isambardai
```

### Training settings

The `train` section of the config controls training.
These are the default values of the settings that users change most frequently:

```yaml
train:
  optimizer:
    lr: 5.0e-3
    weight_decay: 1.0e-2
  scheduler:
    T_max: ${..trainer.max_epochs}
    eta_min: 1.0e-6
  trainer:
    max_epochs: 50
    accelerator: auto
```

The `finaliser` section of the model config controls the model output.
For `ddpm`, which has no decoder, these keys are at the top level of the model config.

| Key | Values | Effect |
|-----|--------|--------|
| `mask_type` | `active`, `land`, `none` | `active` sets land cells and cells that never have sea ice to zero. `land` sets only land cells to zero. `none` (or `null`) applies no mask. |
| `restrict_range` | `sigmoid`, `clamp`, `tanh`, `none` | Keeps the output in the range 0 to 1. Most model configs use `sigmoid`. The class default is `none`. |

An unknown value for either key raises a `ValueError`.

`datasets create` makes the mask files for datasets that have a mask postprocessor, for example the OSISAF and SSMIS datasets.
CryoCast finds the masks from `base_path`.
If you request a mask that does not exist, the model build raises a `FileNotFoundError`.

To change how the model advances the forecast over the lead times, see [Forecast rollout](../user-guide/forecast-rollout.md).

## 4. Find the checkpoints

CryoCast saves the checkpoints in this directory:

```
<base_path>/training/wandb/run-<date>-<id>/checkpoints/
```

The directory contains the checkpoint with the best `validation_loss` and `last.ckpt`, which is the most recent epoch.
Give a checkpoint to [`evaluate`](evaluate.md) to evaluate the model.

### Resume a run that stopped

To resume a run, give its checkpoint directory to `--checkpoint-dir`:

```bash
uv run cryocast train --config-name <your-name>.local --checkpoint-dir <run-dir>/checkpoints
```

CryoCast loads the model, optimiser, scheduler, epoch and step from `last.ckpt`, or from the `last-vN.ckpt` file with the highest `N`.
If the directory has no `last*.ckpt` file, the command raises a `FileNotFoundError`.

The model, `variables` and `window` settings come from the checkpoint, but `window.batch_size` does not.
All other settings come from your config, so use the same config and overrides as the original run.

## 5. Check the results in W&B

When training starts, the run appears in the W&B project `train` under the `turing-seaice` entity at [wandb.ai](https://wandb.ai).

| Panel | Contents |
|-------|----------|
| `train_loss` / `validation_loss` | The loss for each epoch. Compare the two curves to find divergence or overfit. |
| `train_{metric}_mean` / `validation_{metric}_mean` | The mean of each metric for each epoch. |
| `{metric}_per_forecast_day` | Each metric for each lead time, logged at the end of the run. It shows where skill decreases at longer lead times. |

To compare runs, show them on the same chart, or group them by config keys such as `model` or `data`.
