# Commands

Run `uv run cryocast <command> --help` to see all the options for a command.

!!! note
    Most commands take `--config-name` and Hydra overrides. The default config is `sample`.
    To use your local config, give `--config-name <name>.local`. Refer to [Configuration](configuration.md).

## `datasets create`

```bash
uv run cryocast datasets create
```

This command downloads the datasets in the config. The default config gives small sample datasets that fit on a personal computer.
To download ERA5 data, you must have a [CDS account](https://cds.climate.copernicus.eu/how-to-api).

If a download stops, run the command again. Anemoi records the date groups that it downloaded, and continues from there.
To download the datasets again, give `--overwrite`.

To make the synthetic dataset, use the `synthetic` config:

```bash
uv run cryocast datasets create --config-name synthetic
```

## `datasets inspect`

```bash
uv run cryocast datasets inspect
```

This command shows the properties of each dataset. Give `--verbose` to also show statistics for each variable.

## `datasets plot`

```bash
uv run cryocast datasets plot --dataset samp-sicsouth-osisaf-25p0km-2020-2024-24h-v1 --timestep 0
```

This command plots one timestep of a downloaded dataset. It writes one PNG for each variable to `${base_path}/data/input_plots/<dataset>/`.

| Option | Default | Description |
| --- | --- | --- |
| `--dataset` | All datasets | The name of one dataset in the config |
| `--timestep` | `0` | The index of the timestep to plot |
| `--video` | Off | Make one animation for each variable, not a static plot |
| `--n-steps` | `10` | The number of timesteps in the animation |

## `datasets masks`

```bash
uv run cryocast datasets masks
```

This command makes the land masks and the active grid-cell masks for each dataset. Give `--overwrite` to make them again.

## `train`

The `train` command logs to [Weights & Biases](https://docs.wandb.ai/models/quickstart) (W&B). Make an API key, then give it to W&B:

```bash
export WANDB_API_KEY=<your_api_key>
uv run wandb login
```

Train a model:

```bash
uv run cryocast train
```

Checkpoints go to `${base_path}/training/wandb/run-<date>-<id>/checkpoints/`.
If no W&B logger is active, the run directory is `${base_path}/training/local/run-<date>-<id>/`.

| Option | Description |
| --- | --- |
| `--multistage` | Train an `EncodeProcessDecode` model in stages: encoders, decoder, processor, then finetune. Refer to [Train in stages](../how-to/train-multistage.md) |
| `--checkpoint-dir` | Continue from the checkpoints in this directory. Without `--multistage`, the directory must contain a `last*.ckpt` file. With `--multistage`, CryoCast loads each stage that has a checkpoint and does not train it again |

For a full procedure, refer to [Train a model](../how-to/train.md).

??? warning "macOS: MPS fallback"
    CryoCast sets `PYTORCH_ENABLE_MPS_FALLBACK=1` when it starts. If a run stops with an MPS error, set the variable before Python starts:

    ```bash
    PYTORCH_ENABLE_MPS_FALLBACK=1 uv run cryocast train
    ```

### Run without W&B upload

To keep the W&B data on your computer and not upload it, use one of these commands:

```bash
uv run cryocast train reporting.loggers.wandb.offline=true
WANDB_MODE=offline uv run cryocast train
```

The `synthetic` config does not use W&B. It writes metrics and plots to `${base_path}/report`:

```bash
uv run cryocast train --config-name synthetic
```

## `evaluate`

```bash
uv run cryocast evaluate --checkpoint PATH_TO_A_CHECKPOINT
```

| Option | Description |
| --- | --- |
| `--checkpoint` | The checkpoint to evaluate. This option is mandatory |
| `--save-predictions` | Write the denormalised predictions for the test period to `files/predictions.nc` in the run directory. Evaluation must use a single process. `data.split.test` sets the dates |
| `--save-layer` | Save the output of a model submodule for each batch, for example `processor.conv1`. Give the option one time for each layer |

The `evaluate.callbacks.media_logging` config controls the plots. For example, to also plot the input data:

```bash
uv run cryocast evaluate --checkpoint PATH_TO_A_CHECKPOINT evaluate.callbacks.media_logging.make_input_plots=true
```

To change the style, the animation or the lead times of the static images, override keys in `evaluate.callbacks.media_logging.plot_spec`.

For a full procedure, refer to [Evaluate a model](../how-to/evaluate.md).

## `sweep`

| Command | Description |
| --- | --- |
| `sweep initialise --sweep-yaml <file>` | Make a W&B sweep and a local Optuna study directory. Each trial samples its hyperparameters when it starts |
| `sweep trial --sweep-path <directory>` | Run one trial of the sweep. This command also takes `--multistage` and `--checkpoint-dir` |
| `sweep summarise --sweep-path <directory>` | Show the number of completed trials, and the value and hyperparameters of the best trial. This command does not need W&B |

```bash
uv run cryocast sweep initialise --sweep-yaml example.sweep.yaml --config-name baseline/cnn_unet_cnn
uv run cryocast sweep trial --sweep-path <sweep directory>
uv run cryocast sweep summarise --sweep-path <sweep directory>
```

For a full procedure, refer to [Run a hyperparameter sweep](../how-to/sweeps.md).

## `checkpoint upgrade`

```bash
uv run cryocast checkpoint upgrade PATH_TO_A_CHECKPOINT [PATH_TO_ANOTHER_CHECKPOINT ...]
```

This command upgrades checkpoints from older versions of CryoCast, or from its predecessor icenet-mp, so that CryoCast can load them safely.
It also upgrades the `files/model_config.yaml` file of the run. The changes are:

- It replaces references to `icenet_mp`.
- It converts the old `predict` settings into `variables` and `window` settings.
- It moves the output settings (`mask_type`, `restrict_range*` and `skip_connection`) and the learned skip-connection weights from the decoder to the finaliser.
- It moves the encoder weights into `encoders`.

Before it changes a file, the command copies the file to `<name>.bak`. It does not overwrite a backup that exists.
The command does not change files that are already up to date, so you can upgrade a checkpoint more than one time.
If an upgraded checkpoint still contains objects that are not safe to load, the command does not change its files.
If the command cannot upgrade a checkpoint, it continues with the other checkpoints. At the end, it stops with an error.

!!! warning "Upgrade only checkpoints that you trust"
    Do not use `--trust` for files from an unknown source.
    A checkpoint that is not safe to load can run arbitrary code when the command upgrades it.
    The command does not upgrade such a checkpoint unless you give `--trust`:

    ```bash
    uv run cryocast checkpoint upgrade --trust PATH_TO_A_TRUSTED_CHECKPOINT
    ```

## `feature-importance`

```bash
uv run cryocast feature-importance
```

This command fits one Random Forest. The forest predicts the training target from the spatial and temporal mean of each input variable.
The command then shows the input variables in order of the built-in feature importance of the forest.
The result shows which inputs the data supports. It does not measure the quality of a model.
The variables of the target group are also features. They are usually at the top of the list, because the previous target value is usually the best predictor.
