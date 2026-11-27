# Run a hyperparameter sweep

This guide shows how to run a W&B sweep.
Optuna samples the hyperparameters, and each trial runs as an independent job.
A local `sqlite` database records the trials. To move a sweep to a different platform, copy the sweep directory.

## Prerequisites

Do the [training prerequisites](train.md#prerequisites).

## 1. Define the search space

Create a search-space YAML file, for example `example.sweep.yaml`:

```yaml
name: example
sampler: tpe
seed: 0
parameters:
  train.optimizer.lr:
    type: float
    low: 1.0e-5
    high: 1.0e-2
    log: true
  loss.delta:
    type: float
    low: 0.1
    high: 2.0
```

| Key | Description |
|-----|-------------|
| `sampler` | The Optuna sampler: `gp`, `qmc`, `random` or `tpe` |
| `seed` | The random seed of the sampler (default `0`) |
| `parameters` | Hydra override paths, the same as for `cryocast train key=value` |

Each parameter has one of these types:

| Type | Keys |
|------|------|
| `float` | `low`, `high`, and optionally `log: true` or `step`. You cannot use `step` with `log: true`. |
| `int` | `low`, `high`, and optionally `log: true` or `step`. With `log: true`, `step` must be `1` (the default). |
| `categorical` | `choices: [...]` |

The sweep minimises the best `validation_loss` of each trial, from the checkpoint callback of the training run.
You cannot change this metric.

## 2. Create the sweep

Run this command:

```bash
uv run cryocast sweep initialise --sweep-yaml example.sweep.yaml --config-name baseline/cnn_unet_cnn
```

!!! note
    `--sweep-yaml` is a file path, relative to your current directory or absolute.
    `--config-name` is relative to `cryocast/config/`.

The command checks each parameter against the config. If a parameter path is not in the config, the command raises a `ValueError`.
Then it creates a W&B sweep and the directory `<base_path>/sweeps/<sweep_id>`, which contains these files:

| File | Contents |
|------|----------|
| `model_config.yaml` | The base CryoCast config |
| `optuna.yaml` | The sweep config |
| `optuna.db` | The record of the local trials |
| `sampler.pkl` | The state of the Optuna sampler |
| `sampler.pkl.lock` | The lock file that controls concurrent access to `sampler.pkl` |

## 3. Run a trial

Run this command:

```bash
uv run cryocast sweep trial --sweep-path <sweep-directory>
```

Each command runs one trial of the W&B sweep.
To run more trials in the same search space, run the command again.
To change the search space, create a new sweep.

`sweep trial` also accepts `--multistage` and `--checkpoint-dir`, with the same effect as for [`train`](train.md).
With `--checkpoint-dir`, the trial uses the parameter values of the stopped run.
If the trial runs out of GPU memory, Optuna records the trial as pruned.

## 4. Check the results in W&B

Each trial makes a W&B run in the `train` project.
The W&B sweep page compares all the runs in the sweep.

![W&B sweep](../assets/wandb-sweep.png)

## 5. Show the best trial

Run this command:

```bash
uv run cryocast sweep summarise --sweep-path <sweep-directory>
```

The command reads the local Optuna study, so it does not need a W&B connection.
It shows the number of trials in each state, and the value and parameters of the best trial.
If two or more completed trials have different values, it also shows an estimate of the importance of each parameter.
