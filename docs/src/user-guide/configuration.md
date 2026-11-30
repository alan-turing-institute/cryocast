# Configuration

CryoCast uses [Hydra](https://hydra.cc/) configs in `cryocast/config/`.
All commands start from `base.yaml`. The [reference configuration](../api/config.md) shows the full default config.

## Your local config file

Make a file `cryocast/config/<name>.local.yaml`. Git ignores files with the `.local.yaml` suffix.
Inherit from `base` and change only the values that you need:

```yaml
defaults:
  - base
  - _self_

base_path: /local/path/to/my/data
```

Give the name of your config to each command. Include `.local` and do not include `.yaml`:

```bash
uv run cryocast <command> --config-name <name>.local
```

Without `--config-name`, commands use `sample.yaml`.

You can also change values on the command line:

```bash
uv run cryocast <command> ++base_path=/local/path/to/my/data
```

## Config groups

`base.yaml` selects one option from each config group. Each option is a YAML file in `cryocast/config/<group>/`.

| Group | Default | Contents |
| --- | --- | --- |
| `data` | `sample_south` | The datasets and the train/validation/test split |
| `variables` | `sic-osisaf` | The input and target variables |
| `window` | `forecast-3-history-2` | The number of history steps and lead times. Refer to [Forecast rollout](forecast-rollout.md) |
| `model` | `quick_test` | The model architecture |
| `loss` | `amse` | The loss function. Refer to [Loss functions](loss-functions.md) |
| `train` | `default` | The trainer, optimiser and scheduler |
| `evaluate` | `default` | The evaluation callbacks |
| `reporting` | `default` | The loggers and metrics |
| `random` | `default` | The random seed and the deterministic mode |
| `platform` | `default` | The `base_path` for the platform |

To select a different option, put an override in your local config, or give `<group>=<option>` on the command line.

## Models

The `quick_test` model has naive linear encoders, a small UNet processor and a naive linear decoder.
Use it only for quick tests.

To use a different model, override the `model` group. You can also change model parameters:

```yaml
defaults:
  - base
  - override /model: cnn_unet_cnn
  - _self_

model:
  processor:
    start_out_channels: 32

base_path: /local/path/to/my/data
```

The configs in `cryocast/config/baseline/` set all the options for one model.
For example, `baseline/persistence` and `baseline/climatology` set the `train` and `model` groups for the persistence and climatology baselines:

```bash
uv run cryocast train --config-name baseline/persistence
```

## Platforms

The `platform` group sets `base_path` to the shared data directory on each system.

| Platform | `base_path` |
| --- | --- |
| `default` | `../base` |
| `azure` | `/srv/cryocast/` |
| `baskerville` | `/bask/projects/v/vjgo8416-ice-frcst/shared/base/` |
| `isambardai` | `/projects/public/u6iz/shared/base/` |
| `jasmin` | `/gws/ssde/j25b/turing_environment/projects/cryocast/` |
| `spark` | `/srv/cryocast/` |

For example, to use the full Arctic datasets on Isambard-AI:

```bash
uv run cryocast <command> --config-name <name>.local platform=isambardai data=full_north
```

## Datasets

The `data` group selects the datasets and the split.

| Option | Datasets |
| --- | --- |
| `sample_south` | Antarctic samples of Argo, OSI SAF and ERA5 data, 2020 to 2024 |
| `sample_north` | Arctic samples of Argo, OSI SAF and ERA5 data, 2020 to 2024 |
| `full_south` | Antarctic Argo, OSI SAF and ERA5 data, full period |
| `full_north` | Arctic Argo, OSI SAF and ERA5 data, full period |
| `synthetic` | A synthetic global dataset |
| `demo`, `nbsample` | Small datasets for the demo and the notebooks |

Each dataset has a file in `cryocast/config/data/datasets/`.
The dataset name encodes its properties. Refer to `cryocast/config/data/datasets/naming_convention.txt`.

To use a different set of datasets, make a file `cryocast/config/data/<name>.local.yaml`:

```yaml
defaults:
  - allow_missing: default
  - datasets:
    - samp_floatsouth_argo_25p0km_2020_2024_24h_v3
    - samp_sicsouth_osisaf_25p0km_2020_2024_24h_v1
    - samp_weathersouth_era5_25p0km_2020_2024_24h_v4
  - split: sample_dataset
  - _self_
```

Then select it in your local config:

```yaml
defaults:
  - base
  - override /data: <name>.local
  - _self_
```

## Variables

The `variables` group selects the input and target variables.
Give the variables for each dataset group. The `group_as` key in each dataset file sets its dataset group.

```yaml
variables:
  input:
    era5:
      - 2t
      - msl
    sic-osisaf:
      - ice_conc
  target:
    sic-osisaf:
      - ice_conc
```

The rules are:

- Each input group must be a dataset group in the `data` config.
- Each target variable must also be an input variable.
- An empty target list (for example `sic-osisaf: []`) selects all the input variables in that group.
