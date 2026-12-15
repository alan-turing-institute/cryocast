# Notebooks

The [`notebooks`](https://github.com/alan-turing-institute/cryocast/tree/main/notebooks) directory contains examples and research work for CryoCast. You do not need them to use the package.

## Open the notebooks

Install all the dependency groups and start JupyterLab.
Do not use `uv sync --group notebooks`, because it removes the other dependency groups.

```bash
uv sync --all-groups
cd notebooks
uv run jupyter lab
```

Start with `demo_pipeline.ipynb`.
Some notebooks need credentials to download data. Each notebook gives the details.

## Main notebooks

| Notebook | Purpose | Prerequisites |
| --- | --- | --- |
| [`demo_pipeline.ipynb`](https://github.com/alan-turing-institute/cryocast/blob/main/notebooks/demo_pipeline.ipynb) | A walkthrough of the CLI. It downloads sample data, trains and evaluates models, compares model types and shows the Hydra configuration | A CDS account for ERA5 data and a W&B account for logs. It uses the `demo_notebook` config |
| [`metrics_examples.ipynb`](https://github.com/alan-turing-institute/cryocast/blob/main/notebooks/metrics_examples.ipynb) | Shows what each metric in `cryocast.metrics` measures | None. It uses a small synthetic sea-ice concentration field |
| [`layer_diagnostics.ipynb`](https://github.com/alan-turing-institute/cryocast/blob/main/notebooks/layer_diagnostics.ipynb) | Captures and plots the activations of model layers with `cryocast evaluate --save-layer` | A compatible checkpoint and the real datasets. It logs to local files |
| [`argo_data.ipynb`](https://github.com/alan-turing-institute/cryocast/blob/main/notebooks/argo_data.ipynb) | Downloads, examines and grids Argo float observations | Network access |
| [`case_study_whale_corridors.ipynb`](https://github.com/alan-turing-institute/cryocast/blob/main/notebooks/case_study_whale_corridors.ipynb) | Makes visualisations of whale corridors, ship tracks and sea ice | The case-study data and configuration |

## Synthetic non-gridded data

These two notebooks make a synthetic non-gridded dataset. They use the environment in [`nongriddedenv.yaml`](https://github.com/alan-turing-institute/cryocast/blob/main/notebooks/nongriddedenv.yaml).

1. [`extract_anomalies.ipynb`](https://github.com/alan-turing-institute/cryocast/blob/main/notebooks/extract_anomalies.ipynb) makes gridded anomalies of ERA5 mean sea-level pressure.
2. [`degrid_and_visualise.ipynb`](https://github.com/alan-turing-institute/cryocast/blob/main/notebooks/degrid_and_visualise.ipynb) samples these anomalies to make synthetic station and buoy observations.

## Maintenance

When you add, remove or rename a notebook, update this page. The automated tests do not run the notebooks.
