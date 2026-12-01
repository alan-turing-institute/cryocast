# CryoCast

**CryoCast** is a multimodal machine-learning framework for sea-ice forecasting.
It combines satellite observations, Argo float data and ERA5 reanalysis fields.
It makes short-term forecasts of Arctic and Antarctic sea-ice concentration.

The figures below show example forecasts.

### Arctic

![Example CryoCast Arctic sea ice concentration forecast compared with observations](assets/prediction-fullnorth-ddpm-v2026.07.png)

### Antarctic

![Example CryoCast Antarctic sea ice concentration forecast compared with observations](assets/prediction-fullsouth-ddpm-v2026.07.png)

## Get started

1. Install CryoCast. Follow the steps in [Installation](user-guide/installation.md).
2. Make sure that the `cryocast` command works:

    ```bash
    uv run cryocast --help
    ```

3. Read the [User Guide](user-guide/index.md) for configuration, data and commands.

The [API Reference](api/index.md) gives the public modules, classes and functions.
