# Data

CryoCast uses [Anemoi](https://anemoi.readthedocs.io/projects/datasets/en/latest/) to download data from three sources:

| Source | Contents | Dataset group |
| --- | --- | --- |
| [OSI SAF](#osi-saf-data) | Sea-ice concentration. This is an input and the forecast target | `sic-osisaf` |
| [ERA5](#era5-data) | Atmospheric reanalysis fields | `era5` |
| [Argo](#argo-float-data) | Ocean float observations | `float-argo` |

There are separate datasets for the northern and southern hemispheres.
Each source has a full dataset and a smaller sample dataset.
The dataset name gives the resolution and the date range, and follows the [Anemoi naming conventions](https://anemoi.readthedocs.io/projects/registry/en/stable/naming-conventions.html).
To select datasets, refer to [Configuration](configuration.md#datasets).

## OSI SAF data

CryoCast combines five OSI SAF products with a spatial resolution of 25 km. The result is a continuous record from 1979 to 2025.
Each product is a reprocessed L3/L4 product. Most of the data comes from satellites.

| Period | Product | Sensor family |
| --- | --- | --- |
| 1979-01-01 to 2002-12-31 | OSI-450-a1 | SMMR, SSM/I, SSMIS |
| 2003-01-01 to 2011-10-04 | OSI-458 | AMSR-E |
| 2011-10-05 to 2012-07-23 | OSI-450-a1 | SSMIS |
| 2012-07-24 to 2020-12-31 | OSI-458 | AMSR2 |
| 2021-01-01 to 2025-12-31 | OSI-438 | AMSR2 |

The full datasets are:

- `cryocast/config/data/datasets/full_sicnorth_osisaf_25p0km_1979_2025_24h_v1.yaml`
- `cryocast/config/data/datasets/full_sicsouth_osisaf_25p0km_1979_2025_24h_v1.yaml`

They contain these [variables](https://osisaf-hl.met.no/sites/osisaf-hl/files/user_manuals/osisaf_pum_sea-ice-conc-climate-data-record_3.3.pdf):

| Variable | Description |
| --- | --- |
| `ice_conc` | Sea-ice concentration |
| `status_flag` | The type of the predominant surface |
| `total_standard_uncertainty` | The uncertainty of the sea-ice concentration |

OSI SAF also has products with a higher resolution, for example 10 km. CryoCast does not use them.

## ERA5 data

CryoCast gets [ERA5](https://cds.climate.copernicus.eu/) atmospheric reanalysis data from 1979 to 2025 through the CDS MARS API.
The data has a resolution of 0.25 degrees. CryoCast reprojects it onto the 25 km EASE2 grid of the sea-ice data.

The full datasets are:

- `cryocast/config/data/datasets/full_weathernorth_era5_25p0km_1979_2025_24h_v3.yaml`
- `cryocast/config/data/datasets/full_weathersouth_era5_25p0km_1979_2025_24h_v3.yaml`

They contain these [variables](https://codes.ecmwf.int/grib/param-db?encoding=grib2&ordering=id&limit=20&page=1):

| Variable | Description | Type |
| --- | --- | --- |
| `2t` | 2 m air temperature | Surface (`levtype: sfc`) |
| `sp` | Surface pressure | Surface |
| `10u`, `10v` | 10 m wind components | Surface |
| `msl` | Mean sea-level pressure | Surface |
| `z` | Geopotential height | Pressure level (`levtype: pl`) at 10, 250, 500 and 1000 hPa |
| `t` | Air temperature | Pressure level |
| `q` | Specific humidity | Pressure level |
| `u`, `v` | Wind components | Pressure level |
| `cos_julian_day`, `sin_julian_day` | The encoded day of the year | Forcing. Anemoi calculates it |
| `insolation` | Solar radiation at the top of the atmosphere | Forcing. Anemoi calculates it |

## Argo float data

The [Argo](https://argo.ucsd.edu/) programme supplies in-situ ocean observations. CryoCast grids them onto the 25 km EASE2 grid.
The data starts on 1999-07-26. Before this date, there were not sufficient floats for usable spatial coverage.
The early years have less coverage and many missing dates.

The full datasets are:

- `cryocast/config/data/datasets/full_floatnorth_argo_25p0km_1999_2025_24h_v2.yaml`
- `cryocast/config/data/datasets/full_floatsouth_argo_25p0km_1999_2025_24h_v2.yaml`

They contain these variables:

| Variable | Description |
| --- | --- |
| `TEMP` | Ocean temperature |
| `PSAL` | Practical salinity |

If a grid cell has no float profile, its value is `99`, not `NaN`.

### Find the missing Argo dates

Some dates have no Argo data. Each new Argo dataset must list these dates. To find them:

1. Add `ignore_missing_dates: true` to the `argo` source in the dataset file.
2. Delete any earlier download of the dataset.
3. Run this command:

    ```bash
    uv run cryocast datasets create --config-name <config that uses this dataset>
    ```

The command downloads the full dataset and skips the missing dates. At the end of each Argo dataset, it logs the missing dates.
