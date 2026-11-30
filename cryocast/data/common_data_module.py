import logging
from collections import defaultdict
from collections.abc import Iterator, Mapping
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np
from lightning import LightningDataModule
from omegaconf import DictConfig
from torch.utils.data import DataLoader
from typing_extensions import override

from cryocast.types import ArrayTCHW, DataloaderArgs, DataSpace, Hemisphere, MaskType
from cryocast.utils import mask_dir

from .calendar_day_climatology import CalendarDayClimatology
from .combined_dataset import CombinedDataset
from .single_dataset import SingleDataset
from .variable_selection import VariableSelection

log = logging.getLogger(__name__)


class CommonDataModule(LightningDataModule):
    def __init__(self, config: DictConfig) -> None:
        """Initialise a CommonDataModule from a config.

        The config specifies all datasets used and how to group them. Data splits are
        also determined from the config, and the appropriate data loaders are created.
        """
        super().__init__()

        # Load paths
        self.base_path = Path(config["base_path"])

        # Construct dataset groups
        self.dataset_groups = defaultdict(list)
        for dataset in config["data"]["datasets"].values():
            self.dataset_groups[dataset["group_as"]].append(
                (
                    self.base_path / "data" / "anemoi" / f"{dataset['name']}.zarr"
                ).resolve()
            )
        log.info("Found %d dataset groups.", len(self.dataset_groups))
        for idx, (name, paths) in enumerate(self.dataset_groups.items(), start=1):
            log.info("%d) %s:", idx, name)
            for path in paths:
                log.info("%s - %s", " " * (len(str(idx)) + 1), path)

        # Resolve and validate the requested input/target variable selection
        self._variable_selection = VariableSelection(
            dataset_group_names=self.dataset_groups.keys(),
            input_variables=config["variables"]["input"],
            target_variables=config["variables"]["target"],
        )

        # Dataset groups that may be missing on some days, and the value for those days
        # Missing or empty 'allow_missing.groups' means that all groups are required
        allow_missing = config["data"].get("allow_missing") or {}
        groups = allow_missing.get("groups") or []
        self.allow_missing_groups = (
            [groups] if isinstance(groups, str) else [str(group) for group in groups]
        )
        self.missing_fill_value = allow_missing.get("fill_value")
        # Only check when needed, as target_group_name raises if the target is invalid
        if self.allow_missing_groups:
            allowed = self.dataset_groups.keys() - {self.target_group_name}
            if invalid := sorted(set(self.allow_missing_groups) - allowed):
                msg = (
                    f"allow_missing.groups {invalid} must be dataset groups other "
                    f"than the target ({self.target_group_name}). Available groups: "
                    f"{sorted(allowed)}."
                )
                raise ValueError(msg)
            if self.missing_fill_value is None:
                msg = "allow_missing.fill_value must be a number."
                raise ValueError(msg)

        # Set periods for prediction, testing, training and validation
        self.batch_size = int(config["window"]["batch_size"])
        self.predict_periods = self._normalise(config["data"]["split"]["predict"])
        self.test_periods = self._normalise(config["data"]["split"]["test"])
        self.train_periods = self._normalise(config["data"]["split"]["train"])
        self.val_periods = self._normalise(config["data"]["split"]["validate"])

        # Set history and forecast steps
        self.n_forecast_steps = int(config["window"].get("n_forecast_steps", 1))
        self.n_history_steps = int(config["window"].get("n_history_steps", 1))

        # Whether training batches should load input variables on the forecast steps
        # as well as the history steps.
        self._include_future_inputs = False

        # Set common arguments for the dataloader
        self._common_dataloader_kwargs = DataloaderArgs(
            batch_sampler=None,
            batch_size=self.batch_size,
            drop_last=False,
            num_workers=0,
            persistent_workers=False,
            prefetch_factor=None,  # must be None when num_workers=0
            sampler=None,
            worker_init_fn=None,
        )

    @cached_property
    def climatology(self) -> CalendarDayClimatology | None:
        """Return the calendar-day statistics of the target variables.

        For each calendar day (month/day label), the [366, C, H, W] mean and standard
        deviation tables hold statistics of the normalised target fields over dates
        sharing that calendar day within the date range under consideration. This range
        is the overlap of the training periods with the dates available in the target
        dataset. NaN pixels resulting from missing data are excluded.

        Each calendar day's statistics are smoothed over a weighted window of
        ``CalendarDayClimatology.HALF_WINDOW`` days either side, so 29th February draws
        on its neighbours in every year (see ``CalendarDayClimatology.from_dataset``).

        Returns:
            A ``CalendarDayClimatology`` object holding the mean, standard deviation,
            and number of dates contributing to each calendar day or None if the
            climatology cannot be built.

        """
        target = self.datasets[self.target_group_name].subset(
            variables=self.target_variables
        )
        period_dates = [day for day in target.dates if self._in_train_periods(day)]
        if not period_dates:
            msg = (
                "Cannot build climatology: none of the configured training periods "
                "have available dates in the target dataset "
                f"({target.start_date} to {target.end_date})."
            )
            log.warning(msg)
            return None
        log.info(
            "Computing calendar-day climatology over %d dates between %s and %s.",
            len(period_dates),
            min(period_dates),
            max(period_dates),
        )
        climatology = CalendarDayClimatology.from_dataset(target, period_dates)
        nan_days = np.isnan(climatology.mean).any(axis=(1, 2, 3))
        if n_nan_days := int(nan_days.sum()):
            msg = (
                f"Cannot build climatology: {n_nan_days} calendar days have pixels "
                f"with no finite values in the period ({min(period_dates)} to "
                f"{max(period_dates)}). Check the configured training periods against "
                "the available data range."
            )
            log.warning(msg)
            return None
        return climatology

    @cached_property
    def datasets(self) -> dict[str, SingleDataset]:
        """Return a filtered dictionary of dataset group names to SingleDataset objects.

        Only include requested variables for each dataset group. If no variables are
        requested for a dataset group, ignore it.
        """
        # Variable names are read lazily, so unselected groups are never opened
        requested_variables = self._variable_selection.filter_requested(
            _VariableNamesByGroup(self.datasets_unfiltered)
        )
        return {
            ds_name: self.datasets_unfiltered[ds_name].subset(variables=variable_names)
            for ds_name, variable_names in requested_variables.items()
            if variable_names
        }

    @cached_property
    def datasets_unfiltered(self) -> dict[str, SingleDataset]:
        """Return an unfiltered dictionary of dataset group names to SingleDataset objects."""
        # Groups that allow missing days keep those days, holding the fill value
        return {
            name: SingleDataset(
                name,
                paths,
                fill_value=(
                    self.missing_fill_value
                    if name in self.allow_missing_groups
                    else None
                ),
            )
            for name, paths in self.dataset_groups.items()
        }

    @cached_property
    def hemisphere(self) -> Hemisphere:
        """Return the hemisphere of the dataset."""
        hemisphere: set[Hemisphere] = {ds.hemisphere for ds in self.datasets.values()}
        if len(hemisphere) != 1:
            msg = f"Found {len(hemisphere)} different hemisphere indicators across {len(self.dataset_groups)} dataset groups."
            raise ValueError(msg)
        return hemisphere.pop()

    @cached_property
    def input_spaces(self) -> list[DataSpace]:
        """Return the data space for each input."""
        return [ds.space for ds in self.datasets.values()]

    @cached_property
    def latitudes(self) -> dict[str, list[float]]:
        """Return the latitudes of the dataset."""
        return {name: ds.latitudes for name, ds in self.datasets.items()}

    @cached_property
    def longitudes(self) -> dict[str, list[float]]:
        """Return the longitudes of the dataset."""
        return {name: ds.longitudes for name, ds in self.datasets.items()}

    @cached_property
    def mask_directory(self) -> Path:
        """Mask directory for the prediction target group.

        A target group usually holds a single dataset with generated masks, but if it
        holds several, pick the first. Combining masks across datasets is unsupported.
        """
        paths = self.dataset_groups[self.target_group_name]
        available = [
            path
            for path in paths
            if any(
                (mask_dir(self.base_path, path.stem) / f"{kind}_mask.npy").exists()
                for kind in (MaskType.ACTIVE, MaskType.LAND)
            )
        ]
        chosen = (available or paths)[0].stem
        if len(paths) > 1:
            log.warning(
                "Target group %r has %d datasets; using %r for masks "
                "(combining masks across datasets is not supported).",
                self.target_group_name,
                len(paths),
                chosen,
            )
        return mask_dir(self.base_path, chosen)

    @cached_property
    def output_space(self) -> DataSpace:
        """Return the data space of the desired output."""
        return (
            self.datasets[self.target_group_name]
            .subset(variables=self.target_variables)
            .space
        )

    @cached_property
    def target_group_name(self) -> str:
        """Return the name of the target variable group."""
        return self._variable_selection.target_group_name

    @cached_property
    def target_variables(self) -> list[str]:
        """Return the names of the variables to predict, in on-disk order."""
        try:
            on_disk_variables = next(
                ds.variable_names
                for ds in self.datasets.values()
                if ds.name == self.target_group_name and ds.variable_names
            )
        except StopIteration as exc:
            msg = f"Dataset group {self.target_group_name} has no available variables."
            raise ValueError(msg) from exc
        return self._variable_selection.target_variables(on_disk_variables)

    @cached_property
    def target_variable_indices(self) -> list[int]:
        """Return the indices of the target variables within their dataset group.

        These indices are used to select target channels from the target
        `SingleDataset`, so they must be resolved against the actual variable order in
        that dataset. This is determined by the underlying data's storage order rather
        than the arbitrary order the variables are listed in `variables.input`.
        """
        available_variables = self.datasets[self.target_group_name].variable_names
        try:
            return [
                available_variables.index(variable)
                for variable in self.target_variables
            ]
        except ValueError as exc:
            msg = (
                f"Not all target variable {self.target_variables} were found in the "
                f"dataset group {self.target_group_name!r}. Available variables: "
                f"{available_variables!r}."
            )
            raise ValueError(msg) from exc

    def _build_dataset(
        self,
        periods: list[dict[str, str | None]],
        *,
        stage: str,
        include_future_inputs: bool = False,
    ) -> CombinedDataset:
        """Construct a dataset covering the given periods.

        Args:
            periods: The date ranges that the dataset covers.
            stage: The name of the stage, used in log messages.
            include_future_inputs: Whether each sample also holds every input
                over the forecast steps. Only the training dataset sets this.

        """
        dataset = CombinedDataset(
            [ds.subset(date_ranges=periods) for ds in self.datasets.values()],
            n_forecast_steps=self.n_forecast_steps,
            n_history_steps=self.n_history_steps,
            target_group_name=self.target_group_name,
            target_variables=self.target_variables,
            climatology=self.climatology.mean if self.climatology else None,
            include_future_inputs=include_future_inputs,
        )
        # The variables used for validation have already been logged for training
        if stage != "validation":
            for line in dataset.variable_list():
                log.info(line)
        # Future inputs must cover the forecast steps, which may remove some start dates
        log.info(
            "Loaded %s dataset with %d samples between %s and %s.",
            stage,
            len(dataset),
            dataset.start_date.astype("datetime64[m]"),
            dataset.end_date.astype("datetime64[m]"),
        )
        if include_future_inputs:
            log.info("Training will use future inputs to compute latent space loss.")
        return dataset

    def _in_train_periods(self, day: np.datetime64) -> bool:
        """Return whether the date falls within any of the training period ranges.

        Bounds are compared at day precision, so a bound carrying a time component
        (e.g. ``2019-01-01T12:00:00``) behaves like ``2019-01-01``.
        """
        day_day = day.astype("datetime64[D]")
        for period in self.train_periods:
            start = period.get("start")
            end = period.get("end")
            if start is not None and day_day < np.datetime64(start).astype(
                "datetime64[D]"
            ):
                continue
            if end is not None and day_day > np.datetime64(end).astype("datetime64[D]"):
                continue
            return True
        return False

    @staticmethod
    def _normalise(periods: list[dict[Any, Any]]) -> list[dict[str, str | None]]:
        """Normalise periods to a list of dictionaries with string keys and values."""
        return [
            {str(k): None if v is None else str(v) for k, v in period.items()}
            for period in periods
        ]

    def assign_workers(self, n_workers: int) -> None:
        """Assign number of workers for data loading."""
        log.info("Assigning %d workers for data loading.", n_workers)
        self._common_dataloader_kwargs["num_workers"] = n_workers
        self._common_dataloader_kwargs["persistent_workers"] = n_workers > 0
        self._common_dataloader_kwargs["prefetch_factor"] = 1 if n_workers > 0 else None

    def configure_future_inputs(self, *, include: bool) -> None:
        """Set whether training batches also hold every input over the forecast steps.

        The model that is being trained needs these inputs only if it computes a loss
        against them. They are loss targets only and the model never receives them as
        inputs. Validation, test and predict batches never hold them, since
        those stages compute their loss and metrics in physical space.

        Args:
            include: Whether training batches hold the future inputs. If this
                changes the value, the cached training dataset is discarded.

        """
        if include != self._include_future_inputs:
            self._include_future_inputs = include
            # Discard any cached training dataset built with the old value
            self.__dict__.pop("training_dataset", None)

    @override
    def predict_dataloader(self) -> DataLoader[dict[str, ArrayTCHW]]:
        """Construct predict dataloader."""
        dataset = self._build_dataset(self.predict_periods, stage="predict")
        return DataLoader(dataset, shuffle=False, **self._common_dataloader_kwargs)

    @override
    def test_dataloader(self) -> DataLoader[dict[str, ArrayTCHW]]:
        """Construct test dataloader."""
        dataset = self._build_dataset(self.test_periods, stage="test")
        return DataLoader(dataset, shuffle=False, **self._common_dataloader_kwargs)

    @cached_property
    def training_dataset(self) -> CombinedDataset:
        """Return the dataset used for training."""
        return self._build_dataset(
            self.train_periods,
            stage="training",
            include_future_inputs=self._include_future_inputs,
        )

    @override
    def train_dataloader(
        self,
        *,
        shuffle: bool = True,
    ) -> DataLoader[dict[str, ArrayTCHW]]:
        """Construct train dataloader."""
        return DataLoader(
            self.training_dataset, shuffle=shuffle, **self._common_dataloader_kwargs
        )

    @override
    def val_dataloader(self) -> DataLoader[dict[str, ArrayTCHW]]:
        """Construct validation dataloader."""
        dataset = self._build_dataset(self.val_periods, stage="validation")
        return DataLoader(dataset, shuffle=False, **self._common_dataloader_kwargs)


class _VariableNamesByGroup(Mapping[str, list[str]]):
    """Map dataset group names to variable names, opening each group only on access.

    This lets configured but unselected dataset groups be absent from disk.
    """

    def __init__(self, datasets: Mapping[str, SingleDataset]) -> None:
        self._datasets = datasets

    @override
    def __getitem__(self, name: str) -> list[str]:
        return list(self._datasets[name].variable_names)

    @override
    def __iter__(self) -> Iterator[str]:
        return iter(self._datasets)

    @override
    def __len__(self) -> int:
        return len(self._datasets)
