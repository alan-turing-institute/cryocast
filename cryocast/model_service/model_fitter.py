import gc
import logging
from pathlib import Path
from typing import cast

import hydra
import torch
from lightning import Callback, Trainer
from lightning.fabric.utilities import suggested_max_num_workers
from lightning.pytorch.callbacks import ModelCheckpoint
from omegaconf import DictConfig, OmegaConf
from wandb.sdk.lib.runid import generate_id

from cryocast.callbacks import (
    MediaLoggingCallback,
    PredictionWriter,
    UnconditionalCheckpoint,
)
from cryocast.data import CommonDataModule
from cryocast.models import BaseModel
from cryocast.utils import get_device_name, get_timestamp, get_wandb_run

from .checkpoints import CheckpointFile

log = logging.getLogger(__name__)


class ModelFitter:
    def __init__(
        self,
        config: DictConfig,
        data_module: CommonDataModule,
        *,
        fully_deterministic: bool = False,
    ) -> None:
        """Initialise a fitter that builds Lightning trainers and fits models with them.

        Args:
            config: The full configuration. The loggers come from
                ``config["reporting"]``, and the config is saved to the run directory.
            data_module: The data module that every model trains on.
            fully_deterministic: If True, the trainers run deterministically. Torch
                deterministic algorithms must then be enabled in warn-only mode.

        """
        self.config = config
        self.data_module = data_module
        self.fully_deterministic = fully_deterministic

    def build_run_directory(self, trainer: Trainer) -> Path:
        """Get run directory from Wandb or generate one in the same format."""
        # Get the run directory from Wandb if it exists
        wandb_run = get_wandb_run(trainer)
        if wandb_run:
            return Path(wandb_run._settings.sync_dir)

        # Otherwise generate a new run directory
        return (
            self.data_module.base_path
            / "training"
            / "local"
            / f"run-{get_timestamp()}-{generate_id()}"
        )

    def build_trainer(  # noqa: C901, PLR0912
        self,
        *,
        config: DictConfig,
        project: str,
        job_stage: str | None = None,
    ) -> Trainer:
        """Configure the trainer with callbacks and loggers.

        Args:
            config: Job-specific config section (e.g. ``config["train"]``).
            project: W&B project name (one of "train" or "evaluate").
            job_stage: Optional label passed to ``MediaLoggingCallback.prefix`` and used
                in log messages. Also sets the W&B ``job_type`` to ``"multistage"``
                when provided, or ``"single-stage"`` otherwise.

        """
        # Setup callbacks first
        callback_configs = config.get("callbacks", {}).values()
        extra_callbacks = [
            hydra.utils.instantiate(callback_config)
            for callback_config in callback_configs
        ]
        if not extra_callbacks:
            log.warning("No callbacks have been set for the trainer.")

        # Setup Lightning loggers — only pass job_type/project to W&B loggers.
        extra_loggers = []
        logger_configs = self.config.get("reporting", {}).get("loggers", {})
        for logger_config in logger_configs.values():
            is_wandb = logger_config.get("_target_", "").split(".")[-1] == "WandbLogger"
            if is_wandb:
                extra_loggers.append(
                    hydra.utils.instantiate(
                        logger_config,
                        job_type="multistage" if job_stage else "single-stage",
                        project=project,
                        _convert_="all",
                    )
                )
            else:
                extra_loggers.append(hydra.utils.instantiate(logger_config))
        if not extra_loggers:
            log.warning("No loggers have been set for the trainer.")

        # Create a new trainer
        log.debug("Instantiating lightning trainer.")
        trainer = cast(
            "Trainer",
            hydra.utils.instantiate(
                config["trainer"],
                callbacks=extra_callbacks,
                deterministic="warn" if self.fully_deterministic else False,
                logger=extra_loggers,
            ),
        )

        # Check that fully_deterministic is set correctly
        if self.fully_deterministic != torch.are_deterministic_algorithms_enabled():
            actual = (
                "enabled"
                if torch.are_deterministic_algorithms_enabled()
                else "disabled"
            )
            desired = "enabled" if self.fully_deterministic else "disabled"
            msg = (
                f"torch deterministic algorithms are {actual}, but the config file "
                f"specifies that they should be {desired}."
            )
            raise ValueError(msg)
        if (
            torch.are_deterministic_algorithms_enabled()
            and not torch.is_deterministic_algorithms_warn_only_enabled()
        ):
            msg = (
                "When running in fully deterministic mode, 'warn_only' must be set to "
                "avoid segmentation faults from unsupported operations."
            )
            raise ValueError(msg)

        # Assign workers for data loading
        self.data_module.assign_workers(
            min(8, suggested_max_num_workers(trainer.num_devices))
        )

        # Ensure the run directory exists
        run_directory = self.build_run_directory(trainer)
        log.debug("Set run directory to %s.", run_directory)
        run_directory.mkdir(parents=True, exist_ok=True)

        # Save model config to the run directory
        model_config_path = run_directory / "files" / "model_config.yaml"
        if trainer.is_global_zero:
            model_config_path.parent.mkdir(parents=True, exist_ok=True)
            OmegaConf.save(self.config, model_config_path)
            if wandb_run := get_wandb_run(trainer):
                wandb_run.save(
                    model_config_path, base_path=model_config_path.parent, policy="now"
                )
                # Ensure that losses are summarised by their minimum value
                for loss_metric in ("train_loss", "validation_loss", "test_loss"):
                    wandb_run.define_metric(loss_metric, summary="min")

        # Additional configuration for callbacks
        for callback in cast("list[Callback]", trainer.callbacks):  # type: ignore[attr-defined]
            log.debug("Configuring callback %s.", callback.__class__.__name__)
            # Set image logging prefix
            if isinstance(callback, MediaLoggingCallback):
                log.debug(
                    "Setting image logging prefix for %s to %s.",
                    callback.__class__.__name__,
                    job_stage,
                )
                callback.prefix = job_stage
            # Set checkpoint run directory for supported callbacks
            if isinstance(callback, (ModelCheckpoint, UnconditionalCheckpoint)):
                log.debug(
                    "Setting run_directory for %s to %s.",
                    callback.__class__.__name__,
                    run_directory / "checkpoints",
                )
                callback.dirpath = str(run_directory / "checkpoints")
            # Set prediction output path for the prediction writer, if enabled
            if isinstance(callback, PredictionWriter) and callback.enabled:
                output_path = run_directory / "files" / "predictions.nc"
                log.debug(
                    "Setting output_path for %s to %s.",
                    callback.__class__.__name__,
                    output_path,
                )
                callback.output_path = output_path
                callback.mask_dir = self.data_module.mask_directory

        return trainer

    def fit(
        self,
        model: BaseModel,
        *,
        config: DictConfig,
        job_stage: str | None = None,
        checkpoint_file: CheckpointFile | None = None,
    ) -> Trainer:
        """Build a trainer and run trainer.fit() for the given config and stage.

        Args:
            model: Model to train.
            config: Job-specific config section (e.g. ``config["train"]``).
            job_stage: Label passed to ``MediaLoggingCallback.prefix`` and used in log messages.
            checkpoint_file: Optional checkpoint file to load training state from.

        Returns:
            The trainer after fitting, so callers can save checkpoints or inspect
            training state (e.g. ``trainer.current_epoch``, ``trainer.global_step``).

        """
        log.info("Configuring fitting for %s.", job_stage or "training")
        model.optimizer_cfg = config["optimizer"]
        model.scheduler_cfg = config["scheduler"]
        model.lr_scheduler_cfg = config["lr_scheduler"]
        if "loss" in config:
            model.loss_cfg = config["loss"]
        # Load future inputs only for models that need them. In multistage
        # training, this changes between stages (e.g. encoders do not need them).
        self.data_module.configure_future_inputs(include=model.needs_future_inputs)
        trainer = self.build_trainer(
            config=config, job_stage=job_stage, project="train"
        )
        log.info(
            "Starting %s for %d epochs using %d threads across %d %s device(s).",
            f"training {job_stage}" if job_stage else "training",
            trainer.max_epochs,
            torch.get_num_threads(),
            trainer.num_devices,
            get_device_name(trainer.accelerator.name()),
        )
        trainer.fit(
            model=model,
            datamodule=self.data_module,
            ckpt_path=checkpoint_file.path if checkpoint_file else None,
            weights_only=True,
        )

        # Explicitly release cached device memory rather than delegating this to the
        # Python garbage collector. Multistage training runs many stages in one
        # long-lived process, so unreleased memory from earlier stages slows or blocks
        # later stages.
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if torch.mps.is_available():
            torch.mps.empty_cache()
        if torch.xpu.is_available():
            torch.xpu.empty_cache()
        gc.collect()

        return trainer
