import dataclasses
import logging
import os
import shutil
from pathlib import Path
from typing import cast

import hydra
import torch
from lightning import Trainer, seed_everything
from omegaconf import DictConfig, OmegaConf

from cryocast.compatibility.torch import (
    patch_interpolate_antialias,
    patch_open_file_limit,
)
from cryocast.data import CommonDataModule
from cryocast.models import BaseModel, EncodeProcessDecode
from cryocast.models.multistage import DecoderStage, EncoderStage, ProcessorStage
from cryocast.types import DataContext, TrainingContext
from cryocast.utils import get_device_name

from .checkpoints import CheckpointFile
from .model_fitter import ModelFitter

log = logging.getLogger(__name__)


class ModelService:
    def __init__(self, config: DictConfig) -> None:
        """Initialize the model service."""
        self.config_ = config

        # If a random seed was specified in the configuration, set it for reproducibility.
        if (seed := config.get("random", {}).get("seed", None)) is not None:
            seed = int(seed)
            os.environ["PYTHONHASHSEED"] = str(seed)
            os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
            seed_everything(seed, workers=True)

        # Determine whether to enable fully deterministic mode
        self.fully_deterministic = config.get("random", {}).get(
            "fully_deterministic", False
        )

        # Apply any necessary compatibility patches
        accelerator = (
            config.get("train", {}).get("trainer", {}).get("accelerator", "auto")
        )
        if self.fully_deterministic or (
            torch.backends.mps.is_available() and accelerator in ("mps", "auto")
        ):
            patch_interpolate_antialias()
            log.warning(
                "Anti-aliasing disabled for compatibility with deterministic running "
                "and/or accelerator architecture."
            )
        patch_open_file_limit()

        self.checkpoint_file: CheckpointFile | None = None
        self.data_module_: CommonDataModule | None = None
        self.fitter_: ModelFitter | None = None
        self.model_: BaseModel | None = None

    @classmethod
    def from_config(cls, config: DictConfig) -> "ModelService":
        """Build a new ModelService by instantiating a model from a configuration.

        Args:
            config: The current configuration.

        Returns:
            A new ModelService instance with a model built from the provided config.

        """
        # Load the model configuration
        builder = cls(config)

        # Construct the model
        OmegaConf.resolve(config["train"])  # resolve training config interpolations
        log.info("Building a new '%s' model...", builder.config["model"]["_target_"])
        builder.model_ = hydra.utils.instantiate(
            config["model"],
            **builder.data_context.to_kwargs(),
            **builder.training_context.to_kwargs(),
            _convert_="object",
            _recursive_=False,
        )
        return builder

    @classmethod
    def from_checkpoint(
        cls, config: DictConfig, checkpoint_file: CheckpointFile
    ) -> "ModelService":
        """Build a new ModelService by loading a model from a checkpoint.

        The model is loaded with the "model", "variables" and "window" configs that
        it was trained with, apart from "window.batch_size". Everything else is taken
        from the current config. Calling `train` on the resulting ModelService will
        resume training from the checkpoint. To resume from a directory of
        checkpoints, find its checkpoint file with `CheckpointFile.find_last` first.

        Args:
            config: The current configuration.
            checkpoint_file: The checkpoint file to load.

        Returns:
            A new ModelService instance with a model loaded from the provided
            checkpoint.

        """
        # Load the checkpoint first, so that an outdated one fails before anything else
        ckpt_dict = checkpoint_file.load_dict()

        # Use the config that the checkpoint was trained with, where available
        combined_cfg = checkpoint_file.merge_config(config)

        # Load the model from checkpoint
        builder = cls(combined_cfg)
        builder.checkpoint_file = checkpoint_file
        model_cls: type[BaseModel] = hydra.utils.get_class(
            builder.config["model"]["_target_"]
        )
        log.info("Loading a trained %s model...", builder.config["model"]["name"])
        # For each of the keyword arguments that we know this model class ignores, we
        # attempt to load them from the model config rather than the checkpoint.
        non_checkpoint_kwargs = {
            key: builder.config["model"][key]
            for key in model_cls.ignored_hparams
            if key in builder.config["model"]
        }
        builder.model_ = model_cls.load_from_checkpoint(
            checkpoint_file.path,
            latitudes_fn=lambda: builder.data_module.latitudes,
            longitudes_fn=lambda: builder.data_module.longitudes,
            map_location="cpu",  # Lightning will move this to the correct device
            mask_dir=str(builder.data_module.mask_directory),
            metrics=combined_cfg["reporting"]["metrics"],
            weights_only=True,
            **non_checkpoint_kwargs,
        )
        builder.model_.checkpoint_epoch = ckpt_dict.get("epoch")
        builder._verify_model_matches_data()
        return builder

    @property
    def config(self) -> DictConfig:
        """Get the full configuration."""
        if not self.config_:
            msg = "Model config has not been initialised."
            raise AttributeError(msg)
        return self.config_

    @property
    def data_module(self) -> CommonDataModule:
        """Get the data module instance."""
        if not self.data_module_:
            self.data_module_ = CommonDataModule(self.config)
        return self.data_module_

    @property
    def fitter(self) -> ModelFitter:
        """Get the fitter that builds trainers and fits models on the data module."""
        if not self.fitter_:
            self.fitter_ = ModelFitter(
                self.config,
                self.data_module,
                fully_deterministic=self.fully_deterministic,
            )
        return self.fitter_

    @property
    def model(self) -> BaseModel:
        """Get the model instance."""
        if not self.model_:
            msg = "Model has not been initialised."
            raise AttributeError(msg)
        return self.model_

    @property
    def data_context(self) -> DataContext:
        """Get the model arguments that come from the data."""
        return DataContext.from_data_module(self.data_module)

    @property
    def training_context(self) -> TrainingContext:
        """Get the optimizer, scheduler, loss and metric configs from the config."""
        return TrainingContext.from_config(self.config)

    def _fit_stage(
        self,
        stage: BaseModel,
        stage_name: str,
        *,
        train_cfg: DictConfig,
        checkpoint_dir: Path | None,
    ) -> None:
        """Train a stage, or load its weights from a checkpoint in `checkpoint_dir`.

        After training, the best weights are loaded into the stage. The stage shares
        its modules with the full model, so the full model gets these weights too.

        Args:
            stage: The stage to train.
            stage_name: Name of the stage (e.g. "encoder-era5"), which is also the
                prefix of its checkpoint file.
            train_cfg: Training config for the stage.
            checkpoint_dir: Optional directory with stage checkpoints to load.

        """
        if checkpoint_dir is not None and (
            matches := sorted(checkpoint_dir.glob(f"{stage_name}.epoch=*-step=*.ckpt"))
        ):
            checkpoint_file = CheckpointFile(matches[-1])
            log.info(
                "Skipping training for %s. Loaded checkpoint from %s.",
                stage_name,
                checkpoint_file.path,
            )
        else:
            trainer = self.fitter.fit(
                model=stage, config=train_cfg, job_stage=stage_name
            )
            checkpoint_file = self._save_stage_checkpoint(trainer, stage_name)
        stage.load_state_dict(checkpoint_file.load_dict()["state_dict"])

    def _merged_config(self, stage_name: str) -> DictConfig:
        """Return train config merged with stage-specific overrides."""
        return cast(
            "DictConfig",
            OmegaConf.merge(
                self.config["train"],
                self.config["train"].get("multistage", {}).get(stage_name, {}),
            ),
        )

    def _save_stage_checkpoint(
        self, trainer: Trainer, stage_name: str
    ) -> CheckpointFile:
        """Save a stage checkpoint at a predictable path.

        If a best checkpoint is available, it is moved to that path.

        Args:
            trainer: The trainer that was used to train the model.
            stage_name: Name of the training stage (e.g. "encoder-era5").

        Returns:
            The saved checkpoint.

        Raises:
            ValueError: If more than one callback has a best checkpoint.

        """
        checkpoint_dir = self.fitter.build_run_directory(trainer) / "checkpoints"
        checkpoint_name = f"{stage_name}.epoch={trainer.current_epoch}-step={trainer.global_step}.ckpt"
        # Check for existing best checkpoints
        best_model_paths = set(
            filter(
                None,
                (
                    str(getattr(callback, "best_model_path", ""))
                    for callback in trainer.checkpoint_callbacks
                ),
            )
        )
        if not best_model_paths:
            # Save a new checkpoint at the desired path
            trainer.save_checkpoint(
                checkpoint_dir / checkpoint_name, weights_only=False
            )
        elif len(best_model_paths) == 1:
            # Move a checkpoint that already exists to the desired path
            best_model_path = Path(best_model_paths.pop())
            checkpoint_name = f"{stage_name}.{best_model_path.name}"
            if trainer.is_global_zero:
                shutil.move(best_model_path, checkpoint_dir / checkpoint_name)
            # Ensure all ranks see the moved file before proceeding
            trainer.strategy.barrier()
        else:
            msg = f"Cannot determine which of {len(best_model_paths)} checkpoints to save."
            raise ValueError(msg)
        if trainer.is_global_zero:
            log.info(
                "Saved %s checkpoint to %s.",
                stage_name,
                checkpoint_dir / checkpoint_name,
            )
        return CheckpointFile(checkpoint_dir / checkpoint_name)

    def _train_stage_decoder(
        self,
        model: EncodeProcessDecode,
        *,
        train_cfg: DictConfig,
        checkpoint_dir: Path | None,
    ) -> None:
        """Train the decoder of the model on the combined latent space of its frozen encoders."""
        decoder_model = DecoderStage(
            **self.data_context.to_kwargs(),
            **self.training_context.to_kwargs(),
            decoder=model.decoder,
            encoders=model.encoders,
            finaliser=model.finaliser,
            name=f"{model.output_space.name}_decoder".replace("-", "_"),
        )
        log.info(
            "Training decoder: latent %s -> output %s",
            model.decoder.data_space_in.chw,
            model.decoder.data_space_out.chw,
        )
        self._fit_stage(
            decoder_model, "decoder", train_cfg=train_cfg, checkpoint_dir=checkpoint_dir
        )

    def _train_stage_encoders(
        self,
        model: EncodeProcessDecode,
        *,
        train_cfg: DictConfig,
        checkpoint_dir: Path | None,
    ) -> None:
        """Train each encoder of the model separately with a disposable decoder."""
        data_context = self.data_context
        for encoder in model.encoders:
            encoder_model = EncoderStage(
                **dataclasses.replace(
                    data_context,
                    channel_names=self.data_module.datasets[
                        encoder.name
                    ].variable_names,
                ).to_kwargs(),
                **self.training_context.to_kwargs(),
                decoder=self.config["model"]["decoder"],
                encoder=encoder,
                name=f"{encoder.name}_encoder".replace("-", "_"),
            )
            log.info(
                "Training encoder-%s: input %s -> latent %s",
                encoder.name,
                encoder.data_space_in.chw,
                encoder.data_space_out.chw,
            )
            self._fit_stage(
                encoder_model,
                f"encoder-{encoder.name}",
                train_cfg=train_cfg,
                checkpoint_dir=checkpoint_dir,
            )

    def _train_stage_finetune(
        self, model: EncodeProcessDecode, *, train_cfg: DictConfig
    ) -> Trainer:
        """Unfreeze the full model and finetune it end to end."""
        model.unfreeze()
        trainer = self.fitter.fit(model, config=train_cfg, job_stage="finetune")
        self._save_stage_checkpoint(trainer, "finetune")
        return trainer

    def _train_stage_processor(
        self,
        model: EncodeProcessDecode,
        *,
        train_cfg: DictConfig,
        checkpoint_dir: Path | None,
    ) -> None:
        """Train the processor of the model with frozen encoders and decoder.

        The processor trains with the rollout strategy of the full model, so that it
        trains in the same mode as the full model is finetuned and evaluated.
        """
        strategy = model.rollout_strategy
        processor_model = ProcessorStage(
            **self.data_context.to_kwargs(),
            **self.training_context.to_kwargs(),
            decoder=model.decoder,
            encoders=model.encoders,
            finaliser=model.finaliser,
            name=f"processor_{model.n_history_steps}_to_{model.n_forecast_steps}",
            processor=model.processor,
            relaxation_tau=strategy.relaxation_tau,
            rollout_space=strategy.space,
            skip_anchor=strategy.anchor,
        )
        log.info(
            "Training processor: history (%d, %d, %d, %d) -> forecast (%d, %d, %d, %d)",
            model.processor.n_history_steps,
            *model.processor.data_space.chw,
            model.processor.n_forecast_steps,
            *model.processor.data_space.chw,
        )
        self._fit_stage(
            processor_model,
            "processor",
            train_cfg=train_cfg,
            checkpoint_dir=checkpoint_dir,
        )

    def _verify_model_matches_data(self) -> None:
        """Check that the data has the shape that the model was trained with.

        Inputs are matched by name, since models look up each input by its name.

        Raises:
            ValueError: If the input spaces, output space or window lengths differ.

        """
        model_inputs = {space.name: space for space in self.model.input_spaces}
        data_inputs = {space.name: space for space in self.data_module.input_spaces}
        mismatches = [
            f"input '{name}' is {model_inputs.get(name, 'missing')} in the model but "
            f"{data_inputs.get(name, 'missing')} in the data"
            for name in sorted(model_inputs.keys() | data_inputs.keys())
            if model_inputs.get(name) != data_inputs.get(name)
        ]
        if self.model.output_space != self.data_module.output_space:
            mismatches.append(
                f"output is {self.model.output_space} in the model but "
                f"{self.data_module.output_space} in the data"
            )
        mismatches.extend(
            f"{key} is {getattr(self.model, key)} in the model but "
            f"{getattr(self.data_module, key)} in the data"
            for key in ("n_history_steps", "n_forecast_steps")
            if getattr(self.model, key) != getattr(self.data_module, key)
        )
        if mismatches:
            msg = (
                "The checkpointed model does not match the configured data: "
                + "; ".join(mismatches)
                + ". Check the 'variables' and 'window' settings."
            )
            raise ValueError(msg)

    def evaluate(self) -> None:
        """Evaluate a trained model."""
        # Configure the trainer with evaluation callbacks and loggers
        log.info("Configuring model for evaluation.")
        trainer = self.fitter.build_trainer(
            config=self.config["evaluate"], project="evaluate"
        )
        # Log evaluation details
        log.info(
            "Starting evaluation using %d threads across %d %s device(s).",
            torch.get_num_threads(),
            trainer.num_devices,
            get_device_name(trainer.accelerator.name()),
        )

        # Evaluate the model
        trainer.test(
            model=self.model,
            datamodule=self.data_module,
        )

    def train(self) -> Trainer:
        """Train a model in a single stage.

        If this ModelService was loaded from a checkpoint, training resumes from it.

        Raises:
            ValueError: If single-stage training cannot train the model.

        """
        self.model.verify_single_stage_trainable()
        if self.checkpoint_file:
            log.info(
                "Resuming single-stage training from %s.", self.checkpoint_file.path
            )
        return self.fitter.fit(
            self.model,
            config=self.config["train"],
            checkpoint_file=self.checkpoint_file,
        )

    def train_multistage(self, *, checkpoint_dir: Path | None = None) -> Trainer:
        """Train an EncodeProcessDecode model in multiple stages.

        1. encoders
        2. decoder
        3. processor
        4. finetune

        Each stage shares its modules with the full model, so training a stage trains
        those modules of the full model.

        Args:
            checkpoint_dir: Optional directory to load checkpoints from. If provided,
                training will skip any stages for which a checkpoint exists in this
                directory, and load the weights from that checkpoint instead.
                Checkpoints are expected to be named in the format
                ``<stage>.epoch=<epoch>-step=<step>.ckpt``.

        Raises:
            TypeError: If the model is not an instance of ``EncodeProcessDecode``.

        """
        model = self.model
        if not isinstance(model, EncodeProcessDecode):
            msg = (
                "Multistage training is only supported for EncodeProcessDecode models."
            )
            raise TypeError(msg)

        log.info("Preparing to train the encoders...")
        self._train_stage_encoders(
            model,
            train_cfg=self._merged_config("encoders"),
            checkpoint_dir=checkpoint_dir,
        )

        log.info("Preparing to train the decoder...")
        self._train_stage_decoder(
            model,
            train_cfg=self._merged_config("decoder"),
            checkpoint_dir=checkpoint_dir,
        )

        log.info("Preparing to train the processor...")
        self._train_stage_processor(
            model,
            train_cfg=self._merged_config("processor"),
            checkpoint_dir=checkpoint_dir,
        )

        log.info("Preparing to finetune...")
        return self._train_stage_finetune(
            model, train_cfg=self._merged_config("finetune")
        )
