import dataclasses
import logging
from pathlib import Path
from typing import Any

import lightning
import numpy as np
import pytest
import torch
from omegaconf import DictConfig, OmegaConf

from cryocast.model_service.checkpoints import CheckpointFile, LegacyCheckpointFile
from cryocast.models.multistage import EncoderStage
from cryocast.types import DataContext, DataSpace, TrainingContext


class TestEncoderStage:
    def test_forward_reconstructs_input_without_finaliser(
        self, encoder_stage: EncoderStage, cfg_input_space: DictConfig
    ) -> None:
        batch_size = 2
        shape = (batch_size, 1, cfg_input_space["channels"], *cfg_input_space["shape"])

        result = encoder_stage({"target": torch.rand(shape)})

        # The disposable decoder has no finaliser, so it needs no persistence
        assert not hasattr(encoder_stage, "finaliser")
        assert result.shape == shape

    def test_process_batch_extracts_first_timestep(
        self, encoder_stage: EncoderStage, cfg_input_space: DictConfig
    ) -> None:
        batch_size = 2
        n_history_steps = 3
        test_input = torch.rand(
            batch_size,
            n_history_steps,
            cfg_input_space["channels"],
            *cfg_input_space["shape"],
        )

        processed = encoder_stage.process_batch({"test-input": test_input})

        assert torch.equal(processed["target"], test_input[:, 0].unsqueeze(1))

    def test_single_channel_metrics_are_disabled_for_multi_channel_input(
        self, encoder_stage: EncoderStage
    ) -> None:
        assert set(encoder_stage.validation_metrics.keys()) == {"mae", "rmse", "ssim"}

    def test_checkpoint_loads_with_weights_only(
        self,
        encoder_stage: EncoderStage,
        cfg_metrics: list[dict[str, Any]],
        tmp_path: Path,
    ) -> None:
        """The input data space is saved as a plain dict and restored on loading."""
        checkpoint_file = tmp_path / "encoder.ckpt"
        torch.save(
            {
                "hyper_parameters": dict(encoder_stage.hparams),
                "pytorch-lightning_version": lightning.__version__,
                "state_dict": encoder_stage.state_dict(),
            },
            checkpoint_file,
        )

        loaded = EncoderStage.load_from_checkpoint(
            checkpoint_file, metrics=cfg_metrics, weights_only=True
        )

        assert isinstance(encoder_stage.hparams["data_space_in"], dict)
        assert loaded.encoder.data_space_in == encoder_stage.encoder.data_space_in

    def test_upgraded_legacy_checkpoint_loads(
        self,
        encoder_stage: EncoderStage,
        cfg_metrics: list[dict[str, Any]],
        tmp_path: Path,
    ) -> None:
        """Finaliser options in the decoder of an encoder stage are removed."""
        hyper_parameters = dict(encoder_stage.hparams)
        hyper_parameters["decoder"] = {
            **hyper_parameters["decoder"],
            "mask_type": "active",
            "restrict_range": "sigmoid",
            "skip_connection": {"method": "additive"},
        }
        path = tmp_path / "checkpoints" / "encoder-test-input.epoch=1-step=1.ckpt"
        path.parent.mkdir()
        torch.save(
            {
                "hyper_parameters": hyper_parameters,
                "pytorch-lightning_version": lightning.__version__,
                "state_dict": encoder_stage.state_dict(),
            },
            path,
        )

        checkpoint_file = LegacyCheckpointFile(CheckpointFile(path)).upgrade()
        checkpoint_file.load_dict()
        loaded = EncoderStage.load_from_checkpoint(
            checkpoint_file.path, metrics=cfg_metrics, weights_only=True
        )

        assert "finaliser" not in loaded.hparams
        assert loaded.hparams["decoder"] == encoder_stage.hparams["decoder"]

    def test_dataset_name_returns_input_space_name(
        self, encoder_stage: EncoderStage
    ) -> None:
        assert encoder_stage.dataset_name == "test-input"

    def test_from_template_reconstructs_one_input_of_the_full_model(
        self,
        data_context: DataContext,
        training_context: TrainingContext,
        cfg_decoder: DictConfig,
        cfg_encoders: DictConfig,
        cfg_input_space: DictConfig,
        tmp_path: Path,
    ) -> None:
        # The target land mask is on another grid, so the stage must not load it
        np.save(tmp_path / "land_mask.npy", np.ones((8, 8)))
        encoder_stage = EncoderStage.from_template(
            data_context=dataclasses.replace(data_context, mask_dir=str(tmp_path)),
            training_context=training_context,
            channel_names=["channel-0", "channel-1", "channel-2", "channel-3"],
            data_space_in=DataSpace.from_dict(cfg_input_space),
            decoder=cfg_decoder,
            encoder=cfg_encoders["test-input"],
            latent_space=cfg_encoders["latent_space"],
        )

        assert encoder_stage.hemisphere == data_context.hemisphere
        assert encoder_stage.n_forecast_steps == data_context.n_forecast_steps
        assert encoder_stage.n_history_steps == data_context.n_history_steps
        assert encoder_stage.encoder.data_space_out.shape == tuple(
            cfg_encoders["latent_space"]
        )
        assert encoder_stage.name == "test_input_encoder"
        # The encoder stage reconstructs its own input, not the forecast target
        assert [s.to_dict() for s in encoder_stage.input_spaces] == [cfg_input_space]
        assert encoder_stage.output_space.to_dict() == cfg_input_space
        assert encoder_stage.target_variable_indices == []

    # Parametrizing `cfg_loss` overrides the shared fixture of that name, which the
    # `encoder_stage` fixture consumes even though this test does not request it. The
    # warning is logged while that fixture builds the stage, so it is read from the
    # "setup" phase records: if the stage is ever built in the test body instead,
    # switch to `caplog.records`.
    @pytest.mark.usefixtures("encoder_stage")
    @pytest.mark.parametrize(
        ("cfg_loss", "expect_warning"),
        [
            (
                OmegaConf.create(
                    {"_target_": "torch.nn.HuberLoss", "lead_time_exponent": 2.0}
                ),
                True,
            ),
            (OmegaConf.create({"_target_": "torch.nn.HuberLoss"}), False),
        ],
        ids=["weighted", "unweighted"],
    )
    def test_warns_when_lead_time_weighting_ignored(
        self,
        caplog: pytest.LogCaptureFixture,
        *,
        expect_warning: bool,
    ) -> None:
        records = [
            r
            for r in caplog.get_records("setup")
            if r.levelno == logging.WARNING
            and "has no effect on EncoderStage" in r.getMessage()
        ]
        assert bool(records) is expect_warning
