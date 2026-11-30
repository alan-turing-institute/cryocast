import dataclasses
import logging
from pathlib import Path

import lightning
import numpy as np
import pytest
import torch
from omegaconf import DictConfig, OmegaConf

from cryocast.model_service.checkpoints import CheckpointFile
from cryocast.model_service.legacy_checkpoints import LegacyCheckpointFile
from cryocast.models.encoders import CNNEncoder, EncoderCollection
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
        data_context: DataContext,
        training_context: TrainingContext,
        cfg_decoder: DictConfig,
        tmp_path: Path,
    ) -> None:
        """The hyperparameters hold plain types, and the weights load into a new stage."""
        path = tmp_path / "encoder-test-input.epoch=1-step=1.ckpt"
        torch.save(
            {
                "hyper_parameters": dict(encoder_stage.hparams),
                "pytorch-lightning_version": lightning.__version__,
                "state_dict": encoder_stage.state_dict(),
            },
            path,
        )

        ckpt_state = CheckpointFile(path).load_dict()
        new_stage = EncoderStage(
            **data_context.to_kwargs(),
            **training_context.to_kwargs(),
            decoder=cfg_decoder,
            encoder=encoder_stage.encoder,
            name="test_input_encoder",
        )
        new_stage.load_state_dict(ckpt_state["state_dict"])

        # The encoder is a module of the full model, so it is not a hyperparameter
        assert "encoder" not in ckpt_state["hyper_parameters"]

    def test_upgraded_legacy_checkpoint_loads(
        self,
        encoder_stage: EncoderStage,
        tmp_path: Path,
    ) -> None:
        """Finaliser options in the decoder of a legacy encoder stage are removed."""
        hyper_parameters = dict(encoder_stage.hparams)
        hyper_parameters["decoder"] = {
            **hyper_parameters["decoder"],
            "mask_type": "active",
            "restrict_range": "sigmoid",
            "skip_connection": {"method": "additive"},
        }
        # Legacy encoder stages saved the config of their encoder
        hyper_parameters["encoder"] = {
            "_target_": "cryocast.models.encoders.NaiveLinearEncoder"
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

        ckpt_state = LegacyCheckpointFile(CheckpointFile(path)).upgrade().load_dict()
        encoder_stage.load_state_dict(ckpt_state["state_dict"])

        assert "finaliser" not in ckpt_state["hyper_parameters"]
        assert (
            ckpt_state["hyper_parameters"]["decoder"]
            == encoder_stage.hparams["decoder"]
        )

    def test_dataset_name_returns_input_space_name(
        self, encoder_stage: EncoderStage
    ) -> None:
        assert encoder_stage.dataset_name == "test-input"

    def test_reconstructs_the_input_of_its_encoder(
        self,
        data_context: DataContext,
        training_context: TrainingContext,
        encoders: EncoderCollection,
        cfg_decoder: DictConfig,
        cfg_encoders: DictConfig,
        cfg_input_space: DictConfig,
        tmp_path: Path,
    ) -> None:
        # The target land mask is on another grid, so the stage must not load it
        np.save(tmp_path / "land_mask.npy", np.ones((8, 8)))
        encoder_stage = EncoderStage(
            **dataclasses.replace(data_context, mask_dir=str(tmp_path)).to_kwargs(),
            **training_context.to_kwargs(),
            decoder=cfg_decoder,
            encoder=encoders[0],
            name="test_input_encoder",
        )

        assert encoder_stage.hemisphere == data_context.hemisphere
        assert encoder_stage.n_forecast_steps == data_context.n_forecast_steps
        assert encoder_stage.n_history_steps == data_context.n_history_steps
        assert encoder_stage.encoder.data_space_out.shape == tuple(
            cfg_encoders["latent_space"]
        )
        # The encoder stage reconstructs its own input, not the forecast target
        assert [s.to_dict() for s in encoder_stage.input_spaces] == [cfg_input_space]
        assert encoder_stage.output_space.to_dict() == cfg_input_space
        assert encoder_stage.target_variable_indices == []

    def test_trains_the_encoder_it_is_given(
        self,
        data_context: DataContext,
        training_context: TrainingContext,
        cfg_decoder: DictConfig,
        cfg_input_space: DictConfig,
    ) -> None:
        # A CNNEncoder has weights, so that freezing is visible
        encoder = CNNEncoder(
            data_space_in=DataSpace.from_dict(cfg_input_space),
            latent_space=(8, 8),
            n_layers=1,
        ).freeze()

        encoder_stage = EncoderStage(
            **data_context.to_kwargs(),
            **training_context.to_kwargs(),
            decoder=cfg_decoder,
            encoder=encoder,
            name="test_input_encoder",
        )

        assert encoder_stage.encoder is encoder
        assert not encoder.frozen
        assert all(p.requires_grad for p in encoder.parameters())

    # Parametrising `cfg_loss` overrides the shared fixture of that name, which the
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
