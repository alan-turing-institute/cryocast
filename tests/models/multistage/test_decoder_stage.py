import dataclasses
import logging
from collections.abc import Callable
from typing import Any

import pytest
import torch
from omegaconf import DictConfig, OmegaConf

from cryocast.models.decoders import NaiveLinearDecoder
from cryocast.models.encoders import BaseEncoder, EncoderCollection
from cryocast.models.finalisers import Finaliser
from cryocast.models.multistage import DecoderStage
from cryocast.types import DataContext, DataSpace, TrainingContext


class TestDecoderStage:
    def test_forward_shape(
        self,
        decoder_stage: DecoderStage,
        cfg_input_space: DictConfig,
        cfg_output_space: DictConfig,
    ) -> None:
        batch_size = 2
        result = decoder_stage(
            {
                "test-input": torch.rand(
                    batch_size,
                    1,
                    cfg_input_space["channels"],
                    *cfg_input_space["shape"],
                ),
                "persistence": torch.rand(
                    batch_size,
                    1,
                    cfg_output_space["channels"],
                    *cfg_output_space["shape"],
                ),
            }
        )
        assert result.shape == (
            batch_size,
            1,
            cfg_output_space["channels"],
            *cfg_output_space["shape"],
        )

    def test_forward_applies_finaliser_with_persistence_anchor(
        self,
        make_decoder_stage: Callable[..., DecoderStage],
        encoders: EncoderCollection,
        cfg_input_space: DictConfig,
        cfg_output_space: DictConfig,
    ) -> None:
        """With an additive skip connection, a zero decoder output gives persistence."""
        decoder_stage = make_decoder_stage(
            encoders, finaliser={"skip_connection": {"method": "additive"}}
        )
        for parameter in decoder_stage.decoder.parameters():
            torch.nn.init.zeros_(parameter)
        persistence = torch.rand(
            2, 1, cfg_output_space["channels"], *cfg_output_space["shape"]
        )

        result = decoder_stage(
            {
                "test-input": torch.rand(
                    2, 1, cfg_input_space["channels"], *cfg_input_space["shape"]
                ),
                "persistence": persistence,
            }
        )

        torch.testing.assert_close(result, persistence)

    @pytest.mark.parametrize(
        "skip_connection",
        [None, {"method": "additive"}],
        ids=["no-skip", "additive-skip"],
    )
    @pytest.mark.parametrize("n_history_steps", [2, 3], ids=["2-steps", "3-steps"])
    def test_process_batch_aligns_timesteps(
        self,
        make_decoder_stage: Callable[..., DecoderStage],
        data_context: DataContext,
        encoders: EncoderCollection,
        *,
        skip_connection: dict[str, str] | None,
        n_history_steps: int,
        cfg_input_space: DictConfig,
        cfg_output_space: DictConfig,
    ) -> None:
        # Predict only channel 2 of a 3-channel target group, so that the selection of
        # target variables is visible in the processed batch.
        context = dataclasses.replace(data_context, target_variable_indices=[2])
        decoder_stage = make_decoder_stage(
            encoders,
            context=context,
            finaliser={"skip_connection": skip_connection},
        )
        batch_size = 2
        test_input = torch.rand(
            batch_size,
            n_history_steps,
            cfg_input_space["channels"],
            *cfg_input_space["shape"],
        )
        target = torch.rand(batch_size, n_history_steps, 3, *cfg_output_space["shape"])

        processed = decoder_stage.process_batch(
            {"test-input": test_input, "target": target}
        )

        # The latent input and physical target must represent the same timestamp. If the
        # decoder is trained on t=-2 -> t=-1 instead, a future latent predicted by the
        # processor is advanced by the decoder a second time (issue #562). Persistence
        # comes from the previous state (t=-2) whether or not there is a skip connection,
        # so that a residual decoder does not learn that the increment is always zero.
        assert set(processed) == {"test-input", "target", "persistence"}
        assert torch.equal(processed["test-input"], test_input[:, -1].unsqueeze(1))
        assert torch.equal(processed["target"], target[:, -1, [2], :, :].unsqueeze(1))
        assert torch.equal(
            processed["persistence"], target[:, -2, [2], :, :].unsqueeze(1)
        )

        # The processed batch must be directly usable by forward()
        processed.pop("target")
        assert decoder_stage(processed).shape == (
            batch_size,
            1,
            cfg_output_space["channels"],
            *cfg_output_space["shape"],
        )

    def test_multiple_encoders_are_combined(
        self,
        make_decoder_stage: Callable[..., DecoderStage],
        make_encoder: Callable[[DataSpace], BaseEncoder],
        *,
        cfg_input_space: DictConfig,
        cfg_output_space: DictConfig,
    ) -> None:
        # A second input with a different channel count
        first_encoder = make_encoder(DataSpace.from_dict(cfg_input_space))
        second_encoder = make_encoder(DataSpace(2, "second-input", (16, 16)))
        decoder_stage = make_decoder_stage(
            EncoderCollection([first_encoder, second_encoder])
        )
        # The decoder reads from the concatenation of all encoder latent spaces
        assert decoder_stage.encoders.names == ["test-input", "second-input"]
        assert decoder_stage.decoder.data_space_in.channels == (
            first_encoder.data_space_out.channels
            + second_encoder.data_space_out.channels
        )

        batch_size = 2
        n_history_steps = 2
        batch = {
            "test-input": torch.rand(
                batch_size,
                n_history_steps,
                cfg_input_space["channels"],
                *cfg_input_space["shape"],
            ),
            "second-input": torch.rand(
                batch_size,
                n_history_steps,
                second_encoder.data_space_in.channels,
                *second_encoder.data_space_in.shape,
            ),
            "target": torch.rand(
                batch_size,
                n_history_steps,
                cfg_output_space["channels"],
                *cfg_output_space["shape"],
            ),
        }

        processed = decoder_stage.process_batch(batch)

        # Every encoder input is sliced at the target timestamp
        for name in decoder_stage.encoders.names:
            assert torch.equal(processed[name], batch[name][:, -1].unsqueeze(1))
        processed.pop("target")
        assert decoder_stage(processed).shape == (
            batch_size,
            1,
            cfg_output_space["channels"],
            *cfg_output_space["shape"],
        )

    @pytest.mark.parametrize(
        ("n_history_steps", "target_variable_indices", "match"),
        [
            (1, [0], "at least two history steps"),
            (2, [0, 1], "target_variable_indices selects"),
        ],
        ids=["single-history-step", "variable-indices-channel-mismatch"],
    )
    def test_constructor_rejects_invalid_arguments(
        self,
        make_decoder_stage: Callable[..., DecoderStage],
        data_context: DataContext,
        encoders: EncoderCollection,
        *,
        n_history_steps: int,
        target_variable_indices: list[int],
        match: str,
    ) -> None:
        context = dataclasses.replace(
            data_context,
            n_history_steps=n_history_steps,
            target_variable_indices=target_variable_indices,
        )
        with pytest.raises(ValueError, match=match):
            make_decoder_stage(encoders, context=context)

    def test_encoder_parameters_are_frozen(self, decoder_stage: DecoderStage) -> None:
        assert all(
            not param.requires_grad
            for encoder in decoder_stage.encoders
            for param in encoder.parameters()
        )

    def test_train_keeps_frozen_encoders_in_eval_mode(
        self, decoder_stage: DecoderStage
    ) -> None:
        decoder_stage.eval()
        for encoder in decoder_stage.encoders:
            encoder.train()

        decoder_stage.train()

        assert decoder_stage.training
        assert all(not encoder.training for encoder in decoder_stage.encoders)

    def test_trains_the_modules_it_is_given(
        self,
        data_context: DataContext,
        training_context: TrainingContext,
        encoders: EncoderCollection,
        cfg_metrics: list[dict[str, Any]],
    ) -> None:
        decoder = NaiveLinearDecoder(
            data_space_in=encoders.latent_space,
            data_space_out=data_context.output_space,
        ).freeze()
        # The gated skip connection has weights
        finaliser = Finaliser(
            data_space=data_context.output_space,
            skip_connection={"method": "gated"},
        ).freeze()

        decoder_stage = DecoderStage(
            **data_context.to_kwargs(),
            **training_context.to_kwargs(),
            decoder=decoder,
            encoders=encoders,
            finaliser=finaliser,
            name="target_decoder",
        )

        assert decoder_stage.encoders is encoders
        assert decoder_stage.decoder is decoder
        assert decoder_stage.finaliser is finaliser
        assert not decoder.frozen
        assert not finaliser.frozen
        assert all(p.requires_grad for p in finaliser.parameters())
        # Single-channel metrics skipped by the multi-channel encoder stage are restored
        assert set(decoder_stage.validation_metrics.keys()) == {
            spec["name"] for spec in cfg_metrics
        }

    # Parametrizing `cfg_loss` overrides the shared fixture of that name, which the
    # `decoder_stage` fixture consumes even though this test does not request it. The
    # warning is logged while that fixture builds the stage, so it is read from the
    # "setup" phase records: if the stage is ever built in the test body instead,
    # switch to `caplog.records`.
    @pytest.mark.usefixtures("decoder_stage")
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
            and "has no effect on DecoderStage" in r.getMessage()
        ]
        assert bool(records) is expect_warning
