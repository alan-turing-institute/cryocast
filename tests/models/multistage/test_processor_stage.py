import dataclasses
from collections.abc import Callable
from typing import Any

import pytest
import torch
from omegaconf import DictConfig
from typing_extensions import override

from cryocast.models.encoders import EncoderCollection
from cryocast.models.multistage import DecoderStage, ProcessorStage
from cryocast.models.objectives import LatentObjective
from cryocast.models.processors import BaseProcessor
from cryocast.types import (
    DataContext,
    DataSpace,
    ProcessorOutput,
    RolloutSpace,
    RolloutStrategy,
    SkipAnchorType,
    TensorNTCHW,
    TrainingContext,
)


class _CaptureLatentLossProcessor(BaseProcessor):
    """Test double that records latent supervision passed to the processor."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(computes_loss_in_latent_space=True, **kwargs)
        self.target: TensorNTCHW | None = None

    @override
    def rollout(
        self,
        x: TensorNTCHW,
        y: TensorNTCHW | None = None,
        *,
        has_data: torch.Tensor | None = None,
    ) -> ProcessorOutput:
        self.target = y
        prediction = x[:, -1:].expand(-1, self.n_forecast_steps, -1, -1, -1)
        return ProcessorOutput(prediction=prediction, loss=torch.tensor(0.0))


class TestProcessorStage:
    @pytest.fixture
    def processor_stage(
        self,
        make_processor_stage: Callable[..., ProcessorStage],
        decoder_stage: DecoderStage,
    ) -> ProcessorStage:
        return make_processor_stage(decoder_stage)

    def test_training_step_returns_prediction_target_and_loss(
        self,
        processor_stage: ProcessorStage,
        cfg_input_space: DictConfig,
        cfg_output_space: DictConfig,
    ) -> None:
        batch_size = 2
        batch = {
            "test-input": torch.rand(
                batch_size,
                2,
                cfg_input_space["channels"],
                *cfg_input_space["shape"],
            ),
            "target": torch.rand(
                batch_size,
                1,
                cfg_output_space["channels"],
                *cfg_output_space["shape"],
            ),
        }

        output = processor_stage.training_step(batch, 0)

        assert output.prediction.shape == (
            batch_size,
            1,
            cfg_output_space["channels"],
            *cfg_output_space["shape"],
        )
        assert torch.equal(output.target, batch["target"])
        assert output.loss.shape == torch.Size([])

    def test_training_step_uses_processor_supplied_loss(
        self,
        processor_stage: ProcessorStage,
        cfg_input_space: DictConfig,
        cfg_output_space: DictConfig,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # training_step only honours ProcessorOutput.loss with a LatentObjective;
        # otherwise it goes through self(batch).
        fixed_loss = torch.tensor(0.5)
        processor = processor_stage.processor
        n_forecast_steps = processor_stage.n_forecast_steps

        def fixed_loss_rollout(
            x: TensorNTCHW,
            _y: TensorNTCHW | None = None,
            **_kwargs: Any,
        ) -> ProcessorOutput:
            return ProcessorOutput(prediction=x[:, -n_forecast_steps:], loss=fixed_loss)

        monkeypatch.setattr(
            processor_stage, "objective", LatentObjective(processor_stage)
        )
        monkeypatch.setattr(processor, "rollout", fixed_loss_rollout)
        batch_size = 2
        batch = {
            "test-input": torch.rand(
                batch_size,
                2,
                cfg_input_space["channels"],
                *cfg_input_space["shape"],
            ),
            "future_test-input": torch.rand(
                batch_size,
                n_forecast_steps,
                cfg_input_space["channels"],
                *cfg_input_space["shape"],
            ),
            "target": torch.rand(
                batch_size,
                1,
                cfg_output_space["channels"],
                *cfg_output_space["shape"],
            ),
        }

        output = processor_stage.training_step(batch, 0)

        assert output.loss is fixed_loss
        assert output.prediction.shape == (
            batch_size,
            1,
            cfg_output_space["channels"],
            *cfg_output_space["shape"],
        )

    def test_latent_target_encodes_future_inputs(
        self,
        make_decoder_stage: Callable[..., DecoderStage],
        make_processor_stage: Callable[..., ProcessorStage],
        data_context: DataContext,
        encoders: EncoderCollection,
        *,
        cfg_input_space: DictConfig,
    ) -> None:
        context = dataclasses.replace(
            data_context,
            output_space=DataSpace(
                channels=1, name=cfg_input_space["name"], shape=cfg_input_space["shape"]
            ),
            target_variable_indices=[2],
        )
        decoder_stage = make_decoder_stage(encoders, context=context)
        processor_stage = make_processor_stage(
            decoder_stage,
            context=context,
            processor=DictConfig(
                {"_target_": f"{__name__}.{_CaptureLatentLossProcessor.__name__}"}
            ),
        )

        name = cfg_input_space["name"]
        input_encoder = processor_stage.encoders[0]
        history = torch.rand(2, 2, cfg_input_space["channels"], 16, 16)
        future = torch.rand(2, 1, cfg_input_space["channels"], 16, 16)
        expected_future_latent = input_encoder.rollout(future)

        processor_stage.training_step(
            {name: history, f"future_{name}": future, "target": future[:, :, 2:3]}, 0
        )

        capture = processor_stage.processor
        assert isinstance(capture, _CaptureLatentLossProcessor)
        assert capture.target is not None
        torch.testing.assert_close(capture.target, expected_future_latent)
        assert capture.target.shape[2] == processor_stage.processor.data_space.channels

    @pytest.mark.parametrize(
        "expected",
        [
            pytest.param(
                RolloutStrategy(RolloutSpace.LATENT, SkipAnchorType.INITIAL),
                id="latent-initial",
            ),
            pytest.param(
                RolloutStrategy(RolloutSpace.LATENT, SkipAnchorType.PREVIOUS),
                id="latent-previous",
            ),
            pytest.param(
                RolloutStrategy(RolloutSpace.PHYSICAL, SkipAnchorType.PREVIOUS),
                id="physical-previous",
            ),
        ],
    )
    def test_keeps_rollout_strategy(
        self,
        make_decoder_stage: Callable[..., DecoderStage],
        make_processor_stage: Callable[..., ProcessorStage],
        data_context: DataContext,
        encoders: EncoderCollection,
        *,
        cfg_input_space: DictConfig,
        expected: RolloutStrategy,
    ) -> None:
        # Physical rollout requires the target dataset to also be a model input
        context = dataclasses.replace(
            data_context,
            output_space=DataSpace(
                channels=1, name=cfg_input_space["name"], shape=cfg_input_space["shape"]
            ),
            target_variable_indices=[2],
        )
        processor_stage = make_processor_stage(
            make_decoder_stage(encoders, context=context),
            context=context,
            rollout_strategy=expected,
        )

        assert processor_stage.rollout_strategy == expected
        # The resolved options are saved, so that a checkpoint reloads the same strategy
        assert processor_stage.hparams["rollout_space"] == expected.space
        assert processor_stage.hparams["skip_anchor"] == expected.anchor

    def test_forwards_trade_compute_for_memory(
        self,
        data_context: DataContext,
        training_context: TrainingContext,
        decoder_stage: DecoderStage,
        cfg_processor: DictConfig,
    ) -> None:
        processor_stage = ProcessorStage(
            **data_context.to_kwargs(),
            **training_context.to_kwargs(),
            decoder=decoder_stage.decoder,
            encoders=decoder_stage.encoders,
            finaliser=decoder_stage.finaliser,
            name="processor_2_to_1",
            processor=cfg_processor,
            trade_compute_for_memory=True,
        )

        assert processor_stage.trade_compute_for_memory
        assert processor_stage.processor.recompute_steps
        # The option is saved, so that a checkpoint reloads with the same setting
        assert processor_stage.hparams["trade_compute_for_memory"]

    def test_shares_and_freezes_the_modules_of_the_decoder_stage(
        self,
        make_decoder_stage: Callable[..., DecoderStage],
        make_processor_stage: Callable[..., ProcessorStage],
        encoders: EncoderCollection,
        cfg_output_space: DictConfig,
    ) -> None:
        # The gated skip connection has weights
        decoder_stage = make_decoder_stage(
            encoders, finaliser={"skip_connection": {"method": "gated"}}
        )
        processor_stage = make_processor_stage(decoder_stage)
        target = torch.rand(
            2, 1, cfg_output_space["channels"], *cfg_output_space["shape"]
        )

        anchor = processor_stage._anchor_nchw(target)

        assert processor_stage.encoders is decoder_stage.encoders
        assert processor_stage.decoder is decoder_stage.decoder
        assert processor_stage.finaliser is decoder_stage.finaliser
        # The skip connection comes from the DecoderStage, so there is an anchor
        assert anchor is not None
        assert torch.equal(anchor, target[:, -1, [0]])
        # Only the processor trains, so the skip connection weights must not train
        for module in (
            processor_stage.encoders,
            processor_stage.decoder,
            processor_stage.finaliser,
        ):
            assert module.frozen
            assert all(not param.requires_grad for param in module.parameters())

    def test_train_keeps_frozen_modules_in_eval_mode(
        self, processor_stage: ProcessorStage
    ) -> None:
        processor_stage.eval()
        for encoder in processor_stage.encoders:
            encoder.train()
        processor_stage.decoder.train()

        processor_stage.train()

        assert processor_stage.training
        assert all(not encoder.training for encoder in processor_stage.encoders)
        assert not processor_stage.decoder.training
