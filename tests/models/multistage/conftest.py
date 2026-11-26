from collections.abc import Callable, Mapping
from typing import Any

import hydra
import pytest
from omegaconf import DictConfig

from cryocast.models.encoders import BaseEncoder, EncoderCollection
from cryocast.models.finalisers import Finaliser
from cryocast.models.multistage import DecoderStage, EncoderStage, ProcessorStage
from cryocast.types import DataContext, DataSpace, RolloutStrategy, TrainingContext


@pytest.fixture
def data_context(
    cfg_input_space: DictConfig, cfg_output_space: DictConfig
) -> DataContext:
    """The context of a full model with two history steps.

    DecoderStage requires at least two history steps.
    """
    return DataContext(
        hemisphere="north",
        input_spaces=[DataSpace.from_dict(cfg_input_space)],
        output_space=DataSpace.from_dict(cfg_output_space),
        n_history_steps=2,
        n_forecast_steps=1,
        target_variable_indices=[0],
    )


@pytest.fixture
def training_context(
    *,
    cfg_optimizer: DictConfig,
    cfg_scheduler: DictConfig,
    cfg_lr_scheduler: DictConfig,
    cfg_loss: DictConfig,
    cfg_metrics: list[dict[str, Any]],
) -> TrainingContext:
    """The training setup of a full model."""
    return TrainingContext(
        loss=cfg_loss,
        lr_scheduler=cfg_lr_scheduler,
        metrics=cfg_metrics,
        optimizer=cfg_optimizer,
        scheduler=cfg_scheduler,
    )


@pytest.fixture
def make_encoder(cfg_encoders: DictConfig) -> Callable[[DataSpace], BaseEncoder]:
    """Build an encoder for an input space."""

    def make(space: DataSpace) -> BaseEncoder:
        return hydra.utils.instantiate(
            cfg_encoders["test-input"],
            data_space_in=space,
            latent_space=cfg_encoders["latent_space"],
        )

    return make


@pytest.fixture
def encoders(
    make_encoder: Callable[[DataSpace], BaseEncoder], data_context: DataContext
) -> EncoderCollection:
    """The encoders of a full model, one for each input space."""
    return EncoderCollection([make_encoder(s) for s in data_context.input_spaces])


@pytest.fixture
def encoder_stage(
    encoders: EncoderCollection,
    data_context: DataContext,
    training_context: TrainingContext,
    cfg_decoder: DictConfig,
) -> EncoderStage:
    """An EncoderStage that trains the encoder of the test-input dataset."""
    return EncoderStage(
        **data_context.to_kwargs(),
        **training_context.to_kwargs(),
        decoder=cfg_decoder,
        encoder=encoders[0],
        name="test_input_encoder",
    )


@pytest.fixture
def make_decoder_stage(
    data_context: DataContext,
    training_context: TrainingContext,
    cfg_decoder: DictConfig,
) -> Callable[..., DecoderStage]:
    """Build a DecoderStage with a new decoder and finaliser on the given encoders."""

    def make(
        encoders: EncoderCollection,
        *,
        context: DataContext = data_context,
        decoder: DictConfig = cfg_decoder,
        finaliser: Mapping[str, Any] | None = None,
    ) -> DecoderStage:
        return DecoderStage(
            **context.to_kwargs(),
            **training_context.to_kwargs(),
            decoder=hydra.utils.instantiate(
                decoder,
                data_space_in=encoders.latent_space,
                data_space_out=context.output_space,
            ),
            encoders=encoders,
            finaliser=Finaliser(data_space=context.output_space, **(finaliser or {})),
            name="target_decoder",
        )

    return make


@pytest.fixture
def decoder_stage(
    make_decoder_stage: Callable[..., DecoderStage], encoders: EncoderCollection
) -> DecoderStage:
    """A DecoderStage on the encoders of the test-input dataset."""
    return make_decoder_stage(encoders)


@pytest.fixture
def make_processor_stage(
    data_context: DataContext,
    training_context: TrainingContext,
    cfg_processor: DictConfig,
) -> Callable[..., ProcessorStage]:
    """Build a ProcessorStage on the encoders, decoder and finaliser of a DecoderStage."""

    def make(
        decoder_stage: DecoderStage,
        *,
        context: DataContext = data_context,
        processor: DictConfig = cfg_processor,
        rollout_strategy: RolloutStrategy | None = None,
    ) -> ProcessorStage:
        strategy = rollout_strategy or RolloutStrategy.from_options()
        return ProcessorStage(
            **context.to_kwargs(),
            **training_context.to_kwargs(),
            decoder=decoder_stage.decoder,
            encoders=decoder_stage.encoders,
            finaliser=decoder_stage.finaliser,
            name="processor_2_to_1",
            processor=processor,
            relaxation_tau=strategy.relaxation_tau,
            rollout_space=strategy.space,
            skip_anchor=strategy.anchor,
        )

    return make
