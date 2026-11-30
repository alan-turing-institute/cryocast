import logging
from functools import partial
from typing import TYPE_CHECKING

from cryocast.models import BaseModel, EncodeProcessDecode

from .decoder_stage import DecoderStage
from .encoder_stage import EncoderStage
from .processor_stage import ProcessorStage
from .training_stage import TrainingStage

if TYPE_CHECKING:
    from cryocast.models.encoders import BaseEncoder
    from cryocast.types import DataContext, TrainingContext

log = logging.getLogger(__name__)


def extract_stages(
    model: BaseModel,
    data_context: "DataContext",
    training_context: "TrainingContext",
) -> list[TrainingStage]:
    """Return the stages that train a model in multistage training.

    1. each encoder, with a disposable decoder
    2. the decoder, with frozen encoders
    3. the processor, with frozen encoders and decoder
    4. finetune the full model

    Args:
        model: The model to train.
        data_context: The model arguments that come from the data.
        training_context: The configs that each stage trains with.

    Raises:
        TypeError: If this model type does not support multistage training.
        ValueError: If the model was built from a decoder module, not a decoder
            config, so the encoder stages cannot make their disposable decoders.

    """
    if not isinstance(model, EncodeProcessDecode):
        msg = f"Multistage training not supported for a {type(model).__name__} model."
        raise TypeError(msg)

    if model.decoder_cfg is None:
        msg = (
            "Multistage training needs the decoder config, to make a disposable "
            "decoder for each encoder stage."
        )
        raise ValueError(msg)
    decoder_cfg = model.decoder_cfg

    def encoder_stage(encoder: "BaseEncoder") -> EncoderStage:
        log.info(
            "Training encoder-%s: input %s -> latent %s",
            encoder.name,
            encoder.data_space_in.chw,
            encoder.data_space_out.chw,
        )
        return EncoderStage(
            **data_context.for_input(encoder.name).to_kwargs(),
            **training_context.to_kwargs(),
            decoder=decoder_cfg,
            encoder=encoder,
            name=f"{encoder.name}_encoder".replace("-", "_"),
        )

    def decoder_stage() -> DecoderStage:
        log.info(
            "Training decoder: latent %s -> output %s",
            model.decoder.data_space_in.chw,
            model.decoder.data_space_out.chw,
        )
        return DecoderStage(
            **data_context.to_kwargs(),
            **training_context.to_kwargs(),
            decoder=model.decoder,
            encoders=model.encoders,
            finaliser=model.finaliser,
            name=f"{model.output_space.name}_decoder".replace("-", "_"),
        )

    def processor_stage() -> ProcessorStage:
        # Train with the rollout strategy of the full model, so that the processor
        # trains in the same mode as the full model is finetuned and evaluated
        log.info(
            "Training processor: history (%d, %d, %d, %d) -> forecast (%d, %d, %d, %d)",
            model.processor.n_history_steps,
            *model.processor.data_space.chw,
            model.processor.n_forecast_steps,
            *model.processor.data_space.chw,
        )
        strategy = model.rollout_strategy
        return ProcessorStage(
            **data_context.to_kwargs(),
            **training_context.to_kwargs(),
            decoder=model.decoder,
            encoders=model.encoders,
            finaliser=model.finaliser,
            name=f"processor_{model.n_history_steps}_to_{model.n_forecast_steps}",
            processor=model.processor,
            relaxation_tau=strategy.relaxation_tau,
            rollout_space=strategy.space,
            skip_anchor=strategy.anchor,
            trade_compute_for_memory=model.trade_compute_for_memory,
        )

    return [
        *(
            TrainingStage(
                f"encoder-{encoder.name}", "encoders", partial(encoder_stage, encoder)
            )
            for encoder in model.encoders
        ),
        TrainingStage("decoder", "decoder", decoder_stage),
        TrainingStage("processor", "processor", processor_stage),
        # Finetune always trains, and unfreezes every trainable module
        TrainingStage("finetune", "finetune", model.unfreeze, resumable=False),
    ]
