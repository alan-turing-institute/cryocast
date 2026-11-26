import copy
import dataclasses
import logging
from typing import Any, ClassVar

from omegaconf import DictConfig

from cryocast.models import EncodeProcessDecode
from cryocast.types import DataContext, RolloutStrategy, TrainingContext

from .decoder_stage import DecoderStage

logger = logging.getLogger(__name__)


class ProcessorStage(EncodeProcessDecode):
    # Parameters that should be excluded from hyperparameter logging
    ignored_hparams: ClassVar[frozenset[str]] = EncodeProcessDecode.ignored_hparams | {
        "decoder_model",
    }

    def __init__(
        self,
        processor: DictConfig,
        decoder_model: DecoderStage,
        mask_dir: str | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialise a ProcessorStage with a trainable processor.

        - copy encoders from DecoderStage and freeze their parameters
        - copy the decoder and finaliser from DecoderStage and freeze their parameters
        """
        super().__init__(
            encoders=[
                copy.deepcopy(encoder).freeze() for encoder in decoder_model.encoders
            ],
            processor=processor,
            decoder=copy.deepcopy(decoder_model.decoder).freeze(),
            finaliser=copy.deepcopy(decoder_model.finaliser).freeze(),
            mask_dir=mask_dir,
            **kwargs,
        )

    @classmethod
    def from_template(
        cls,
        *,
        data_context: DataContext,
        training_context: TrainingContext,
        processor: DictConfig,
        decoder_model: DecoderStage,
        rollout_strategy: RolloutStrategy,
    ) -> "ProcessorStage":
        """Create a ProcessorStage from a trained DecoderStage.

        The encoders, decoder and finaliser come from the DecoderStage. Give the
        rollout strategy of the full model, so that the processor trains in the same
        mode as the full model is finetuned and evaluated.

        Args:
            data_context: The data context of the full model.
            training_context: The training context of the full model.
            processor: Config for the trainable processor.
            decoder_model: Trained DecoderStage that supplies the frozen encoders,
                decoder and finaliser.
            rollout_strategy: The rollout strategy of the full model.

        """
        stage_context = dataclasses.replace(
            data_context, input_spaces=decoder_model.input_spaces
        )
        return cls(
            **stage_context.to_kwargs(),
            **training_context.to_kwargs(),
            decoder_model=decoder_model,
            name=f"processor_{data_context.n_history_steps}_to_{data_context.n_forecast_steps}",
            processor=processor,
            relaxation_tau=rollout_strategy.relaxation_tau,
            rollout_space=rollout_strategy.space,
            skip_anchor=rollout_strategy.anchor,
        )
