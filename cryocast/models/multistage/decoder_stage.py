import copy
import dataclasses
import logging
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, ClassVar

import hydra
import torch
from omegaconf import DictConfig

from cryocast.losses import LeadTimeWeightedLoss
from cryocast.models import BaseModel
from cryocast.models.finalisers import Finaliser
from cryocast.types import DataContext, DataSpace, TensorNTCHW, TrainingContext

from .encoder_stage import EncoderStage

if TYPE_CHECKING:
    from cryocast.models.decoders import BaseDecoder

logger = logging.getLogger(__name__)


class DecoderStage(BaseModel):
    # Parameters that should be excluded from hyperparameter logging
    ignored_hparams: ClassVar[frozenset[str]] = BaseModel.ignored_hparams | {"encoders"}

    def __init__(
        self,
        decoder: DictConfig,
        encoders: list[EncoderStage],
        target_dataset_name: str,
        target_variable_indices: list[int],
        finaliser: Mapping[str, Any] | None = None,
        mask_dir: str | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialise a DecoderStage with frozen encoders and a trainable decoder.

        The finaliser is trained with the decoder, since a learned skip connection has
        weights.
        """
        super().__init__(
            mask_dir=mask_dir,
            target_variable_indices=target_variable_indices,
            **kwargs,
        )

        # This stage trains on a single time step so lead-time weighting is a no-op
        if isinstance(self.loss_fn, LeadTimeWeightedLoss):
            logger.warning(
                "lead_time_exponent=%s has no effect on %s, which trains on a single "
                "time step. It is still applied in the processor stage.",
                self.loss_fn.exponent,
                type(self).__name__,
            )

        # We require at least two history steps to train the decoder
        if self.n_history_steps < 2:  # noqa: PLR2004
            msg = f"DecoderStage requires at least two history steps: found {self.n_history_steps}."
            raise ValueError(msg)

        # Copy encoders from EncoderStages, freeze their parameters and register them.
        self.encoder_names = [encoder.dataset_name for encoder in encoders]
        self.encoders = [
            copy.deepcopy(encoder.encoder).freeze() for encoder in encoders
        ]
        for encoder in self.encoders:
            self.add_module(encoder.name, encoder)

        # Verify the output channels for each encoder
        for encoder in self.encoders:
            encoder.verify_output_channels(self.device)

        # Build combined latent DataSpace by summing channels across all encoders
        total_channels = sum(
            encoder.data_space_out.channels for encoder in self.encoders
        )
        combined_latent_space = DataSpace(
            channels=total_channels,
            name="combined_latent",
            shape=self.encoders[0].data_space_out.shape,
        )

        # Decode from combined latent space to the configured output space
        self.target_name = target_dataset_name
        self.decoder: BaseDecoder = hydra.utils.instantiate(
            decoder,
            data_space_in=combined_latent_space,
            data_space_out=self.output_space,
        )

        # Add a finaliser, which is trained with the decoder
        self.finaliser = Finaliser(
            data_space=self.output_space, mask_dir=mask_dir, **(finaliser or {})
        )

    @classmethod
    def from_template(
        cls,
        *,
        data_context: DataContext,
        training_context: TrainingContext,
        decoder: DictConfig,
        encoders: list[EncoderStage],
        target_dataset_name: str,
        finaliser: Mapping[str, Any] | None = None,
    ) -> "DecoderStage":
        """Create a DecoderStage from a list of trained EncoderStages.

        Args:
            data_context: The data context of the full model.
            training_context: The training context of the full model.
            decoder: Config for the trainable decoder.
            encoders: Trained EncoderStages, one for each input.
            target_dataset_name: Name of the dataset that holds the target.
            finaliser: Options for the finaliser.

        """
        stage_context = dataclasses.replace(
            data_context, input_spaces=[e.encoder.data_space_in for e in encoders]
        )
        return cls(
            **stage_context.to_kwargs(),
            **training_context.to_kwargs(),
            decoder=decoder,
            encoders=encoders,
            finaliser=finaliser,
            name=f"{target_dataset_name}_decoder".replace("-", "_"),
            target_dataset_name=target_dataset_name,
        )

    def forward(self, inputs: dict[str, TensorNTCHW]) -> TensorNTCHW:
        """Forward step of the model.

        - squeeze time dimension from each input to get [NCHW]
        - encode each dataset with its corresponding frozen encoder
        - concatenate latent representations along the channel dimension
        - decode to target space
        - apply the finaliser, with the persistence entry as the skip anchor
        """
        latents = [
            encoder(inputs[name].squeeze(1))
            for name, encoder in zip(self.encoder_names, self.encoders, strict=True)
        ]
        raw = self.decoder(torch.cat(latents, dim=1))
        return self.finaliser(raw, anchor=inputs["persistence"].squeeze(1)).unsqueeze(1)

    def process_batch(
        self,
        batch: dict[str, TensorNTCHW],
    ) -> dict[str, TensorNTCHW]:
        """Align decoder inputs with the physical timestamp they must decode.

        Encoder inputs and the target both use t=-1 (yesterday). This is because we want
        the decoder to learn a time-invariant NCHW -> NCHW mapping.

        However, if a skip-connection is used, we also need to include the most recent
        target value as a skip connection for each forecast. If we also use t=-1 for
        this, the decoder will learn that the residuals are zero. To avoid this, we use
        t=-2 (two days ago) for the persistence entry.
        """
        return {
            name: batch[name][:, -1, :, :, :].unsqueeze(1)
            for name in self.encoder_names
        } | {
            "target": batch[self.target_name][
                :, -1, self.target_variable_indices, :, :
            ].unsqueeze(1),
            "persistence": batch[self.target_name][
                :, -2, self.target_variable_indices, :, :
            ].unsqueeze(1),
        }
