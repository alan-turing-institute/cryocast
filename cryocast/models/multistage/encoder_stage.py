import dataclasses
import logging
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import hydra
from omegaconf import DictConfig

from cryocast.losses import LeadTimeWeightedLoss
from cryocast.models import BaseModel
from cryocast.types import DataContext, DataSpace, TensorNTCHW, TrainingContext

if TYPE_CHECKING:
    from cryocast.models.decoders import BaseDecoder
    from cryocast.models.encoders import BaseEncoder

logger = logging.getLogger(__name__)


class EncoderStage(BaseModel):
    def __init__(
        self,
        data_space_in: DataSpace | DictConfig | dict[str, Any],
        encoder: DictConfig,
        decoder: DictConfig,
        latent_space: tuple[int, int],
        **kwargs: Any,
    ) -> None:
        """Initialise an EncoderStage with a trainable encoder and a disposable decoder."""
        super().__init__(**kwargs)
        # The data space is stored in checkpoints as a plain dict
        if not isinstance(data_space_in, DataSpace):
            data_space_in = DataSpace.from_dict(data_space_in)

        # This stage trains on a single time step so lead-time weighting is a no-op
        if isinstance(self.loss_fn, LeadTimeWeightedLoss):
            logger.warning(
                "lead_time_exponent=%s has no effect on %s, which trains on a single "
                "time step. It is still applied in the processor stage.",
                self.loss_fn.exponent,
                type(self).__name__,
            )

        # Encode from a single raw input space to a latent space.
        self.encoder: BaseEncoder = hydra.utils.instantiate(
            encoder,
            data_space_in=data_space_in,
            latent_space=latent_space,
            latitudes_fn=self.latitudes_fn,
            longitudes_fn=self.longitudes_fn,
        )

        # Verify the output channels for the encoder
        self.encoder.verify_output_channels(self.device)

        # Decode from the latent space back to the original input space. This decoder
        # is disposable and reconstructs the input (not the forecast target), so it has
        # no finaliser.
        self.decoder: BaseDecoder = hydra.utils.instantiate(
            decoder,
            data_space_in=self.encoder.data_space_out,
            data_space_out=self.encoder.data_space_in,
        )

    @property
    def dataset_name(self) -> str:
        """Return the name of the dataset that this model is fitting."""
        return self.encoder.data_space_in.name

    @classmethod
    def from_template(  # noqa: PLR0913
        cls,
        *,
        data_context: DataContext,
        training_context: TrainingContext,
        channel_names: Sequence[str],
        data_space_in: DataSpace,
        decoder: DictConfig,
        encoder: DictConfig,
        latent_space: tuple[int, int],
    ) -> "EncoderStage":
        """Create an EncoderStage that reconstructs one input of the full model.

        Args:
            data_context: The data context of the full model.
            training_context: The training context of the full model.
            channel_names: Names of the channels in the input.
            data_space_in: Data space of the input to reconstruct.
            decoder: Config for the disposable decoder.
            encoder: Config for the trainable encoder.
            latent_space: Shape of the latent space of the full model.

        """
        # The stage reconstructs its input, so it has no forecast target or mask
        stage_context = dataclasses.replace(
            data_context,
            channel_names=channel_names,
            input_spaces=[data_space_in],
            mask_dir=None,
            output_space=data_space_in,
            target_variable_indices=None,
        )
        return cls(
            **stage_context.to_kwargs(),
            **training_context.to_kwargs(),
            data_space_in=data_space_in,
            decoder=decoder,
            encoder=encoder,
            latent_space=latent_space,
            name=f"{data_space_in.name}_encoder".replace("-", "_"),
        )

    def forward(self, inputs: dict[str, TensorNTCHW]) -> TensorNTCHW:
        """Forward step of the model.

        - squeeze time dimension to get `NCHW` (batch, n_input_channels, H_input, W_input)
        - encode into latent space `NCHW` (batch, n_latent_channels_total, H_latent, W_latent)
        - decode back to input space `NCHW` (batch, n_input_channels, H_input, W_input)
        - restore the time dimension `NTCHW` (batch, 1, n_input_channels, H_input, W_input)
        """
        latent = self.encoder(inputs["target"].squeeze(1))
        return self.decoder(latent).unsqueeze(1)

    def process_batch(self, batch: dict[str, TensorNTCHW]) -> dict[str, TensorNTCHW]:
        """Extract only the first time step of only the relevant batch element.

        This is because we want the encoder to learn an NCHW -> NCHW mapping and to
        ensure that each input date is only used once per epoch.
        """
        return {"target": batch[self.dataset_name][:, 0, :, :, :].unsqueeze(1)}
