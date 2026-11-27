import logging
from typing import TYPE_CHECKING, Any, ClassVar

import hydra
from omegaconf import DictConfig
from typing_extensions import override

from cryocast.losses import LeadTimeWeightedLoss
from cryocast.models import BaseModel
from cryocast.types import TensorNTCHW

if TYPE_CHECKING:
    from cryocast.models.decoders import BaseDecoder
    from cryocast.models.encoders import BaseEncoder

logger = logging.getLogger(__name__)


class EncoderStage(BaseModel):
    # Parameters that should be excluded from hyperparameter logging
    ignored_hparams: ClassVar[frozenset[str]] = BaseModel.ignored_hparams | {"encoder"}

    def __init__(
        self,
        *,
        encoder: "BaseEncoder",
        decoder: DictConfig,
        **kwargs: Any,
    ) -> None:
        """Initialise an EncoderStage that trains an encoder with a disposable decoder.

        The stage trains the encoder that it is given, so give it an encoder of the full
        model to train that model. The stage reconstructs the input of its encoder, so
        it replaces the input and output spaces in `kwargs`, and it has no forecast
        target or mask.

        Args:
            encoder: The encoder to train. It is unfrozen.
            decoder: Config for the disposable decoder.
            **kwargs: Forwarded to `BaseModel`.

        """
        space = encoder.data_space_in.to_dict()
        super().__init__(
            **kwargs
            | {
                "input_spaces": [space],
                "mask_dir": None,
                "output_space": space,
                "target_variable_indices": None,
            }
        )

        # This stage trains on a single time step so lead-time weighting is a no-op
        if isinstance(self.loss_fn, LeadTimeWeightedLoss):
            logger.warning(
                "lead_time_exponent=%s has no effect on %s, which trains on a single "
                "time step. It is still applied in the processor stage.",
                self.loss_fn.exponent,
                type(self).__name__,
            )

        # Encode from a single raw input space to a latent space
        self.encoder = encoder.unfreeze()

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

    @override
    def forward(self, inputs: dict[str, TensorNTCHW]) -> TensorNTCHW:
        """Forward step of the model.

        - squeeze time dimension to get `NCHW` (batch, n_input_channels, H_input, W_input)
        - encode into latent space `NCHW` (batch, n_latent_channels_total, H_latent, W_latent)
        - decode back to input space `NCHW` (batch, n_input_channels, H_input, W_input)
        - restore the time dimension `NTCHW` (batch, 1, n_input_channels, H_input, W_input)
        """
        latent = self.encoder(inputs["target"].squeeze(1))
        return self.decoder(latent).unsqueeze(1)

    @override
    def process_batch(self, batch: dict[str, TensorNTCHW]) -> dict[str, TensorNTCHW]:
        """Extract only the first time step of only the relevant batch element.

        This is because we want the encoder to learn an NCHW -> NCHW mapping and to
        ensure that each input date is only used once per epoch.
        """
        return {"target": batch[self.dataset_name][:, 0, :, :, :].unsqueeze(1)}
