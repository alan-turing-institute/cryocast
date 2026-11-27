import logging
from typing import TYPE_CHECKING, Any, ClassVar

from typing_extensions import override

from cryocast.losses import LeadTimeWeightedLoss
from cryocast.models import BaseModel
from cryocast.types import TensorNTCHW

if TYPE_CHECKING:
    from cryocast.models.decoders import BaseDecoder
    from cryocast.models.encoders import EncoderCollection
    from cryocast.models.finalisers import Finaliser

logger = logging.getLogger(__name__)


class DecoderStage(BaseModel):
    # Parameters that should be excluded from hyperparameter logging
    ignored_hparams: ClassVar[frozenset[str]] = BaseModel.ignored_hparams | {
        "decoder",
        "encoders",
        "finaliser",
    }

    def __init__(
        self,
        *,
        encoders: "EncoderCollection",
        decoder: "BaseDecoder",
        finaliser: "Finaliser",
        **kwargs: Any,
    ) -> None:
        """Initialise a DecoderStage that trains a decoder on frozen encoders.

        The stage trains the modules that it is given, so give it the modules of the
        full model to train that model. The finaliser is trained with the decoder,
        since a learned skip connection has weights.

        Args:
            encoders: The encoders, which are frozen.
            decoder: The decoder to train, which is unfrozen.
            finaliser: The finaliser to train, which is unfrozen.
            **kwargs: Forwarded to `BaseModel`.

        """
        super().__init__(**kwargs)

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

        # Decode from the combined latent space of the frozen encoders to the output
        self.encoders = encoders.freeze()
        self.decoder = decoder.unfreeze()
        self.finaliser = finaliser.unfreeze()

    @override
    def forward(self, inputs: dict[str, TensorNTCHW]) -> TensorNTCHW:
        """Forward step of the model.

        - encode each dataset with its corresponding frozen encoder and concatenate
          the latent representations along the channel dimension
        - squeeze the time dimension to get NCHW and decode to target space
        - apply the finaliser, with the persistence entry as the skip anchor
        """
        raw = self.decoder(self.encoders(inputs).squeeze(1))
        return self.finaliser(raw, anchor=inputs["persistence"].squeeze(1)).unsqueeze(1)

    @override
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
            for name in self.encoders.names
        } | {
            "target": batch[self.output_space.name][
                :, -1, self.target_variable_indices, :, :
            ].unsqueeze(1),
            "persistence": batch[self.output_space.name][
                :, -2, self.target_variable_indices, :, :
            ].unsqueeze(1),
        }
