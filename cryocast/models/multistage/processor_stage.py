from typing import TYPE_CHECKING, Any

from cryocast.models import EncodeProcessDecode

if TYPE_CHECKING:
    from cryocast.models.decoders import BaseDecoder
    from cryocast.models.encoders import EncoderCollection
    from cryocast.models.finalisers import Finaliser


class ProcessorStage(EncodeProcessDecode):
    def __init__(
        self,
        *,
        encoders: "EncoderCollection",
        decoder: "BaseDecoder",
        finaliser: "Finaliser",
        **kwargs: Any,
    ) -> None:
        """Initialise a ProcessorStage that trains a processor on frozen modules.

        The stage trains the processor that it is given, so give it the modules of the
        full model to train that model. Give it the rollout strategy of the full model
        too, so that the processor trains in the same mode as the full model is
        finetuned and evaluated.

        Args:
            encoders: The encoders, which are frozen.
            decoder: The decoder, which is frozen.
            finaliser: The finaliser, which is frozen.
            **kwargs: Forwarded to `EncodeProcessDecode`, including the processor to
                train.

        """
        super().__init__(
            encoders=encoders.freeze(),
            decoder=decoder.freeze(),
            finaliser=finaliser.freeze(),
            **kwargs,
        )
