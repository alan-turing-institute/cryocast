import logging
from collections.abc import Callable
from dataclasses import dataclass

from cryocast.models import BaseModel

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class TrainingStage:
    """One stage of multistage training.

    Attributes:
        name: Name of the stage (e.g. "encoder-era5"). It is the prefix of the stage
            checkpoint file and the label of the stage in logs.
        config_key: Key of the stage overrides under `train.multistage`.
        build: Makes the model that the stage trains. Making the model freezes and
            unfreezes modules that the stages share, so call it only just before the
            stage trains.
        resumable: If True, a stage checkpoint in the checkpoint directory replaces
            the training of this stage.

    """

    name: str
    config_key: str
    build: Callable[[], BaseModel]
    resumable: bool = True
