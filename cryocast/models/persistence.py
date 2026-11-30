from typing import Any

import torch
from lightning.pytorch.utilities.types import OptimizerLRScheduler
from torch import nn
from typing_extensions import override

from cryocast.types import TensorNTCHW

from .base_model import BaseModel


class Persistence(BaseModel):
    def __init__(
        self,
        target_variable_indices: list[int],
        **kwargs: Any,
    ) -> None:
        """Initialise a Persistence model."""
        super().__init__(target_variable_indices=target_variable_indices, **kwargs)
        self.automatic_optimization = False
        self.model = nn.Identity()

    @override
    def configure_optimizers(self) -> OptimizerLRScheduler:
        """Persistence model does not need an optimizer."""
        return None

    @override
    def forward(self, inputs: dict[str, TensorNTCHW]) -> TensorNTCHW:
        """Forward step of the model.

        - start with multiple `NTCHW` inputs each with shape (batch, n_history_steps, C_input_k, H_input_k, W_input_k)
        - find the input with the same name as the output space
        - select the channels corresponding to the target variables
        - take the last time step and repeat it n_forecast_steps times
        """
        target_nchw = inputs[self.output_space.name][
            :, -1, self.target_variable_indices, :, :
        ]
        return torch.stack([target_nchw for _ in range(self.n_forecast_steps)], dim=1)
