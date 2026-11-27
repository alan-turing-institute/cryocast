from collections.abc import Callable, Iterator, Mapping, Sequence
from itertools import chain
from typing import Any, Self

import hydra
import torch
from typing_extensions import override

from cryocast.models.common import Freezable
from cryocast.types import DataSpace, TensorNTCHW

from .base_encoder import BaseEncoder


class EncoderCollection(Freezable):
    """One encoder per input dataset, which together encode into a combined latent space.

    The encoders keep the order of the input spaces. Each encoder is registered as
    `encoder_<dataset name>`, so its weights are stored at
    `encoders.encoder_<dataset name>.*` when the owner stores this module as `encoders`.
    """

    def __init__(self, encoders: Sequence[BaseEncoder]) -> None:
        """Register the encoders and verify that their latent spaces are compatible.

        Args:
            encoders: One encoder per input dataset, in the order of the input spaces.

        Raises:
            ValueError: If the encoders have different latent shapes, or an encoder
                produces a different number of channels than it declares.

        """
        super().__init__()
        if not encoders:
            msg = "EncoderCollection needs at least one encoder."
            raise ValueError(msg)
        for encoder in encoders:
            self.add_module(self.module_name(encoder.name), encoder)

        # All encoders must have the same latent shape
        latent_shapes = {encoder.data_space_out.shape for encoder in encoders}
        if len(latent_shapes) != 1:
            msg = (
                f"Expected all encoders to have the same output shape, but found "
                f"{len(latent_shapes)} different shapes: {latent_shapes}"
            )
            raise ValueError(msg)

        # Check the declared channels on the device that holds each encoder
        for encoder in encoders:
            tensor = next(chain(encoder.parameters(), encoder.buffers()), None)
            encoder.verify_output_channels(None if tensor is None else tensor.device)

        # The latent spaces of all encoders are concatenated on the channel dimension
        self.latent_space = DataSpace(
            name="combined_latent_space",
            channels=sum(encoder.data_space_out.channels for encoder in encoders),
            shape=latent_shapes.pop(),
        )

    @classmethod
    def from_config(
        cls,
        config: Mapping[str, Any],
        input_spaces: Sequence[DataSpace],
        latitudes_fn: Callable[[], dict[str, list[float]]] | None = None,
        longitudes_fn: Callable[[], dict[str, list[float]]] | None = None,
    ) -> Self:
        """Build one encoder per input space from the model's `encoders` config.

        Args:
            config: Mapping with a `latent_space` entry and one encoder config for each
                input space name.
            input_spaces: Data spaces of the inputs, in the order to encode them.
            latitudes_fn: Function that gives the latitudes of each dataset.
            longitudes_fn: Function that gives the longitudes of each dataset.

        Raises:
            ValueError: If the config has no encoder for an input space.

        """
        try:
            return cls(
                [
                    hydra.utils.instantiate(
                        config[input_space.name],
                        data_space_in=input_space,
                        latent_space=config["latent_space"],
                        latitudes_fn=latitudes_fn,
                        longitudes_fn=longitudes_fn,
                    )
                    for input_space in input_spaces
                ]
            )
        except KeyError as exc:
            msg = (
                f"Error instantiating encoders: {exc}. Please ensure that encoders are "
                f"specified for all input spaces: {input_spaces}"
            )
            raise ValueError(msg) from exc

    @staticmethod
    def module_name(dataset_name: str) -> str:
        """Return the name under which the encoder for a dataset is registered."""
        return f"encoder_{dataset_name}".lower().replace("-", "_")

    @property
    def names(self) -> list[str]:
        """Return the names of the encoded datasets, in order."""
        return [encoder.name for encoder in self]

    def __iter__(self) -> Iterator[BaseEncoder]:
        """Iterate over the encoders in order."""
        return iter(self.children())  # type: ignore[arg-type]

    def __len__(self) -> int:
        """Return the number of encoders."""
        return len(self._modules)

    def __getitem__(self, index: int) -> BaseEncoder:
        """Return the encoder at a position."""
        return list(self)[index]

    @override
    def freeze(self) -> Self:
        """Freeze each encoder, so that each one also reports `frozen`."""
        for encoder in self:
            encoder.freeze()
        return super().freeze()

    @override
    def forward(self, inputs: Mapping[str, TensorNTCHW]) -> TensorNTCHW:
        """Encode all inputs into latent space, concatenating on the channel dimension.

        Args:
            inputs: Dictionary with one TensorNTCHW entry per input dataset with shape
                (batch, n_steps, n_input_channels_k, H_input_k, W_input_k). Other
                entries are ignored.

        Returns:
            TensorNTCHW with shape (batch, n_steps, n_latent_channels_total, H_latent,
            W_latent).

        """
        return torch.cat(
            [encoder.rollout(inputs[encoder.name]) for encoder in self], dim=2
        )
