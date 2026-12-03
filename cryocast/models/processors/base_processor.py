from collections import deque
from collections.abc import Iterable
from typing import ClassVar

from torch import Tensor, cat, nn, stack
from typing_extensions import override

from cryocast.models.common import checkpoint_activations
from cryocast.types import DataSpace, ProcessorOutput, TensorNCHW, TensorNTCHW


class BaseProcessor(nn.Module):
    """Processor that converts latent input into latent output.

    Input space:
        TensorNTCHW with (batch_size, n_history_steps, n_latent_channels_total, latent_height, latent_width)

    Output space:
        TensorNTCHW with (batch_size, n_forecast_steps, n_latent_channels_total, latent_height, latent_width)

    Attributes:
        supports_recompute_steps: False for a processor whose rollout has no
            per-step loop to recompute.
        recompute_steps: If True, the rollout keeps only the input of each forecast
            step, and runs the step again in the backward pass. This decreases memory
            use for long rollouts, but makes training slower. `EncodeProcessDecode`
            sets this from its `trade_compute_for_memory` option.

    """

    supports_recompute_steps: ClassVar[bool] = True

    def __init__(
        self,
        *,
        computes_loss_in_latent_space: bool = False,
        data_space: DataSpace,
        n_forecast_steps: int,
        n_history_steps: int,
    ) -> None:
        """Initialise a BaseProcessor.

        Args:
            computes_loss_in_latent_space: Whether the processor returns its own loss,
                calculated against the encoded future inputs, from `rollout()`.
            data_space: The latent data space.
            n_forecast_steps: The number of forecast steps.
            n_history_steps: The number of history steps.

        """
        super().__init__()
        self.computes_loss_in_latent_space = computes_loss_in_latent_space
        self.data_space = data_space
        self.n_forecast_steps = n_forecast_steps
        self.n_history_steps = n_history_steps
        self.recompute_steps = False

    @override
    def forward(self, x: TensorNCHW) -> TensorNCHW:
        """Forward step: predict the next timestep from a window of history/forecast timesteps.

        Args:
            x: TensorNCHW with shape (batch_size, n_channels, latent_height, latent_width),
               i.e. the current window of n_history_steps timesteps concatenated along channels,
               ordered oldest to newest.

        Returns:
            TensorNCHW with shape (batch_size, n_channels, latent_height, latent_width),
            i.e. the single next predicted timestep.

        """
        msg = "If you are using the default forward method, you must implement rollout."
        raise NotImplementedError(msg)

    def rollout(
        self,
        x: TensorNTCHW,
        y: TensorNTCHW | None = None,  # noqa: ARG002
        *,
        has_data: Tensor | None = None,  # noqa: ARG002
    ) -> ProcessorOutput:
        """Process in latent space across multiple timesteps.

        The default implementation keeps a window of the n_history_steps most recent
        timesteps. For each forecast step, it calls `self.step` on the window, then adds
        the prediction to the window and removes the oldest timestep. If
        `recompute_steps` is set, it checkpoints each step.

        Override this method to use the NTCHW tensors directly. A processor with
        `computes_loss_in_latent_space=True` also overrides it to calculate its loss
        against `y` during training. During training, the `prediction` of such a
        processor might have gradients, and it might have fewer forecast steps (for
        example, for an autoregressive diffusion processor).

        Args:
            x: Encoded input TensorNTCHW with (batch_size, n_history_steps,
                n_latent_channels_total, latent_height, latent_width)
            y: Encoded future inputs TensorNTCHW with (batch_size, n_forecast_steps,
                n_latent_channels_total, latent_height, latent_width). Note that this is
                `None` except during training.
            has_data: Optional bool tensor with (batch_size, n_forecast_steps,
                n_latent_channels_total), False where `y` was encoded from a filled day
                of an optional input. Processors with a latent loss can leave these out.

        Returns:
            ProcessorOutput with:
                prediction: TensorNTCHW with (batch_size, n_forecast_steps, n_latent_channels_total, latent_height, latent_width)
                loss: the latent loss (training only, if `computes_loss_in_latent_space`)
                sample_mask: optional (batch_size,) mask of the samples to use in the
                    prediction loss. None means all samples.

        """
        # The current window of n_history_steps timesteps, oldest to newest
        window: deque[TensorNCHW] = deque(x.unbind(dim=1))

        # Slide the window forward, predicting one timestep at a time from the whole
        # window and then dropping the oldest timestep to make room for the prediction.
        outputs: list[TensorNCHW] = []
        for _ in range(self.n_forecast_steps):
            next_step = checkpoint_activations(
                self.step, tuple(window), enabled=self.recompute_steps
            )
            outputs.append(next_step)
            window.popleft()
            window.append(next_step)

        return ProcessorOutput(prediction=stack(outputs, dim=1))

    def step(self, window: Iterable[TensorNCHW]) -> TensorNCHW:
        """Predict the next timestep from a window of timesteps.

        Folds the window along the channel dimension, oldest to newest, and calls
        `self.forward` once to generate a single prediction for the next timestep.

        Args:
            window: n_history_steps TensorNCHW timesteps, oldest to newest, each with
                shape (batch_size, n_channels, latent_height, latent_width).

        Returns:
            TensorNCHW with shape (batch_size, n_channels, latent_height, latent_width),
            i.e. the single next predicted timestep.

        """
        return self(cat(list(window), dim=1))
