"""Lead-time weighted wrapper around any loss.

The wrapped base loss is evaluated independently at each forecast lead time
and the per-step values are combined with weights that grow with lead time:

    w_t = (t + 1) ** exponent,    t = 0, ..., T - 1

rescaled to have mean 1. The weights are computed in log space (as a softmax over
``exponent * log(t + 1)``) so that large positive or negative exponents cannot overflow
or underflow to a NaN loss. The rescaling keeps the overall loss magnitude (and hence
the learning rate) comparable with the unwrapped loss: weighting only redistributes
emphasis between lead times.

Wrapped losses that implement ``SupportsPerLeadTimeLoss`` are evaluated for every lead
time in one call; any other loss is called once per lead time.
"""

import logging
import math

import torch
from torch import nn
from typing_extensions import override

from cryocast.types import NDIM_NTCHW, SupportsPerLeadTimeLoss

log = logging.getLogger(__name__)


class LeadTimeWeightedLoss(nn.Module):
    """Weight a base loss function so that later lead times contribute more."""

    def __init__(self, wrapped_loss: nn.Module, exponent: float = 1.0) -> None:
        """Initialise the LeadTimeWeightedLoss.

        Args:
            wrapped_loss: Loss function that takes an NCHW slice and returns a scalar.
            exponent: Power-law exponent for the weights. 0 gives uniform weighting,
                positive values emphasise later lead times, and negative values
                emphasise earlier lead times. Must be a finite number.

        """
        if not math.isfinite(exponent):
            msg = f"LeadTimeWeightedLoss exponent must be finite, but got {exponent}."
            raise ValueError(msg)
        # Weights have mean 1, so only a mean-reduced loss keeps the unweighted scale
        reduction = getattr(wrapped_loss, "reduction", "mean")
        if reduction == "none":
            msg = (
                "LeadTimeWeightedLoss requires a wrapped loss that returns a scalar, "
                f"but {type(wrapped_loss).__name__} has reduction='none'."
            )
            raise ValueError(msg)
        if reduction != "mean":
            msg = (
                "LeadTimeWeightedLoss works best with a mean-reduced wrapped loss, but "
                f"{type(wrapped_loss).__name__} has reduction={reduction!r}. This may "
                "cause the overall scale to change with the number of forecast steps."
            )
            log.warning(msg)
        super().__init__()
        self._exponent = exponent
        self._weights_cache: dict[tuple[int, torch.device], torch.Tensor] = {}
        self._wrapped_loss = wrapped_loss

    @property
    def exponent(self) -> float:
        return self._exponent

    @override
    def forward(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Return the lead-time weighted scalar loss for NTCHW prediction/target."""
        if prediction.ndim != NDIM_NTCHW:
            msg = (
                "LeadTimeWeightedLoss expects NTCHW inputs with a lead-time dimension, "
                f"but got a tensor of shape {tuple(prediction.shape)}."
            )
            raise ValueError(msg)
        if prediction.shape != target.shape:
            msg = (
                "LeadTimeWeightedLoss expects prediction and target to have the same "
                f"shape, but got {tuple(prediction.shape)} and {tuple(target.shape)}."
            )
            raise ValueError(msg)
        # Derive the number of steps from the input for increased flexibility
        n_steps = prediction.shape[1]
        if isinstance(self._wrapped_loss, SupportsPerLeadTimeLoss):
            per_step = self._wrapped_loss.per_lead_time_loss(prediction, target)
        else:
            per_step = torch.stack(
                [
                    self._wrapped_loss(prediction[:, t], target[:, t])
                    for t in range(n_steps)
                ]
            )
        return (self.weights(n_steps, per_step.device) * per_step).mean()

    def weights(self, n_steps: int, device: torch.device) -> torch.Tensor:
        """Return the per-lead-time weights for `n_steps` forecast steps."""
        cache_key = (n_steps, device)
        if cache_key not in self._weights_cache:
            # Disable inference mode so weights can be used in validation and training
            with torch.inference_mode(mode=False):
                # Numerically stable equivalent to steps**exponent / sum(steps**exponent)
                log_steps = torch.arange(
                    1, n_steps + 1, device=device, dtype=torch.float32
                ).log()
                self._weights_cache[cache_key] = (
                    torch.softmax(self.exponent * log_steps, dim=0) * n_steps
                )
        return self._weights_cache[cache_key]

    @staticmethod
    def warn_if_single_step(loss_fn: nn.Module, owner: str, note: str) -> None:
        """Warn that lead-time weighting has no effect on a single-step training loss.

        Args:
            loss_fn: The loss function. There is a warning only if it is lead-time
                weighted.
            owner: The name of the model or loss that trains on a single time step.
            note: Where the lead-time weighting still applies.

        """
        if isinstance(loss_fn, LeadTimeWeightedLoss):
            log.warning(
                "lead_time_exponent=%s has no effect on %s, which trains on a single "
                "time step. %s",
                loss_fn.exponent,
                owner,
                note,
            )
