import torch
from typing_extensions import override

from .base_daily_metric import BaseDailyMetric


class SpatialMeanGroundTruthPerForecastDay(BaseDailyMetric):
    """Land-masked spatial-mean ground-truth value per forecast lead time.

    Paired with `SpatialMeanPredictionPerForecastDay` to trace spatial-mean prediction
    versus ground truth across forecast steps, e.g. to spot a systematic bias or a
    collapse toward a constant value that per-pixel error metrics would not by
    themselves reveal.
    """

    @override
    def _compute_errors(
        self,
        preds: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        return targets


class SpatialMeanPredictionPerForecastDay(BaseDailyMetric):
    """Land-masked spatial-mean prediction value per forecast lead time.

    Paired with `SpatialMeanGroundTruthPerForecastDay` to trace spatial-mean prediction
    versus ground truth across forecast steps.
    """

    @override
    def _compute_errors(
        self,
        preds: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        return preds
