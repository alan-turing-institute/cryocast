# Metrics

`cryocast.metrics` ([API reference](../api/metrics.md)) contains `torchmetrics.Metric` classes.
Each metric gives one value for each forecast lead time.
Different metrics show different types of error, so use a combination of them to compare models.
This page uses six synthetic scenarios to show what each metric measures, and its limits.

## Select the metrics

The `reporting.metrics` Hydra config group sets the metrics for the training, validation and test steps.
Each entry has a `name`, a Hydra `_target_` and the other constructor arguments.
The `name` is the key of the metric in the logs and in W&B. It must be unique.

```yaml
reporting:
  metrics:
    - name: sieerror
      _target_: cryocast.metrics.SeaIceExtentErrorPerForecastDay
    - name: fss_neighbourhood_size_5
      _target_: cryocast.metrics.FractionalSkillScorePerForecastDay
      neighbourhood_size: 5
    - name: my_metric
      _target_: my_package.metrics.MyMetric
      threshold: 0.3
```

`cryocast/config/reporting/metrics/default.yaml` gives the default list.
You can also set the list on the command line:

```bash
uv run cryocast train --config-name <config> \
  'reporting.metrics=[{name: mae, _target_: cryocast.metrics.MAEPerForecastDay}]'
```

To add your own metric, add an entry that points `_target_` at any `torchmetrics.Metric` class.
Hydra imports the module, so the metric works in `train` and in `evaluate` with no other changes.

Two mixins from `cryocast.metrics` change how the model uses a metric:

| Mixin | Effect |
|-------|--------|
| `LandMaskMixin` | The model gives its land mask (or `None`) to the metric as the `land_mask` keyword argument. |
| `SingleChannelMetricMixin` | The metric is for one output channel only. The model does not use it if the model predicts more than one channel. |

## The scenarios

The synthetic truth is a circular ice cap that becomes smaller over six forecast days, as in a melt season.
Each scenario has a different type of error:

| Scenario | Error |
|---|---|
| `perfect` | No error. The prediction is equal to the truth. |
| `overestimate extent` | The ice melts too slowly, so there is too much ice. |
| `underestimate extent` | The ice melts too quickly, so there is too little ice. |
| `persistence` | The truth on day 0, repeated at each lead time |
| `shifted edge` | The same radius and area as the truth, but moved sideways |
| `noisy` | The truth plus small random noise on each pixel |

![Truth vs. each scenario, day 3](../assets/metrics-scenarios.png)

## Metric summary

![All metrics vs. forecast day, all scenarios](../assets/metrics-comparison.png)

| Metric | Measures | Units |
|---|---|---|
| [`MAEPerForecastDay`](#mae-rmse) | Mean absolute error of concentration, pixel by pixel | concentration |
| [`RMSEPerForecastDay`](#mae-rmse) | Root-mean-square error of concentration, pixel by pixel | concentration |
| [`SSIMPerForecastDay`](#ssim) | Local structural similarity (luminance, contrast, structure) | score (≤ 1) |
| [`CentroidErrorPerForecastDay`](#centroid-error) | Distance between the value-weighted centroids of the prediction and the truth | pixels |
| [`SpatialMeanGroundTruthPerForecastDay` / `SpatialMeanPredictionPerForecastDay`](#spatial-mean-trace) | Spatial mean of the true or the predicted concentration | concentration |
| [`IceNetAccuracyPerForecastDay`](#accuracy) | Accuracy of the ice / no-ice classification at the 0.15 threshold | % |
| [`SeaIceExtentErrorPerForecastDay`](#sie-error) | Signed difference between the predicted and the true ice area | km² |
| [`IntegratedIceEdgeErrorPerForecastDay`](#iiee) | Area where the predicted and the true ice extent do not agree | km² |
| [`DistanceAveragedIceEdgeErrorPerForecastDay`](#diiee) | IIEE divided by the total length of the ice edges, as a mean displacement | km |
| [`FractionalSkillScorePerForecastDay`](#fss) | Position of the ice edge, with a tolerance of one neighbourhood | score (≤ 1) |

## Continuous metrics

These metrics compare continuous fields. They are not specific to sea ice.

### MAE / RMSE

`MAEPerForecastDay` and `RMSEPerForecastDay` compare the concentration pixel by pixel.
They do not use the spatial pattern.

**Limits:** RMSE gives more weight to large errors than MAE.
Thus RMSE shows the difference between a few large errors (`shifted edge`) and many small errors (`noisy`) more clearly.
Neither metric can tell a structural error from random noise of the same total size. Use SSIM for this.

### SSIM

`SSIMPerForecastDay` compares the fields in a Gaussian-weighted window (Wang et al., 2004).
It combines local luminance, contrast and structure.

**Limits:** SSIM is the only metric here that gives `noisy` a bad score (SSIM ≈ 0.58, mean over the forecast).
Noise on each pixel changes the local variance and covariance, but its mean error is small.
Thus SSIM disagrees with most other metrics, which give `noisy` one of the best scores.
SSIM agrees that `persistence` and `shifted edge` are the worst scenarios.

### Centroid Error

`CentroidErrorPerForecastDay` measures the Euclidean distance, in pixels, between the value-weighted centroids of the prediction and the truth.
It shows where the ice is, not how much ice there is.

**Limits:** Centroid error cannot see a bias in size.
A circle that becomes larger or smaller around a fixed centre keeps the same centroid.
Thus `overestimate extent`, `underestimate extent` and `persistence` score ≈ 0, but area-based metrics give them bad scores.
Only `shifted edge` gets a bad score. It moves towards the true 6-pixel displacement over the forecast.
Use it together with SIE error or IIEE.

### Spatial-mean trace

`SpatialMeanGroundTruthPerForecastDay` and `SpatialMeanPredictionPerForecastDay` give the land-masked spatial mean of the true and the predicted concentration at each lead time.
They give the field itself, not an error.
If you enable both, the metric summary plots them together in the `spatial_mean` group.
A bias, or a collapse to a constant value, then shows as a gap between the two traces.

**Limits:** The spatial mean cannot see a displacement.
`shifted edge` has the same mean concentration as the truth, so the two traces overlap.
It is not an error metric. Use it together with MAE, RMSE or an area-based metric.

## Threshold-based sea ice metrics

These metrics are specific to sea ice.
They apply a threshold (0.15 concentration) to make an ice / no-ice mask.
Then they compare the masks, not the concentration.

### Accuracy

`IceNetAccuracyPerForecastDay` gives the fraction of pixels with the correct ice / no-ice class.

**Limits:** Accuracy only uses the side of the threshold, not the distance from it.
`noisy` scores more than 98 %, but its MAE and RMSE are not zero.
`shifted edge` scores approximately 81 % (mean over the forecast), because the displacement moves many pixels across the threshold.

### SIE error

`SeaIceExtentErrorPerForecastDay` gives the total predicted ice area minus the total true ice area.
A positive value means that the model predicts too much ice.

**Limits:** SIE error cannot see a displacement.
`shifted edge` has the same total area as the truth, so its SIE error is near zero.
Area errors in different parts of the field can cancel.
Use it together with IIEE, which does not let errors cancel.

### IIEE

`IntegratedIceEdgeErrorPerForecastDay` gives the area where the predicted and the true ice extent do not agree (Goessling et al., 2016).
Each pixel that does not agree counts, on either side of the truth.

Let `A` be the area where only the model predicts ice, and `B` the area where only the truth has ice:

- SIE error = `(A − B) × pixel area`. This value is signed, so `A` and `B` can cancel.
- IIEE = `(A + B) × pixel area`. This value is not signed, so `A` and `B` do not cancel.

Thus IIEE ≥ `|SIE error|`. The two are equal only if `A = 0` or `B = 0`.

**Limits:** IIEE is an area, so its size depends on the size of the domain and on the total ice extent.
Do not compare raw values between regions or seasons. DIIEE removes part of this effect.
IIEE does not show how the error is distributed.
A small shift along a long ice edge and a large shift along a short ice edge can give the same IIEE.

**Use with SIE error:** The gap between the two metrics shows the type of error.
`shifted edge` has near-zero SIE error but the largest IIEE of all scenarios.
Its `A` and `B` are both large and almost equal, so they cancel in `A − B` but add in `A + B`.
For an area bias with no displacement (`overestimate extent`, `underestimate extent`, `persistence`), `A` or `B` is zero, so IIEE is almost equal to `|SIE error|`.
If the two values are near, the model has an area bias.
If IIEE is much larger, the total ice area is approximately correct but the ice is in the wrong place.

### DIIEE

`DistanceAveragedIceEdgeErrorPerForecastDay` divides IIEE by the total length of the predicted and the true ice edges.
The result is a length in km, which is approximately the mean displacement.

**Limits:** The edge length comes from the current prediction and truth, so it changes independently of the error.
A change in DIIEE can come from a change in forecast quality, a change in edge length, or both.
DIIEE cannot tell you which.
If neither field has an ice edge (fully ice-covered or fully ice-free), DIIEE is NaN.
IIEE is always defined, and gives 0 for a perfect match.
Thus, near full melt or freeze-up, DIIEE can be absent from a mean over lead times.

**Use with IIEE:** DIIEE is not a fixed scale of IIEE, so the two curves can have different shapes.
For `shifted edge`, IIEE decreases from 220,625 km² on day 0 to 142,500 km² on day 5.
DIIEE stays near 110 km for all days.
The displacement does not change. The ice cap melts, so there is less area that can disagree.
The edge length decreases for the same reason, so DIIEE removes this effect and shows a constant displacement.

### FSS

`FractionalSkillScorePerForecastDay` makes a binary ice-edge map from each field.
Then it compares the fraction of edge cells in a `neighbourhood_size × neighbourhood_size` window (Roberts and Lean, 2008; Melsom et al., 2019).
A small neighbourhood accepts only small displacements. A large neighbourhood accepts an edge that is many grid cells away.
Calculate FSS for a range of sizes. The size where FSS crosses 0.5 is approximately the effective resolution of the edge position.

![FSS vs. neighbourhood size, mean over forecast days](../assets/fss-neighbourhood.png)

**Limits:** FSS does not show the concentration error at a pixel. It shows only if the edge is approximately in the correct position.
`noisy` has the highest score of the imperfect scenarios (FSS ≈ 0.97 with a 5-pixel neighbourhood), because small noise does not move the edge.
`persistence` and `shifted edge` improve the most slowly as the neighbourhood becomes larger, because their error is systematic.

## References

- Goessling, H. F., Tietsche, S., Day, J. J., Hawkins, E., and Jung, T. (2016).
  Predictability of the Arctic sea ice edge. *Geophysical Research Letters*, 43(4),
  1642–1650. [doi:10.1002/2015GL067232](https://doi.org/10.1002/2015GL067232)
- Melsom, A., Palerme, C., and Müller, M. (2019). Validation metrics for ice edge
  position forecasts. *Ocean Science*, 15, 615–630.
  [doi:10.5194/os-15-615-2019](https://doi.org/10.5194/os-15-615-2019)
- Roberts, N. M., and Lean, H. W. (2008). Scale-Selective Verification of Rainfall
  Accumulations from High-Resolution Forecasts of Convective Events. *Monthly
  Weather Review*, 136(1), 78–97.
  [doi:10.1175/2007MWR2123.1](https://doi.org/10.1175/2007MWR2123.1)
- Wang, Z., Bovik, A. C., Sheikh, H. R., and Simoncelli, E. P. (2004). Image quality
  assessment: from error visibility to structural similarity. *IEEE Transactions on
  Image Processing*, 13(4), 600–612.
  [doi:10.1109/TIP.2003.819861](https://doi.org/10.1109/TIP.2003.819861)
