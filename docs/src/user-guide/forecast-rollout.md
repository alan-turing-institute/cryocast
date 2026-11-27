# Forecast rollout

An `EncodeProcessDecode` model makes a forecast for several lead times from one window of observations.
This process is the rollout.
Three top-level keys of the model config control the rollout:

| Option | Values | Default | Effect |
|--------|--------|---------|--------|
| `rollout_space` | `latent`, `physical` | `latent` | Where the forecast loop runs |
| `skip_anchor` | `initial`, `previous` | `initial` for `latent`, `previous` for `physical` | The frame that the skip connection adds to each lead time |
| `relaxation_tau` | a positive number of lead times, or `null` | `null` (off) | Relax each lead time towards climatology |

Checkpoints that do not record these options use the same defaults.

## Rollout space

| Value | Each forecast | Requirements |
|-------|---------------|--------------|
| `latent` | The encoders encode the input window one time. The processor makes all lead times in latent space. The decoder decodes all lead times together. | None |
| `physical` | For each lead time, the encoders encode the window, the processor makes one step, and the decoder decodes it. The forecast goes into the window for the next lead time. | See the list below |

A physical rollout has these requirements:

- The target dataset must also be a model input.
- The processor must implement `forward()` for one step.
- `skip_anchor` must be `previous`.
- The processor must not set `computes_loss_in_latent_space=True`.

If a requirement is not met, the model raises a `ValueError` when you make it.

A physical rollout encodes the window one time for each lead time, so it is slower than a latent rollout.
The inputs that are not the target dataset keep their last observed frame for all lead times.
The `cnn_vit_cnn_residual` model config uses a physical rollout.

## Skip anchor

The `skip_connection` of the `finaliser` combines the decoder output with an anchor frame.
With an `additive` skip connection, the decoder output is a change from the anchor:

```
x_k = clamp(anchor_k + change_k, 0, 1)
```

Here, `x_k` is the forecast for lead time `k`, and `change_k` is the decoder output after the range restriction.
For an `additive` skip connection, the range restriction lets `change_k` be negative.

| `skip_anchor` | Anchor for lead time 1 | Anchor for lead time `k > 1` | The decoder output is |
|---------------|------------------------|------------------------------|-----------------------|
| `initial` | The last observed frame | The last observed frame | The total change since the last observation |
| `previous` | The last observed frame | The forecast for lead time `k - 1` | The change over one lead time |

If the decoder predicts no change, both values give persistence.
`skip_anchor` has no effect if the finaliser has no skip connection.

With `initial`, the decoder must predict a larger change at each longer lead time.
With `previous`, the decoder predicts the change over one lead time at all lead times.
This task is the same for each lead time, so it is easier to learn.

In [multistage training](../how-to/train-multistage.md), the decoder stage uses the frame from the day before the target as its anchor.
Thus the decoder learns the change over one day.
With `previous`, the forecast uses the decoder in the same way as the decoder stage trained it.

With `previous` in a latent rollout, only the finaliser runs one time for each lead time, so the extra cost is small.

## Climatology relaxation

A forecast that goes beyond the lead times used in training can move far from realistic values.
Climatology relaxation moves each lead time a small fraction of the way towards climatology:

```
x_k ← x_k + λ · (c_k − x_k),  with  λ = 1 − exp(−1 / tau)
```

| Symbol | Description |
|--------|---------|
| `x_k` | The forecast for lead time `k`, after the skip connection |
| `c_k` | The climatology for the date of lead time `k` |
| `tau` | The e-folding time of the anomaly from climatology, in lead times |
| `λ` | The fraction of the anomaly that the model removes at each lead time |

Each relaxed value is between the forecast and the climatology, so it stays in the valid range.
The finaliser applies the steps in this sequence: range restriction, skip connection, relaxation, mask.
Thus masked cells are always exactly 0.

If the decoder predicts no change and climatology is constant, the anomaly decreases exponentially:

```
x_k = c + exp(−k / tau) · (x_0 − c)
```

Here, `x_0` is the last observed frame.
This forecast is damped anomaly persistence, a standard reference forecast for long lead times.
The table shows the fraction of the initial anomaly that stays after `k` daily lead times in this case:

| `tau` | `λ` | `k = 7` | `k = 14` | `k = 30` | `k = 90` |
|-------|-----|---------|----------|----------|----------|
| 10 | 0.095 | 0.50 | 0.25 | 0.05 | 0.00 |
| 30 | 0.033 | 0.79 | 0.63 | 0.37 | 0.05 |
| 90 | 0.011 | 0.93 | 0.86 | 0.72 | 0.37 |

A small `tau` gives a strong pull towards climatology.
A large `tau` gives a weak pull, and the effect is small at short lead times.

Relaxation has these requirements.
If a requirement is not met, the model raises a `ValueError`.

- Set `skip_anchor: previous`. With `initial`, the relaxation of one lead time does not carry over to the next lead time.
- In a latent rollout, use a finaliser skip connection. A physical rollout encodes each relaxed lead time again, so it does not need one.
- Each batch must have a `climatology` entry. The data module makes it only from the training period of the target dataset, so it contains no information from the forecast period.

## When to use each option

| Situation | Settings |
|-----------|----------|
| You must reproduce a checkpoint or a leaderboard result that you have | Do not set `skip_anchor` or `relaxation_tau` |
| Multistage model with a pre-trained decoder | `skip_anchor: previous` |
| Lead times longer than the training lead times, or a bias that increases with lead time | `skip_anchor: previous` and `relaxation_tau` |
| Physical rollout | Keep the default anchor. Add `relaxation_tau` for long lead times. |

Select `tau` on the validation split (2022–2023).
Compare a new option value with the same model without it, on RMSE, IIEE and signed SIE error at each lead time.
See [Metrics](metrics.md) for these metrics.

!!! warning
    Do not select `tau` with the test year (2024).
    Do not use 2025 data. This year is the embargoed holdout.

## Configure the options

Only `cnn_vit_cnn_residual` sets one of these options in its model config.
To set them, add them to the `model` section of your `*.local.yaml` config:

```yaml
skip_anchor: previous
relaxation_tau: 30.0
```

On the command line, put a `+` before each key that the model config does not contain:

```bash
uv run cryocast train --config-name <your-config>.local +model.skip_anchor=previous +model.relaxation_tau=30
```

!!! warning
    Do not omit the `+`. Without it, Hydra stops with a `ConfigCompositionException`.

To turn relaxation off, remove the `relaxation_tau` key or set it to `null`.
