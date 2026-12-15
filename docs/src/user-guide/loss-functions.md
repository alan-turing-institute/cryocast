# Loss functions

## Select a loss

The training loss is a Hydra config group.
The default is `loss: amse`, in `cryocast/config/base.yaml`.
To use a different loss, set it on the command line:

```bash
uv run cryocast train --config-name <config> loss=mse
uv run cryocast train --config-name <config> loss=huber loss.delta=0.1
uv run cryocast train --config-name <config> loss.mode=hybrid loss.spectral_weight=0.1
```

Each option is a file in `cryocast/config/loss/`.
The header comments of each file give the full parameter documentation.

## Supported losses

| `loss=` | Description | Advantages | Disadvantages |
|---|---|---|---|
| `amse` (default) | Spectral anti-blur loss (Subich et al. 2025, arXiv:2501.19374, flat-grid adaptation) | It removes the "double penalty", so it does not reward a blurred forecast | It costs more than a pointwise loss (one FFT for each step). `hybrid` mode needs a calibrated `spectral_weight`. |
| `huber` | Quadratic below `delta`, linear above `delta` | Smooth near zero. Robust to outliers. | You must select `delta`. Below `delta`, it rewards blur as MSE does. |
| `mse` | Squared residual | Smooth everywhere. Strong gradient on large errors. | Sensitive to outliers. It gives the strongest reward for blur. |
| `mae` | Absolute residual | Robust to outliers. Constant gradient. | Not smooth at zero. Weak signal on small errors. |
| `rmse` | `sqrt(MSE + eps)` | Same units as the target | Same optimum as MSE. The current loss value scales the gradient. |
| `smooth_l1` | Huber variant with a `beta` transition | As Huber. Native PyTorch parameters. | As Huber |

## The double penalty

For a squared-error loss, the optimal amplitude of a spatial scale is equal to its coherence with the target.
For example, at 50 % coherence, the optimal forecast halves the amplitude of that scale.
Thus blur is the optimum of a pointwise loss.
AMSE changes the loss for each scale band, so that the optimum keeps the power spectrum of the target.
The header of `cryocast/losses/amse_loss.py` gives the full derivation.

### AMSE options

| Option | Default | Effect |
|--------|---------|--------|
| `loss.mode=hybrid` | Yes | Huber plus `spectral_weight` × the AMSE excess. With `spectral_weight=0`, this is the Huber loss. |
| `loss.mode=pure` | No | The AMSE objective only. `spectral_weight` has no effect. |
| `loss.spectral_weight` | `0.1` | The weight of the spectral term in `hybrid` mode |
| `loss.wavenumber_weight=fastnet` | Off | Moves the spectral penalty towards fine scales by `max(N_k * k^sqrt(3), 1)` (FastNet, arXiv:2509.17601). The total penalty does not change. |
| `+loss.static_ref_path=<path.npy>` | Off | Subtracts a static reference field from the prediction and the target before the spectral terms |

Calibrate `spectral_weight` so that the spectral term is approximately 10 % of the total loss at initialisation.
The ratio is different for each architecture.
When the two optional settings are off, the loss is bit-for-bit unchanged.
`amse.yaml` does not contain `static_ref_path`, so put a `+` before the key.

## Weight by lead time

Each loss YAML has a `lead_time_exponent` key.
The default is `null`, which gives no lead-time weighting.
If you set `loss.lead_time_exponent=X`, longer lead times have a larger effect on the loss.
The loss is calculated at each lead time `t` and combined with weights `w_t = (t + 1) ** X`.
The weights have a mean of 1, so the loss stays at the same scale as an unweighted loss.

```bash
uv run cryocast train --config-name <config> loss.lead_time_exponent=1             # default loss, linear weights
uv run cryocast train --config-name <config> loss=huber loss.lead_time_exponent=2  # Huber, quadratic weights
```

The encoder stage and the decoder stage of multistage training and an autoregressive diffusion processor train on one step at a time.
For them, lead-time weighting has no effect.

!!! note
    `lead_time_exponent=0` gives uniform weights.
    For most losses, this is the same as the unweighted loss.
    For a loss that is not linear over the full tensor (for example `rmse`, or `amse` with `wavenumber_weight=fastnet`), the result is near to the unweighted loss, but not equal.

!!! warning
    Use a loss that returns a scalar. If the loss has `reduction='none'`, CryoCast raises a `ValueError` when it makes the loss.
