# Add a processor

A processor is between the encoders and the decoder in an `EncodeProcessDecode` model.
It gets the combined latent representation of all inputs and makes a latent forecast.
For the full pipeline, see [Add a model](add-a-model.md).

## The processor interface

All processors are subclasses of `BaseProcessor` from `cryocast.models.processors`.
The model gives these keyword arguments to the constructor. Pass them to `super().__init__()`:

| Argument | Content |
|----------|---------|
| `data_space` | The combined latent space. `data_space.channels` is the number of latent channels `C`. |
| `n_history_steps` | The number of history steps |
| `n_forecast_steps` | The number of forecast steps |

A processor changes `(N, n_history_steps, C, H, W)` to `(N, n_forecast_steps, C, H, W)`.
Implement one of these two methods:

| Method | Signature | When to implement it |
|--------|-----------|----------------------|
| `forward` | `(x: TensorNCHW) -> TensorNCHW` | The processor predicts one step at a time, with the same logic in training and inference. |
| `rollout` | `(x: TensorNTCHW, y: TensorNTCHW \| None = None, *, has_data: Tensor \| None = None) -> ProcessorOutput` | The processor needs the full time dimension, or it does different operations in training and inference. |

The default `rollout` keeps a window of the `n_history_steps` most recent steps.
For each forecast step, it joins the window on the channel dimension and calls `forward`.
Then it adds the prediction to the window and removes the oldest step.
Thus `forward` gets `(N, n_history_steps * C, H, W)` and must return `(N, C, H, W)`.

A [physical rollout](../user-guide/forecast-rollout.md) calls `forward` directly.
If you implement only `rollout`, you cannot use a physical rollout.

## Implement `forward`

```python
from typing import Any

from typing_extensions import override

from cryocast.models.processors import BaseProcessor
from cryocast.types import TensorNCHW


class MyProcessor(BaseProcessor):
    def __init__(self, *, hidden_dim: int = 128, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        in_channels = self.data_space.channels * self.n_history_steps
        out_channels = self.data_space.channels
        self.model = ...  # your nn.Module here

    @override
    def forward(self, x: TensorNCHW) -> TensorNCHW:
        return self.model(x)
```

You can train this processor in single-stage or multistage mode.

## Implement `rollout`

Some processors do different operations in training and in inference.
For example, a diffusion processor adds noise to the target during training and predicts that noise.
During inference, it starts from random noise and removes the noise step by step.

`rollout` gets two tensors:

- `x` contains the encoded inputs for the history steps, with the shape `(N, n_history_steps, C, H, W)`.
- `y` contains the encoded inputs for the forecast steps, with the shape `(N, n_forecast_steps, C, H, W)`.

`x` and `y` are in the same latent space, with the same channels in the same sequence.
`y` contains all the input groups, not only the target group.

The model gives `y` only during training, and only if the processor sets `computes_loss_in_latent_space=True`.
In all other cases, `y` is `None`.

```python
from typing import Any

from typing_extensions import override

from cryocast.models.processors import BaseProcessor
from cryocast.types import ProcessorOutput, TensorNTCHW


class MyDiffusionProcessor(BaseProcessor):
    def __init__(self, **kwargs: Any) -> None:
        super().__init__(computes_loss_in_latent_space=True, **kwargs)

    @override
    def rollout(
        self,
        x: TensorNTCHW,
        y: TensorNTCHW | None = None,
        *,
        has_data: Tensor | None = None,
    ) -> ProcessorOutput:
        if y is not None:
            # Training: return the prediction and the latent loss
            prediction, loss = self._training(x, y)
            return ProcessorOutput(prediction=prediction, loss=loss)
        # Inference: return the prediction only
        return ProcessorOutput(prediction=self._inference(x))
```

`ProcessorOutput` has three fields:

| Field | Content |
|-------|---------|
| `prediction` | The latent forecast. During training, it can have from 1 to `n_forecast_steps` steps. |
| `loss` | The latent loss. Set it during training if `computes_loss_in_latent_space=True`. |
| `sample_mask` | Optional. A boolean mask with shape `(N,)` that selects the samples for the prediction loss. `None` selects all samples. |

### Loss in latent space

By default, the model decodes the prediction from `rollout` and calculates the loss against the target.
The model then ignores the `loss` field.

If the processor sets `computes_loss_in_latent_space=True`, the model uses a `LatentObjective`:

1. The data module loads each input group for the forecast steps, with one `future_<input>` key for each group.
2. The model encodes these inputs, detaches them, and gives them to `rollout` as `y`.
3. The model uses the `loss` from `rollout` for the backward pass. If `loss` is `None`, the model raises a `ValueError`.
4. The model decodes the prediction under `torch.no_grad()` for the metrics and the callbacks.

The latent loss does not go through the decoder.
Two optional loss terms can train the decoder.
Set their weights at the top level of the model config:

```yaml
loss_weights:
  reconstruction: 1.0
  prediction: 0.5
```

| Weight | Default | Effect | Logged as |
|--------|---------|--------|-----------|
| `reconstruction` | `0` | Decodes `y` and compares it to the target. This trains the encoders and the decoder, and keeps the latent space compatible with the decoder. | `train_reconstruction_loss` |
| `prediction` | `0` | Decodes `prediction` with gradients and compares it to the target. It uses only the samples in `sample_mask`. This trains the processor, the decoder and the encoders. | `train_prediction_loss` |

The model logs the latent loss as `train_latent_loss` if one of the weights is greater than `0`.
The weights must not be negative.
If both weights are `0`, the model freezes the decoder and the finaliser.
Single-stage training then fails, so use multistage training or set a weight.
If `reconstruction` is `0` and the encoders or the decoder can train, the model logs a warning.
If `prediction` is greater than `0`, the `prediction` from `rollout` must have gradients during training.
For `DiffusionProcessor`, `sample_mask` selects the samples with a diffusion timestep below `prediction_loss_cutoff` (default `0.5`) of `timesteps`.

A processor with `computes_loss_in_latent_space=True` cannot use a physical rollout.

!!! warning
    Do not use the `future_<input>` keys in other parts of the model.
    They contain ground-truth data for the forecast steps.
    The model uses them only for the training loss, and does not give them to `forward`.

!!! note
    The data module loads the forecast steps only if the processor sets `computes_loss_in_latent_space=True`.
    The encoder and decoder stages of multistage training do not load them.
    A sample is valid only if all input groups have data for all forecast steps.
    Thus the dataset can contain fewer samples. For example, the Argo data has some missing dates.

!!! note
    The latent loss uses all channels of the latent space with the same weight.
    Most of these channels come from input groups that are not the target, for example ERA5.

### Latent statistics

A processor can have a `latent_normaliser` attribute, for example a `LatentNormaliser` from `cryocast.models.diffusion`.
If this normaliser is not fitted, the model measures the latent statistics before the first optimiser step.
`DiffusionProcessor` makes one if you set `normalise_latents: true`.

## Register the processor in config

Add a model config under `cryocast/config/model/`.
Set `processor._target_` to your class:

```yaml
# cryocast/config/model/cnn_mydiffusion_cnn.yaml
_target_: cryocast.models.EncodeProcessDecode

name: cnn-mydiffusion-cnn

loss_weights:
  reconstruction: 1.0
  prediction: 1.0

encoders:
  latent_space: [144, 144]
  era5:
    _target_: cryocast.models.encoders.CNNEncoder
  float-argo:
    _target_: cryocast.models.encoders.CNNEncoder
  sic-osisaf:
    _target_: cryocast.models.encoders.CNNEncoder

processor:
  _target_: my_package.processors.MyDiffusionProcessor

decoder:
  _target_: cryocast.models.decoders.CNNDecoder
```

The model config must have one encoder for each input group of the `variables` config.
The default `variables: sic-osisaf` has the input groups `era5`, `float-argo` and `sic-osisaf`.
Train the model:

```bash
uv run cryocast train model=cnn_mydiffusion_cnn
```
