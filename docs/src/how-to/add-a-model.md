# Add a model

There are two types of CryoCast model:

- A **standalone model** is a subclass of `BaseModel`. It gets all the inputs and makes the forecast itself.
- An **encode-process-decode model** is an `EncodeProcessDecode`. You only add a processor. See [Add a processor](add-a-processor.md).

## Tensor format

All CryoCast models use tensors in `NTCHW` format:

| Dimension | Description |
|-----------|---------|
| `N` | Batch size |
| `T` | History steps (inputs) or forecast steps (outputs) |
| `C` | Channels (variables) |
| `H` | Height |
| `W` | Width |

`N` and `T` are the same for all inputs, but `C`, `H` and `W` can be different for each dataset.
For example, with 3 history steps and 4 forecast steps, input `k` has the shape `(N, 3, C_k, H_k, W_k)`.
The output has the shape `(N, 4, C_out, H_out, W_out)`.

## Standalone models

A standalone model gets a `dict[str, TensorNTCHW]` that maps each dataset name to its tensor.
It returns one tensor with the shape `(N, n_forecast_steps, C_out, H_out, W_out)`.
`Persistence`, `Climatology` and `DDPM` are standalone models.

![Standalone pipeline diagram](../assets/pipeline-standalone.png)

| | |
|---|---|
| **Advantage** | The model gets all input variables with no transformation. |
| **Disadvantage** | The model must combine datasets that have different shapes or types. |

### 1. Write the model class

Make a subclass of `BaseModel` and implement `forward`.
`ModelService` gives the data and training arguments to the constructor, so pass all keyword arguments to `super().__init__()`.

```python
from typing import Any

from typing_extensions import override

from cryocast.models import BaseModel
from cryocast.types import TensorNTCHW


class MyModel(BaseModel):
    def __init__(self, *, hidden_dim: int = 64, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.model = ...  # your nn.Module here

    @override
    def forward(self, inputs: dict[str, TensorNTCHW]) -> TensorNTCHW:
        # Return a tensor with shape (N, n_forecast_steps, C_out, H_out, W_out)
        return self.model(inputs)
```

These attributes are available after `super().__init__()`:

| Attribute | Content |
|-----------|---------|
| `input_spaces` | One `DataSpace` for each input dataset, with its name, channels and shape |
| `output_space` | The `DataSpace` of the forecast target |
| `n_history_steps`, `n_forecast_steps` | The window lengths |
| `target_variable_indices` | The indices of the target variables in the input dataset with the same name as `output_space` |

### 2. Register the model in config

Add a model config under `cryocast/config/model/`:

```yaml
# cryocast/config/model/my_model.yaml
_target_: my_package.models.MyModel
name: my-model
hidden_dim: 64
```

Train the model:

```bash
uv run cryocast train model=my_model
```

## Encode-process-decode models

An `EncodeProcessDecode` model converts all inputs into a shared latent space `(H_latent, W_latent)`.
Set the latent space with `encoders.latent_space` in the model config.
The model config must have one encoder for each input dataset.
The target dataset needs an encoder only if it is also an input.

1. The encoder for dataset `k` changes `(N, T_history, C_k, H_k, W_k)` to `(N, T_history, C_k_latent, H_latent, W_latent)`.
2. An `EncoderCollection` joins the encoded tensors to make `(N, T_history, C_latent, H_latent, W_latent)`.
3. The **processor** changes this tensor to `(N, T_forecast, C_latent, H_latent, W_latent)`.
4. The **decoder** changes the processor output to `(N, T_forecast, C_out, H_out, W_out)`.
5. The **finaliser** applies the range restriction, the skip connection and the mask.

![Encode-process-decode pipeline diagram](../assets/pipeline-encode-process-decode.png)

| | |
|---|---|
| **Advantage** | All inputs go into one latent space, so the processor can learn only the change over time. |
| **Disadvantage** | The latent space can lose some spatial correlations of the inputs. |

These processors are available:

| Processor | Example model config |
|-----------|----------------------|
| `UNetProcessor` | `cnn_unet_cnn`, `unet` |
| `VitProcessor` | `cnn_vit_cnn` |
| `GSTAProcessor` | `cnn_gsta_cnn` |
| `ConvLSTMProcessor` | `cnn_convlstm_cnn` |
| `DiffusionProcessor` | `cnn_ddpm_cnn`, `cnn_ddim_cnn` |
| `NullProcessor` | None. It returns the last latent frame (persistence). |

To write a new processor, see [Add a processor](add-a-processor.md).
To change how the model advances the forecast, see [Forecast rollout](../user-guide/forecast-rollout.md).
