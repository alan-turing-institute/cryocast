# Train a model in multiple stages

Multistage training is an alternative to [single-stage training](train.md) for `EncodeProcessDecode` models.
Each stage trains one component, and the last stage trains the full model.
The stages share their modules with the full model, so the full model gets the weights of each stage.
Each stage freezes the modules that it does not train.
Use multistage training for large models, for inputs with very different properties, or for more control of each component.

## The stages

CryoCast trains the stages in this sequence.
The stage name is the prefix of the stage checkpoint and the label of the stage in the logs.

| Stage | Name | Config key | Trains | Resumable |
|-------|------|------------|--------|-----------|
| 1. Encoders | `encoder-<input>` | `encoders` | Each encoder, one stage for each input, with a disposable decoder | Yes |
| 2. Decoder | `decoder` | `decoder` | The decoder, with the encoders frozen | Yes |
| 3. Processor | `processor` | `processor` | The processor, with the encoders and the decoder frozen | Yes |
| 4. Finetune | `finetune` | `finetune` | The full model, with all modules unfrozen | No |

CryoCast does not train an encoder for the target, unless the target is also an input.
The processor stage uses the rollout options of the full model.

Some processors, for example `DiffusionProcessor`, calculate their loss in latent space.
For these processors, the finetune stage trains the decoder only if `loss_weights.reconstruction` or `loss_weights.prediction` is above `0`.
If both weights are `0` (the class default), the decoder stays frozen.
For more information, see [Loss in latent space](add-a-processor.md#loss-in-latent-space).

![Stage 1 diagram](../assets/staged-training-stage1.png)
![Stage 2 diagram](../assets/staged-training-stage2.png)
![Stage 3 diagram](../assets/staged-training-stage3.png)
![Stage 4 diagram](../assets/staged-training-stage4.png)

## 1. Run multistage training

Run this command:

```bash
uv run cryocast train --config-name <your-name>.local --multistage
```

After each stage, CryoCast saves a stage checkpoint in the `checkpoints` directory of the run.
The file name is `<name>.epoch=<epoch>-step=<step>.ckpt`, for example `decoder.epoch=12-step=3900.ckpt`.
If the stage has a best checkpoint, CryoCast moves that checkpoint to this name.
To evaluate the trained model, use the `finetune.*.ckpt` checkpoint.

## 2. Resume a run that stopped

To resume a run, give its checkpoint directory to `--checkpoint-dir`:

```bash
uv run cryocast train --config-name <your-name>.local --multistage --checkpoint-dir <base_path>/training/wandb/run-<date>-<id>/checkpoints
```

For each resumable stage, CryoCast looks for a `<name>.epoch=*-step=*.ckpt` file in this directory.
If it finds one, it loads the weights and does not train the stage.
If it finds more than one, it uses the last file in name order.
The finetune stage always trains.

Use the same model config as the original run.
If the model config is different, the weights do not load.

!!! warning "Diffusion checkpoints from earlier versions"
    Do not use checkpoints from earlier `DiffusionProcessor` runs. They do not load.
    The processor now predicts all the channels of the latent space, so its output width changed.
    This applies to `cnn_ddpm_cnn`, `cnn_ddim_cnn`, `dc_ddpm_dc` and `dc_ddim_dc`.
    Train these models again.

    Checkpoints from other models still load.
    CryoCast ignores their stored `target_encoder` weights.

    Earlier multistage runs also saved an `encoder-target.*.ckpt` checkpoint, which CryoCast does not use now.
    To resume one of these runs with `--checkpoint-dir`, remove the `processor.*.ckpt` files first.
    CryoCast then loads the encoder and decoder checkpoints and trains the processor again.

## 3. Change the settings of a stage

Each stage uses the top-level `train` config.
To change the settings of a stage, add a block under `train.multistage`.
The block key is the config key of the stage, from [the stages table](#the-stages).
The `encoders` block applies to all the encoder stages.

```yaml
train:
  trainer:
    max_epochs: 20
  multistage:
    encoders:
      scheduler:
        T_max: 10
      trainer:
        max_epochs: 10
    finetune:
      optimizer:
        lr: 1e-4
      scheduler:
        T_max: 5
      trainer:
        max_epochs: 5
```

You can change all the keys under `train` for each stage, for example `optimizer`, `scheduler`, `trainer` and `callbacks`.
A stage that has no value for a key uses the top-level `train` value.
The default config sets the finetune `lr` to `5e-4`. The other stages use the default `lr` of `5e-3`.

!!! warning "Set `T_max` for each stage that changes `max_epochs`"
    CryoCast resolves `train.scheduler.T_max` from the top-level `max_epochs` before it applies the stage blocks.
    If a stage changes `trainer.max_epochs`, also set `scheduler.T_max` in the same block.
    If you do not, the cosine schedule of the learning rate does not match the length of the stage.
