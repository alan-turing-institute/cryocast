import itertools
import logging
import re
from pathlib import Path
from typing import Any

import pytest
import torch
from omegaconf import DictConfig, OmegaConf
from torch import nn
from typing_extensions import override

from cryocast.losses import LeadTimeWeightedLoss
from cryocast.models.common.normalisations import ChannelNorm2D
from cryocast.models.processors import (
    BaseProcessor,
    ConvLSTMProcessor,
    DiffusionProcessor,
    NullProcessor,
    UNetProcessor,
    VitProcessor,
)
from cryocast.types import DataSpace, ProcessorOutput


class TestBaseProcessor:
    def test_rollout_requires_forward_implementation(self) -> None:
        latent_space = DataSpace(name="latent", channels=3, shape=(4, 4))
        processor = BaseProcessor(
            data_space=latent_space,
            n_forecast_steps=2,
            n_history_steps=2,
        )
        with pytest.raises(
            NotImplementedError,
            match=r"If you are using the default forward method, you must implement rollout.",
        ):
            processor.rollout(
                torch.randn(1, 2, latent_space.channels, *latent_space.shape)
            )


class TestRolloutSlidingWindow:
    """Regression tests for issue #272.

    Every prediction should be conditioned on the full window of n_history_steps
    timesteps, not a single timestep, and once n_forecast_steps > n_history_steps
    the window should slide forward using the most recently produced timestep
    rather than replaying stale original history.
    """

    def test_forward_receives_full_concatenated_window(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        latent_space = DataSpace(name="latent", channels=2, shape=(4, 4))
        n_history_steps, n_forecast_steps = 3, 5
        processor = NullProcessor(
            data_space=latent_space,
            n_forecast_steps=n_forecast_steps,
            n_history_steps=n_history_steps,
        )
        # Record the input of every forward call, delegating to the real forward
        calls: list[torch.Tensor] = []
        original_forward = processor.forward

        def recording_forward(x: torch.Tensor) -> torch.Tensor:
            calls.append(x)
            return original_forward(x)

        monkeypatch.setattr(processor, "forward", recording_forward)
        x = torch.randn(1, n_history_steps, latent_space.channels, *latent_space.shape)
        processor.rollout(x)

        assert len(calls) == n_forecast_steps
        # Every call must see the whole window, not a single timestep
        window_shape = (1, latent_space.channels * n_history_steps, *latent_space.shape)
        assert all(call.shape == window_shape for call in calls)

        # The first call's window is exactly the original history, oldest to newest
        assert torch.equal(calls[0], x.flatten(1, 2))

        # Later windows drop the oldest timestep and append the newest prediction. The
        # NullProcessor predicts its newest input timestep, which starts as h2.
        _, h1, h2 = x.unbind(dim=1)
        assert torch.equal(calls[1], torch.cat([h1, h2, h2], dim=1))
        assert torch.equal(calls[2], torch.cat([h2, h2, h2], dim=1))

    def test_null_processor_persistence_not_leapfrog(self) -> None:
        """Check NullProcessor.rollout reduces to true persistence.

        Before the fix, NullProcessor.rollout with n_forecast_steps > n_history_steps
        replayed the original history in a fixed cycle (e.g. [h0, h1, h2, h0, h1, h2])
        instead of repeating the most recent timestep. It should now reduce to true
        persistence: every forecast timestep equals the last known history timestep.
        """
        latent_space = DataSpace(name="latent", channels=1, shape=(1, 1))
        n_history_steps, n_forecast_steps = 3, 6
        processor = NullProcessor(
            data_space=latent_space,
            n_forecast_steps=n_forecast_steps,
            n_history_steps=n_history_steps,
        )
        history_values = [0.10, 0.15, 0.20]
        x = torch.tensor(history_values).reshape(1, n_history_steps, 1, 1, 1)

        result = processor.rollout(x)
        forecast = result.prediction.reshape(-1).tolist()

        assert forecast == pytest.approx([history_values[-1]] * n_forecast_steps)


@pytest.mark.parametrize("test_batch_size", [1, 2], ids=lambda b: f"batch{b}")
@pytest.mark.parametrize(
    "test_latent_chw", [(128, 32, 32), (3, 100, 200)], ids=["128x32x32", "3x100x200"]
)
@pytest.mark.parametrize("test_n_forecast_steps", [1, 2], ids=lambda n: f"forecast{n}")
@pytest.mark.parametrize("test_n_history_steps", [1, 2], ids=lambda n: f"history{n}")
class TestNullProcessor:
    def test_forward_shape(
        self,
        test_batch_size: int,
        test_latent_chw: tuple[int, int, int],
        test_n_forecast_steps: int,
        test_n_history_steps: int,
    ) -> None:
        latent_space = DataSpace(
            name="latent", channels=test_latent_chw[0], shape=test_latent_chw[1:]
        )
        processor = NullProcessor(
            data_space=latent_space,
            n_forecast_steps=test_n_forecast_steps,
            n_history_steps=test_n_history_steps,
        )
        result = processor.rollout(
            torch.randn(
                test_batch_size,
                test_n_history_steps,
                latent_space.channels,
                *latent_space.shape,
            )
        )
        assert isinstance(result, ProcessorOutput)
        assert result.prediction.shape == (
            test_batch_size,
            test_n_forecast_steps,
            latent_space.channels,
            *latent_space.shape,
        )
        assert result.loss is None


class TestUNetProcessor:
    @pytest.mark.parametrize(
        ("test_kwargs", "match"),
        [
            ({"kernel_size": -1}, r"Kernel size must be greater than 0."),
            ({"kernel_size": 0}, r"Kernel size must be greater than 0."),
            ({"start_out_channels": -1}, r"Start out channels must be greater than 0."),
            ({"start_out_channels": 0}, r"Start out channels must be greater than 0."),
            ({"norm_type": "unknown"}, r"Unknown norm_type: unknown"),
        ],
        ids=[
            "kernel_size-negative",
            "kernel_size-zero",
            "start_out_channels-negative",
            "start_out_channels-zero",
            "norm_type-unknown",
        ],
    )
    def test_rejects_invalid_hyperparameters(
        self, test_kwargs: dict[str, Any], match: str
    ) -> None:
        latent_space = DataSpace(name="latent", channels=3, shape=(32, 32))
        with pytest.raises(ValueError, match=match):
            UNetProcessor(
                data_space=latent_space,
                n_forecast_steps=1,
                n_history_steps=1,
                **{"kernel_size": 1, "start_out_channels": 8, **test_kwargs},
            )

    @pytest.mark.parametrize(
        ("test_norm_type", "expected_norm"),
        [
            ("batchnorm", nn.BatchNorm2d),
            ("channelnorm", ChannelNorm2D),
            ("groupnorm", nn.GroupNorm),
        ],
        ids=["batchnorm", "channelnorm", "groupnorm"],
    )
    def test_norm_type_used_throughout(
        self, test_norm_type: str, expected_norm: type[nn.Module]
    ) -> None:
        latent_space = DataSpace(name="latent", channels=3, shape=(32, 32))
        processor = UNetProcessor(
            data_space=latent_space,
            kernel_size=1,
            n_forecast_steps=1,
            n_history_steps=1,
            norm_type=test_norm_type,
            start_out_channels=8,
        )
        norm_classes = (nn.BatchNorm2d, ChannelNorm2D, nn.GroupNorm)
        norms = [m for m in processor.modules() if isinstance(m, norm_classes)]
        assert norms
        assert all(isinstance(m, expected_norm) for m in norms)

    @pytest.mark.parametrize(
        "test_latent_hw",
        [(100, 200), (32, 40), (16, 16), (16, 32)],
        ids=["100x200", "32x40", "16x16", "16x32"],
    )
    def test_rejects_latent_shape_not_divisible_by_16(
        self, test_latent_hw: tuple[int, int]
    ) -> None:
        latent_space = DataSpace(name="latent", channels=3, shape=test_latent_hw)
        processor = UNetProcessor(
            data_space=latent_space,
            kernel_size=1,
            n_forecast_steps=1,
            n_history_steps=1,
            start_out_channels=7,
        )
        height, width = test_latent_hw
        msg = (
            f"Latent space height ({height}) and width ({width}) must each be "
            "divisible by 16 with a factor more than 1."
        )
        with pytest.raises(ValueError, match=re.escape(msg)):
            processor.rollout(torch.randn(1, 1, 3, height, width))

    @pytest.mark.parametrize("test_batch_size", [1, 2], ids=lambda b: f"batch{b}")
    @pytest.mark.parametrize(
        "test_latent_chw", [(128, 32, 32), (3, 32, 64)], ids=["128x32x32", "3x32x64"]
    )
    @pytest.mark.parametrize(
        "test_n_forecast_steps", [1, 2], ids=lambda n: f"forecast{n}"
    )
    @pytest.mark.parametrize(
        "test_n_history_steps", [1, 2], ids=lambda n: f"history{n}"
    )
    @pytest.mark.parametrize(
        "test_start_out_channels", [7, 32], ids=lambda c: f"start_out{c}"
    )
    @pytest.mark.parametrize("test_kernel_size", [1, 3], ids=lambda k: f"kernel{k}")
    def test_forward_shape(
        self,
        test_batch_size: int,
        test_kernel_size: int,
        test_latent_chw: tuple[int, int, int],
        test_n_forecast_steps: int,
        test_n_history_steps: int,
        test_start_out_channels: int,
    ) -> None:
        latent_space = DataSpace(
            name="latent", channels=test_latent_chw[0], shape=test_latent_chw[1:]
        )
        processor = UNetProcessor(
            data_space=latent_space,
            kernel_size=test_kernel_size,
            n_forecast_steps=test_n_forecast_steps,
            n_history_steps=test_n_history_steps,
            start_out_channels=test_start_out_channels,
        )
        result = processor.rollout(
            torch.randn(
                test_batch_size,
                test_n_history_steps,
                latent_space.channels,
                *latent_space.shape,
            )
        )
        assert isinstance(result, ProcessorOutput)
        assert result.prediction.shape == (
            test_batch_size,
            test_n_forecast_steps,
            latent_space.channels,
            *latent_space.shape,
        )


class TestVitProcessor:
    def test_rejects_non_square_input(self) -> None:
        latent_space = DataSpace(name="latent", channels=4, shape=(16, 32))
        with pytest.raises(ValueError, match="height and width"):
            VitProcessor(
                data_space=latent_space,
                n_forecast_steps=1,
                n_history_steps=1,
            )

    @pytest.mark.parametrize("test_batch_size", [1, 2], ids=lambda b: f"batch{b}")
    @pytest.mark.parametrize(
        "test_latent_chw", [(4, 16, 16), (8, 32, 32)], ids=["4x16x16", "8x32x32"]
    )
    @pytest.mark.parametrize(
        "test_n_forecast_steps", [1, 2], ids=lambda n: f"forecast{n}"
    )
    @pytest.mark.parametrize(
        "test_n_history_steps", [1, 2], ids=lambda n: f"history{n}"
    )
    def test_forward_shape(
        self,
        test_batch_size: int,
        test_latent_chw: tuple[int, int, int],
        test_n_forecast_steps: int,
        test_n_history_steps: int,
    ) -> None:
        latent_space = DataSpace(
            name="latent",
            channels=test_latent_chw[0],
            shape=test_latent_chw[1:],
        )
        processor = VitProcessor(
            data_space=latent_space,
            n_forecast_steps=test_n_forecast_steps,
            n_history_steps=test_n_history_steps,
            depth=1,
            emb_dim=16,
            heads=4,
            mlp_dim=32,
            patch_size=4,
        )
        result = processor.rollout(
            torch.randn(
                test_batch_size,
                test_n_history_steps,
                latent_space.channels,
                *latent_space.shape,
            )
        )
        assert isinstance(result, ProcessorOutput)
        assert result.prediction.shape == (
            test_batch_size,
            test_n_forecast_steps,
            latent_space.channels,
            *latent_space.shape,
        )


_DIFFUSION_LATENT_CHW = (4, 16, 16)
_DIFFUSION_ROLLOUT_CASES = list(
    itertools.product([1, 2], [1, 2], [1, 2], [True, False])
)
diffusion_rollout_cases = pytest.mark.parametrize(
    (
        "test_batch_size",
        "test_n_forecast_steps",
        "test_n_history_steps",
        "test_use_autoregressive",
    ),
    _DIFFUSION_ROLLOUT_CASES,
    ids=[
        f"batch{b}-forecast{f}-history{h}-{'autoregressive' if a else 'direct'}"
        for b, f, h, a in _DIFFUSION_ROLLOUT_CASES
    ],
)


def _diffusion_processor(
    *,
    n_forecast_steps: int = 1,
    n_history_steps: int = 1,
    use_autoregressive: bool = True,
    loss: DictConfig | nn.Module | None = None,
    timesteps: int = 2,
    **sampler: Any,
) -> DiffusionProcessor:
    """Make a small DiffusionProcessor on the shared latent space."""
    return DiffusionProcessor(
        data_space=DataSpace(
            name="combined",
            channels=_DIFFUSION_LATENT_CHW[0],
            shape=_DIFFUSION_LATENT_CHW[1:],
        ),
        n_forecast_steps=n_forecast_steps,
        n_history_steps=n_history_steps,
        timesteps=timesteps,
        start_out_channels=8,
        dropout_rate=0.0,
        use_autoregressive=use_autoregressive,
        loss=nn.MSELoss() if loss is None else loss,
        **sampler,
    )


def _assert_every_channel_is_generated(
    prediction: torch.Tensor, x: torch.Tensor
) -> None:
    """Check that no (lead time, channel) slice copies the last observed frame."""
    unchanged = (prediction == x[:, -1:]).flatten(-2).all(dim=-1).all(dim=0)
    assert not unchanged.any()


class TestDDPMProcessor:
    @diffusion_rollout_cases
    def test_inference_generates_every_channel(
        self,
        *,
        test_batch_size: int,
        test_n_forecast_steps: int,
        test_n_history_steps: int,
        test_use_autoregressive: bool,
    ) -> None:
        processor = _diffusion_processor(
            n_forecast_steps=test_n_forecast_steps,
            n_history_steps=test_n_history_steps,
            use_autoregressive=test_use_autoregressive,
        )
        x = torch.randn(test_batch_size, test_n_history_steps, *_DIFFUSION_LATENT_CHW)
        with torch.no_grad():
            result = processor.rollout(x)

        assert isinstance(result, ProcessorOutput)
        assert result.loss is None
        assert result.sample_mask is None
        assert result.prediction.shape == (
            test_batch_size,
            test_n_forecast_steps,
            *_DIFFUSION_LATENT_CHW,
        )
        _assert_every_channel_is_generated(result.prediction, x)

    @diffusion_rollout_cases
    def test_training_returns_loss_that_backprops(
        self,
        *,
        test_batch_size: int,
        test_n_forecast_steps: int,
        test_n_history_steps: int,
        test_use_autoregressive: bool,
    ) -> None:
        processor = _diffusion_processor(
            n_forecast_steps=test_n_forecast_steps,
            n_history_steps=test_n_history_steps,
            use_autoregressive=test_use_autoregressive,
        )
        x = torch.randn(test_batch_size, test_n_history_steps, *_DIFFUSION_LATENT_CHW)
        y = torch.randn(test_batch_size, test_n_forecast_steps, *_DIFFUSION_LATENT_CHW)
        result = processor.rollout(x, y)

        assert isinstance(result, ProcessorOutput)
        n_steps = 1 if test_use_autoregressive else test_n_forecast_steps
        assert result.prediction.shape == (
            test_batch_size,
            n_steps,
            *_DIFFUSION_LATENT_CHW,
        )
        assert result.loss is not None
        assert result.loss.ndim == 0

        result.loss.backward()
        assert any(
            p.grad is not None and p.grad.abs().sum() > 0
            for p in processor.model.parameters()
        )

    @pytest.mark.parametrize(
        "test_use_autoregressive", [True, False], ids=["autoregressive", "direct"]
    )
    def test_training_prediction_is_differentiable_x0_estimate(
        self, *, test_use_autoregressive: bool
    ) -> None:
        n_forecast_steps = 3
        processor = _diffusion_processor(
            n_forecast_steps=n_forecast_steps,
            n_history_steps=2,
            use_autoregressive=test_use_autoregressive,
        )
        x = torch.randn(2, 2, *_DIFFUSION_LATENT_CHW)
        y = torch.randn(2, n_forecast_steps, *_DIFFUSION_LATENT_CHW)

        torch.manual_seed(0)
        result = processor.rollout(x, y)

        # Reproduce the x_0 estimate with the same RNG draws
        torch.manual_seed(0)
        with torch.no_grad():
            y_flat = y[:, 0] if test_use_autoregressive else y.flatten(1, 2)
            t = torch.randint(0, processor.timesteps, (2,)).long()
            noise = torch.randn_like(y_flat)
            noisy_y = processor.diffusion.q_sample(y_flat, t, noise)
            pred_v = processor.model(noisy_y, t, x.flatten(1, 2))
            pred_x0 = processor.diffusion.calculate_v(
                x_start=pred_v, noise=noisy_y, t=t
            ).unflatten(1, (-1, _DIFFUSION_LATENT_CHW[0]))

        n_steps = 1 if test_use_autoregressive else n_forecast_steps
        assert result.prediction.shape == (2, n_steps, *_DIFFUSION_LATENT_CHW)
        torch.testing.assert_close(result.prediction.detach(), pred_x0)
        assert result.sample_mask is not None
        # Default fraction 0.5 of timesteps=2: only t=0 counts
        assert torch.equal(result.sample_mask, t < 1)

        # Backpropagate through the prediction only
        assert result.prediction.requires_grad
        result.prediction.sum().backward()
        assert any(
            p.grad is not None and p.grad.abs().sum() > 0
            for p in processor.model.parameters()
        )

    def test_training_sample_mask_keeps_lower_half_of_timesteps(self) -> None:
        processor = _diffusion_processor(timesteps=4)
        batch_size = 16
        x = torch.randn(batch_size, 1, *_DIFFUSION_LATENT_CHW)
        y = torch.randn(batch_size, 1, *_DIFFUSION_LATENT_CHW)

        torch.manual_seed(0)
        result = processor.rollout(x, y)
        torch.manual_seed(0)
        t = torch.randint(0, processor.timesteps, (batch_size,))

        assert result.sample_mask is not None
        assert result.sample_mask.dtype == torch.bool
        # With timesteps=4, only t in {0, 1} counts
        assert torch.equal(result.sample_mask, t < 2)
        # The seed gives timesteps on both sides of the cutoff
        assert result.sample_mask.any()
        assert not result.sample_mask.all()

    # n_forecast_steps=3 differs from the 4 latent channels so a swapped (C, T) unflatten
    # changes the number of lead times seen by the wrapped loss
    @pytest.mark.parametrize(
        "test_n_forecast_steps", [1, 3], ids=lambda n: f"forecast{n}"
    )
    @pytest.mark.parametrize(
        "test_use_autoregressive", [True, False], ids=["autoregressive", "direct"]
    )
    def test_training_supports_lead_time_weighted_loss(
        self,
        monkeypatch: pytest.MonkeyPatch,
        *,
        test_n_forecast_steps: int,
        test_use_autoregressive: bool,
    ) -> None:
        """Restore forecast time for lead-time weighted latent diffusion loss."""
        batch_size = 2
        processor = _diffusion_processor(
            n_forecast_steps=test_n_forecast_steps,
            use_autoregressive=test_use_autoregressive,
            loss=OmegaConf.create(
                {"_target_": "torch.nn.MSELoss", "lead_time_exponent": 2.0}
            ),
        )
        assert isinstance(processor.loss_fn, LeadTimeWeightedLoss)
        assert isinstance(processor.loss_fn._wrapped_loss, nn.MSELoss)
        assert processor.loss_fn.exponent == pytest.approx(2.0)
        # Record the per-step NCHW slices that the wrapped loss receives
        wrapped_loss = processor.loss_fn._wrapped_loss
        original_forward = wrapped_loss.forward
        calls: list[tuple[torch.Size, torch.Size]] = []

        def recording_forward(
            prediction: torch.Tensor, target: torch.Tensor
        ) -> torch.Tensor:
            calls.append((prediction.shape, target.shape))
            return original_forward(prediction, target)

        monkeypatch.setattr(wrapped_loss, "forward", recording_forward)
        x = torch.randn(batch_size, 1, *_DIFFUSION_LATENT_CHW)
        y = torch.randn(batch_size, test_n_forecast_steps, *_DIFFUSION_LATENT_CHW)

        result = processor.rollout(x, y)

        expected_steps = 1 if test_use_autoregressive else test_n_forecast_steps
        assert len(calls) == expected_steps
        expected_shape = (batch_size, *_DIFFUSION_LATENT_CHW)
        assert all(shapes == (expected_shape,) * 2 for shapes in calls)
        assert result.loss is not None
        assert result.loss.ndim == 0
        assert torch.isfinite(result.loss)

    @pytest.mark.parametrize(
        ("test_use_autoregressive", "test_lead_time_exponent", "expect_warning"),
        [(True, 2.0, True), (False, 2.0, False), (True, None, False)],
        ids=["autoregressive-weighted", "direct-weighted", "autoregressive-unweighted"],
    )
    def test_warns_when_lead_time_weighting_ignored(
        self,
        caplog: pytest.LogCaptureFixture,
        *,
        test_use_autoregressive: bool,
        test_lead_time_exponent: float | None,
        expect_warning: bool,
    ) -> None:
        with caplog.at_level(logging.WARNING, logger="cryocast.losses"):
            _diffusion_processor(
                n_forecast_steps=2,
                use_autoregressive=test_use_autoregressive,
                loss=OmegaConf.create(
                    {
                        "_target_": "torch.nn.MSELoss",
                        "lead_time_exponent": test_lead_time_exponent,
                    }
                ),
            )
        warned = any("has no effect" in r.getMessage() for r in caplog.records)
        assert warned is expect_warning

    @pytest.mark.parametrize(
        ("test_train_sampler", "test_infer_sampler"),
        [((None, 1.0), (1, 0.0)), ((1, 0.0), (None, 1.0)), ((2, 0.0), (1, 0.5))],
        ids=["ddpm-to-ddim", "ddim-to-ddpm", "ddim-to-other-ddim"],
    )
    def test_checkpoint_can_be_sampled_with_different_settings(
        self,
        tmp_path: Path,
        test_train_sampler: tuple[int | None, float],
        test_infer_sampler: tuple[int | None, float],
    ) -> None:
        """Weights saved with one (ddim_steps, eta) load and sample with another."""
        train_ddim_steps, train_eta = test_train_sampler
        infer_ddim_steps, infer_eta = test_infer_sampler

        # Train with one sampler setting. Take one optimiser step so the saved
        # weights differ from a fresh initialisation.
        trained = _diffusion_processor(use_autoregressive=False)
        trained.set_sampler(ddim_steps=train_ddim_steps, eta=train_eta)
        x = torch.randn(2, 1, *_DIFFUSION_LATENT_CHW)
        y = torch.randn(2, 1, *_DIFFUSION_LATENT_CHW)
        optimizer = torch.optim.SGD(trained.parameters(), lr=0.1)
        loss = trained.rollout(x, y).loss
        assert loss is not None
        loss.backward()
        optimizer.step()

        checkpoint_file = tmp_path / "processor.pt"
        torch.save(trained.state_dict(), checkpoint_file)

        # Load into a processor with a different sampler setting. Strict loading
        # fails if the sampler setting added or removed any saved keys.
        restored = _diffusion_processor(use_autoregressive=False)
        restored.set_sampler(ddim_steps=infer_ddim_steps, eta=infer_eta)
        restored.load_state_dict(torch.load(checkpoint_file))

        torch.testing.assert_close(restored.state_dict(), trained.state_dict())
        expected_ddim_steps = (
            restored.timesteps if infer_ddim_steps is None else infer_ddim_steps
        )
        assert restored.ddim_steps == expected_ddim_steps
        assert restored.eta == infer_eta

        with torch.no_grad():
            result = restored.rollout(x)
        assert result.prediction.shape == (2, 1, *_DIFFUSION_LATENT_CHW)


class TestDDIMProcessor:
    @diffusion_rollout_cases
    @pytest.mark.parametrize(
        "test_ddim_steps", [2, 4], ids=["ddim_steps2", "ddim_steps_eq_timesteps"]
    )
    def test_inference_generates_every_channel(
        self,
        *,
        test_batch_size: int,
        test_n_forecast_steps: int,
        test_n_history_steps: int,
        test_use_autoregressive: bool,
        test_ddim_steps: int,
    ) -> None:
        processor = _diffusion_processor(
            n_forecast_steps=test_n_forecast_steps,
            n_history_steps=test_n_history_steps,
            use_autoregressive=test_use_autoregressive,
            timesteps=4,
            ddim_steps=test_ddim_steps,
            eta=0.0,
        )
        x = torch.randn(test_batch_size, test_n_history_steps, *_DIFFUSION_LATENT_CHW)
        with torch.no_grad():
            result = processor.rollout(x)

        assert isinstance(result, ProcessorOutput)
        assert result.loss is None
        assert result.prediction.shape == (
            test_batch_size,
            test_n_forecast_steps,
            *_DIFFUSION_LATENT_CHW,
        )
        _assert_every_channel_is_generated(result.prediction, x)

    @diffusion_rollout_cases
    def test_training_returns_loss_that_backprops(
        self,
        *,
        test_batch_size: int,
        test_n_forecast_steps: int,
        test_n_history_steps: int,
        test_use_autoregressive: bool,
    ) -> None:
        processor = _diffusion_processor(
            n_forecast_steps=test_n_forecast_steps,
            n_history_steps=test_n_history_steps,
            use_autoregressive=test_use_autoregressive,
            timesteps=4,
            ddim_steps=2,
            eta=0.0,
        )
        x = torch.randn(test_batch_size, test_n_history_steps, *_DIFFUSION_LATENT_CHW)
        y = torch.randn(test_batch_size, test_n_forecast_steps, *_DIFFUSION_LATENT_CHW)
        result = processor.rollout(x, y)

        assert isinstance(result, ProcessorOutput)
        # An autoregressive processor predicts only the first forecast step
        n_steps = 1 if test_use_autoregressive else test_n_forecast_steps
        assert result.prediction.shape == (
            test_batch_size,
            n_steps,
            *_DIFFUSION_LATENT_CHW,
        )
        assert result.loss is not None
        assert result.loss.ndim == 0

        result.loss.backward()
        assert any(
            p.grad is not None and p.grad.abs().sum() > 0
            for p in processor.model.parameters()
        )

    @diffusion_rollout_cases
    def test_eta_zero_sampling_is_deterministic(
        self,
        *,
        test_batch_size: int,
        test_n_forecast_steps: int,
        test_n_history_steps: int,
        test_use_autoregressive: bool,
    ) -> None:
        processor = _diffusion_processor(
            n_forecast_steps=test_n_forecast_steps,
            n_history_steps=test_n_history_steps,
            use_autoregressive=test_use_autoregressive,
            timesteps=4,
            ddim_steps=2,
            eta=0.0,
        )
        processor.eval()
        x = torch.randn(test_batch_size, test_n_history_steps, *_DIFFUSION_LATENT_CHW)
        with torch.no_grad():
            torch.manual_seed(0)
            a = processor.rollout(x).prediction
            torch.manual_seed(0)
            b = processor.rollout(x).prediction
        torch.testing.assert_close(a, b)

    @pytest.mark.parametrize(
        ("test_kwargs", "match"),
        [
            ({"ddim_steps": 5}, r"ddim_steps=\d+ must be in the range"),
            ({"ddim_steps": 0}, r"ddim_steps=\d+ must be in the range"),
            ({"eta": -0.1}, r"eta=.+ must be in the range"),
            ({"eta": 1.1}, r"eta=.+ must be in the range"),
            (
                {"prediction_loss_cutoff": 0.0},
                r"prediction_loss_cutoff=.+ must be in the range",
            ),
            (
                {"prediction_loss_cutoff": 1.1},
                r"prediction_loss_cutoff=.+ must be in the range",
            ),
        ],
        ids=[
            "ddim_steps-above-timesteps",
            "ddim_steps-zero",
            "eta-negative",
            "eta-above-one",
            "cutoff-zero",
            "cutoff-above-one",
        ],
    )
    def test_rejects_invalid_sampler_settings(
        self, test_kwargs: dict[str, Any], match: str
    ) -> None:
        with pytest.raises(ValueError, match=match):
            _diffusion_processor(**{"timesteps": 4, "ddim_steps": 2, **test_kwargs})

    def test_ddim_timestep_sequence_is_evenly_spaced(self) -> None:
        """The DDIM timestep subset must be evenly spaced from timesteps-1 down to 0."""
        processor = _diffusion_processor(timesteps=10, ddim_steps=5, eta=0.0)
        torch.testing.assert_close(
            processor._ddim_timesteps,
            torch.tensor([9, 6, 4, 2, 0], dtype=torch.long),
        )


class TestConvLSTMProcessor:
    @pytest.mark.parametrize(
        ("test_kwargs", "match"),
        [
            ({"hidden_channels": 0}, r"hidden_channels must be greater than 0."),
            ({"n_layers": 0}, r"n_layers must be greater than 0."),
            ({"dropout": -0.1}, r"dropout must be in the range \[0, 1\)."),
            ({"dropout": 1.0}, r"dropout must be in the range \[0, 1\)."),
            ({"kernel_size": 2}, r"kernel_size must be a positive odd integer."),
        ],
        ids=[
            "hidden_channels-zero",
            "n_layers-zero",
            "dropout-negative",
            "dropout-one",
            "kernel_size-even",
        ],
    )
    def test_rejects_invalid_hyperparameters(
        self, test_kwargs: dict[str, Any], match: str
    ) -> None:
        latent_space = DataSpace(name="latent", channels=2, shape=(4, 4))
        with pytest.raises(ValueError, match=match):
            ConvLSTMProcessor(
                data_space=latent_space,
                n_forecast_steps=2,
                n_history_steps=2,
                **test_kwargs,
            )

    @pytest.mark.parametrize("test_batch_size", [1, 2], ids=lambda b: f"batch{b}")
    @pytest.mark.parametrize(
        "test_n_forecast_steps", [1, 4], ids=lambda n: f"forecast{n}"
    )
    @pytest.mark.parametrize(
        "test_n_history_steps", [1, 3], ids=lambda n: f"history{n}"
    )
    @pytest.mark.parametrize("test_n_layers", [1, 2], ids=lambda n: f"layers{n}")
    def test_forward_shape(
        self,
        test_batch_size: int,
        test_n_forecast_steps: int,
        test_n_history_steps: int,
        test_n_layers: int,
    ) -> None:
        latent_space = DataSpace(name="latent", channels=4, shape=(8, 8))
        processor = ConvLSTMProcessor(
            data_space=latent_space,
            hidden_channels=6,
            n_forecast_steps=test_n_forecast_steps,
            n_history_steps=test_n_history_steps,
            n_layers=test_n_layers,
        )
        result = processor.rollout(
            torch.randn(
                test_batch_size,
                test_n_history_steps,
                latent_space.channels,
                *latent_space.shape,
            )
        )
        assert isinstance(result, ProcessorOutput)
        assert result.loss is None
        assert result.prediction.shape == (
            test_batch_size,
            test_n_forecast_steps,
            latent_space.channels,
            *latent_space.shape,
        )

    def test_backpropagates_through_history(self) -> None:
        latent_space = DataSpace(name="latent", channels=2, shape=(6, 6))
        processor = ConvLSTMProcessor(
            data_space=latent_space,
            hidden_channels=4,
            n_forecast_steps=2,
            n_history_steps=3,
            n_layers=2,
        )
        x = torch.randn(
            2, 3, latent_space.channels, *latent_space.shape, requires_grad=True
        )

        processor.rollout(x).prediction.square().mean().backward()

        assert x.grad is not None
        assert torch.isfinite(x.grad).all()
        bad_gradients = [
            name
            for name, parameter in processor.named_parameters()
            if parameter.grad is None or not torch.isfinite(parameter.grad).all()
        ]
        assert not bad_gradients

    def test_zero_residual_head_reduces_to_persistence(self) -> None:
        latent_space = DataSpace(name="latent", channels=2, shape=(5, 5))
        processor = ConvLSTMProcessor(
            data_space=latent_space,
            hidden_channels=4,
            n_forecast_steps=4,
            n_history_steps=3,
            n_layers=1,
            residual=True,
        )
        nn.init.zeros_(processor.output_projection.weight)
        assert processor.output_projection.bias is not None
        nn.init.zeros_(processor.output_projection.bias)
        x = torch.randn(1, 3, latent_space.channels, *latent_space.shape)

        prediction = processor.rollout(x).prediction

        torch.testing.assert_close(prediction, x[:, -1:].expand_as(prediction))


class TestRecomputeSteps:
    latent_space = DataSpace(name="latent", channels=2, shape=(32, 32))

    def _processor(self, name: str) -> BaseProcessor:
        torch.manual_seed(0)
        common: dict[str, Any] = {
            "data_space": self.latent_space,
            "n_forecast_steps": 5,
            "n_history_steps": 3,
        }
        if name == "convlstm":
            return ConvLSTMProcessor(
                dropout=0.2, hidden_channels=4, n_layers=2, **common
            )
        if name == "unet":
            return UNetProcessor(norm_type="groupnorm", start_out_channels=4, **common)
        return VitProcessor(
            depth=1,
            dropout=0.2,
            emb_dim=16,
            heads=4,
            mlp_dim=32,
            patch_size=4,
            **common,
        )

    def _saved_bytes_and_grads(
        self, name: str, *, recompute_steps: bool
    ) -> tuple[int, torch.Tensor, list[torch.Tensor | None]]:
        processor = self._processor(name)
        # EncodeProcessDecode sets this from its trade_compute_for_memory option
        processor.recompute_steps = recompute_steps
        x = torch.randn(1, 3, self.latent_space.channels, *self.latent_space.shape)
        saved_bytes = 0

        def pack(tensor: torch.Tensor) -> torch.Tensor:
            nonlocal saved_bytes
            saved_bytes += tensor.numel() * tensor.element_size()
            return tensor

        with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
            prediction = processor.rollout(x).prediction
        prediction.square().sum().backward()
        return saved_bytes, prediction, [p.grad for p in processor.parameters()]

    @pytest.mark.parametrize("test_name", ["convlstm", "unet", "vit"])
    def test_keeps_results_and_saves_memory(self, test_name: str) -> None:
        reference_bytes, reference, reference_grads = self._saved_bytes_and_grads(
            test_name, recompute_steps=False
        )
        recompute_bytes, result, grads = self._saved_bytes_and_grads(
            test_name, recompute_steps=True
        )

        torch.testing.assert_close(result, reference)
        for grad, reference_grad in zip(grads, reference_grads, strict=True):
            torch.testing.assert_close(grad, reference_grad)
        assert recompute_bytes < reference_bytes / 2


class RecordingMSELoss(nn.Module):
    """MSE loss that records the prediction and target it is called with."""

    def __init__(self) -> None:
        """Start with no recorded calls."""
        super().__init__()
        self.calls: list[tuple[torch.Tensor, torch.Tensor]] = []

    @override
    def forward(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        self.calls.append((prediction.detach(), target.detach()))
        return nn.functional.mse_loss(prediction, target)


class TestDiffusionFilledDays:
    @pytest.mark.parametrize(
        "test_use_autoregressive", [True, False], ids=["autoregressive", "direct"]
    )
    def test_training_leaves_filled_days_out_of_the_loss(
        self, *, test_use_autoregressive: bool
    ) -> None:
        """Filled days give no error in the loss, and the other days are unchanged."""
        batch_size, n_forecast_steps = 2, 2
        loss = RecordingMSELoss()
        processor = _diffusion_processor(
            n_forecast_steps=n_forecast_steps,
            use_autoregressive=test_use_autoregressive,
            loss=loss,
        )
        x = torch.randn(batch_size, 1, *_DIFFUSION_LATENT_CHW)
        y = torch.randn(batch_size, n_forecast_steps, *_DIFFUSION_LATENT_CHW)
        # Channels 0 and 1 are filled on the first step of sample 0 and on the second
        # step of sample 1
        has_data = torch.ones(
            batch_size, n_forecast_steps, _DIFFUSION_LATENT_CHW[0], dtype=torch.bool
        )
        has_data[0, 0, :2] = False
        has_data[1, 1, :2] = False

        result = processor.rollout(x, y, has_data=has_data)

        ((prediction, target),) = loss.calls
        # Autoregressive training only uses the first step
        keep = has_data[:, : prediction.shape[1]]
        assert torch.equal(prediction[~keep], target[~keep])
        assert not torch.isclose(prediction[keep], target[keep]).any()
        assert result.loss is not None
        assert torch.isfinite(result.loss)

    @pytest.mark.parametrize(
        "test_use_autoregressive", [True, False], ids=["autoregressive", "direct"]
    )
    def test_training_with_all_days_present_matches_no_mask(
        self, *, test_use_autoregressive: bool
    ) -> None:
        """A mask with data on every day gives the same loss as no mask."""
        processor = _diffusion_processor(
            n_forecast_steps=2, use_autoregressive=test_use_autoregressive
        )
        x = torch.randn(2, 1, *_DIFFUSION_LATENT_CHW)
        y = torch.randn(2, 2, *_DIFFUSION_LATENT_CHW)
        has_data = torch.ones(2, 2, _DIFFUSION_LATENT_CHW[0], dtype=torch.bool)

        torch.manual_seed(684)
        masked = processor.rollout(x, y, has_data=has_data).loss
        torch.manual_seed(684)
        unmasked = processor.rollout(x, y).loss

        assert masked is not None
        assert unmasked is not None
        torch.testing.assert_close(masked, unmasked)
