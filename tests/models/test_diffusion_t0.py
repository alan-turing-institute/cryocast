"""Forward, velocity and reverse consistency at the first stored noise level."""

import pytest
import torch
from omegaconf import DictConfig
from typing_extensions import override

from cryocast.models import DDPM
from cryocast.models.diffusion import GaussianDiffusion
from cryocast.models.processors import DiffusionProcessor
from cryocast.types import BetaSchedule, DataSpace

parametrize_schedule = pytest.mark.parametrize(
    "schedule", list(BetaSchedule), ids=lambda s: s.value
)


def _steps_id(steps: int) -> str:
    return f"{steps}-steps"


def _observe_zero_corruption(
    diffusion: GaussianDiffusion, monkeypatch: pytest.MonkeyPatch
) -> list[torch.Tensor]:
    """Record real forward corruption while forcing the sampled training index to zero."""
    calls: list[torch.Tensor] = []
    original = diffusion.q_sample

    def zero_steps(
        low: int, high: int, size: tuple[int, ...], *, device: torch.device
    ) -> torch.Tensor:
        assert low == 0
        assert high == diffusion.timesteps
        return torch.zeros(size, dtype=torch.long, device=device)

    def check_forward(
        x_start: torch.Tensor, t: torch.Tensor, noise: torch.Tensor | None = None
    ) -> torch.Tensor:
        assert noise is not None
        assert torch.equal(t, torch.zeros_like(t))
        result = original(x_start, t, noise)
        expected = (
            diffusion.sqrt_alphas_cumprod[0] * x_start
            + diffusion.sqrt_one_minus_alphas_cumprod[0] * noise
        )
        torch.testing.assert_close(result, expected, rtol=0, atol=0)
        assert not torch.equal(result, x_start)
        calls.append(result.detach())
        return result

    monkeypatch.setattr(torch, "randint", zero_steps)
    monkeypatch.setattr(diffusion, "q_sample", check_forward)
    return calls


def _assert_finite_nonzero_gradients(module: torch.nn.Module) -> None:
    grads = [p.grad for p in module.parameters() if p.grad is not None]
    assert grads
    assert all(torch.isfinite(grad).all() for grad in grads)
    assert any(grad.abs().sum() > 0 for grad in grads)


class _OracleVelocity(torch.nn.Module):
    """Return the exact velocity for a known clean field, recording each input."""

    def __init__(self, diffusion: GaussianDiffusion, clean: torch.Tensor) -> None:
        super().__init__()
        self.diffusion = diffusion
        self.clean = clean
        self.visited: list[tuple[int, torch.Tensor]] = []

    @override
    def forward(
        self, y: torch.Tensor, t: torch.Tensor, cond: torch.Tensor
    ) -> torch.Tensor:
        del cond
        self.visited.append((int(t[0]), y.clone()))
        a = self.diffusion.sqrt_alphas_cumprod[t].view(-1, 1, 1, 1)
        b = self.diffusion.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1, 1)
        noise = (y - a * self.clean) / b
        return a * noise - b * self.clean


class TestGaussianDiffusionAtZero:
    @parametrize_schedule
    @pytest.mark.parametrize("steps", [1, 2, 4, 150, 1000], ids=_steps_id)
    @pytest.mark.parametrize(
        "dtype", [torch.float32, torch.float64], ids=["float32", "float64"]
    )
    def test_forward_velocity_rotation_and_inverse(
        self, schedule: BetaSchedule, steps: int, dtype: torch.dtype
    ) -> None:
        """Use the same scheduled rotation at zero as at every other timestep."""
        diffusion = GaussianDiffusion(timesteps=steps, beta_schedule=schedule)
        generator = torch.Generator().manual_seed(585)
        clean = torch.randn(2, 3, 4, 4, generator=generator, dtype=dtype)
        noise = torch.randn(clean.shape, generator=generator, dtype=dtype)
        t = torch.zeros(2, dtype=torch.long)
        a = diffusion.sqrt_alphas_cumprod[0]
        b = diffusion.sqrt_one_minus_alphas_cumprod[0]

        noisy = diffusion.q_sample(clean, t, noise)
        velocity = diffusion.calculate_v(clean, noise, t)

        torch.testing.assert_close(noisy, a * clean + b * noise, rtol=0, atol=0)
        torch.testing.assert_close(velocity, a * noise - b * clean, rtol=0, atol=0)
        torch.testing.assert_close(
            a * noisy - b * velocity, clean, rtol=2e-6, atol=2e-6
        )
        torch.testing.assert_close(
            b * noisy + a * velocity, noise, rtol=2e-6, atol=2e-6
        )
        torch.testing.assert_close(
            noisy.square() + velocity.square(),
            clean.square() + noise.square(),
            rtol=2e-6,
            atol=2e-6,
        )
        assert not torch.equal(noisy, clean)

    @parametrize_schedule
    @pytest.mark.parametrize(
        "shape",
        [(3, 5), (3, 2, 4, 4), (3, 2, 1, 4, 4)],
        ids=["NC", "NCHW", "NTCHW"],
    )
    def test_zero_and_nonzero_timesteps_share_broadcasting(
        self, schedule: BetaSchedule, shape: tuple[int, ...]
    ) -> None:
        """Mixed batches use per-example coefficients without crossing sample axes."""
        diffusion = GaussianDiffusion(timesteps=4, beta_schedule=schedule)
        generator = torch.Generator().manual_seed(585)
        clean = torch.randn(shape, generator=generator)
        noise = torch.randn(shape, generator=generator)
        t = torch.tensor([0, 1, 3])
        per_example = (-1,) + (1,) * (len(shape) - 1)
        a = diffusion.sqrt_alphas_cumprod[t].view(per_example)
        b = diffusion.sqrt_one_minus_alphas_cumprod[t].view(per_example)

        noisy = diffusion.q_sample(clean, t, noise)

        torch.testing.assert_close(noisy, a * clean + b * noise, rtol=0, atol=0)

    @parametrize_schedule
    @pytest.mark.parametrize("steps", [1, 4, 150], ids=_steps_id)
    def test_gradients_match_the_scheduled_rotation(
        self, schedule: BetaSchedule, steps: int
    ) -> None:
        """The first forward step retains gradients through both signal and noise."""
        diffusion = GaussianDiffusion(timesteps=steps, beta_schedule=schedule)
        clean = torch.ones(2, 1, 4, 4, dtype=torch.float64, requires_grad=True)
        noise = torch.full_like(clean, 0.5, requires_grad=True)
        t = torch.zeros(2, dtype=torch.long)
        a = diffusion.sqrt_alphas_cumprod[0]
        b = diffusion.sqrt_one_minus_alphas_cumprod[0]

        noisy = diffusion.q_sample(clean, t, noise)
        velocity = diffusion.calculate_v(clean, noise, t)
        q_clean, q_noise = torch.autograd.grad(noisy.sum(), (clean, noise))
        v_clean, v_noise = torch.autograd.grad(velocity.sum(), (clean, noise))

        for actual, coefficient in (
            (q_clean, a),
            (q_noise, b),
            (v_clean, -b),
            (v_noise, a),
        ):
            torch.testing.assert_close(
                actual, torch.full_like(actual, float(coefficient)), rtol=0, atol=0
            )

    @parametrize_schedule
    def test_omitted_noise_is_sampled_at_zero(self, schedule: BetaSchedule) -> None:
        """Implicit noise and explicit noise have identical values and RNG consumption."""
        diffusion = GaussianDiffusion(timesteps=4, beta_schedule=schedule)
        clean = torch.ones(2, 1, 4, 4)
        t = torch.tensor([0, 3])
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(585)
            noise = torch.randn_like(clean)
            expected = diffusion.q_sample(clean, t, noise)
            state = torch.random.get_rng_state()
            torch.manual_seed(585)
            actual = diffusion.q_sample(clean, t)
            assert torch.equal(torch.random.get_rng_state(), state)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert not torch.equal(actual[0], clean[0])

    @parametrize_schedule
    @pytest.mark.parametrize("steps", [1, 2, 4, 150, 1000], ids=_steps_id)
    def test_exact_velocity_reverses_to_clean_without_fresh_noise(
        self, schedule: BetaSchedule, steps: int
    ) -> None:
        """The final reverse step recovers the clean field with scheduled precision."""
        diffusion = GaussianDiffusion(timesteps=steps, beta_schedule=schedule)
        clean = torch.tensor([[[[0.25, -0.5], [0.75, -1.0]]]])
        noise = torch.tensor([[[[1.0, 0.5], [-0.5, -1.0]]]])
        t = torch.zeros(1, dtype=torch.long)
        noisy = diffusion.q_sample(clean, t, noise)
        velocity = diffusion.calculate_v(clean, noise, t)

        first = diffusion.p_sample(noisy, t, velocity)
        second = diffusion.p_sample(noisy, t, velocity)

        assert torch.equal(first, second)
        torch.testing.assert_close(
            first, diffusion.posterior_mean_coef1[0] * clean, rtol=2e-6, atol=2e-6
        )
        # Float32 posterior coefficients can round slightly away from one
        torch.testing.assert_close(first, clean, rtol=5e-4, atol=1e-6)

    @parametrize_schedule
    @pytest.mark.parametrize("steps", [4, 150, 1000], ids=_steps_id)
    def test_forward_and_velocity_invert_at_every_timestep(
        self, schedule: BetaSchedule, steps: int
    ) -> None:
        """Every training timestep, including zero, can recover both clean and noise."""
        diffusion = GaussianDiffusion(timesteps=steps, beta_schedule=schedule)
        generator = torch.Generator().manual_seed(585)
        clean = torch.randn(steps, 1, 2, 2, generator=generator, dtype=torch.float64)
        noise = torch.randn(clean.shape, generator=generator, dtype=torch.float64)
        t = torch.arange(steps)
        a = diffusion.sqrt_alphas_cumprod[t].view(-1, 1, 1, 1).double()
        b = diffusion.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1, 1).double()

        noisy = diffusion.q_sample(clean, t, noise)
        velocity = diffusion.calculate_v(clean, noise, t)

        torch.testing.assert_close(a * noisy - b * velocity, clean)
        torch.testing.assert_close(b * noisy + a * velocity, noise)


class TestDiffusionProcessorAtZero:
    @parametrize_schedule
    @pytest.mark.parametrize("steps", [1, 4], ids=_steps_id)
    @pytest.mark.parametrize(
        "autoregressive", [False, True], ids=["parallel", "autoregressive"]
    )
    def test_trains_at_t0_and_samples_both_samplers(
        self,
        schedule: BetaSchedule,
        steps: int,
        monkeypatch: pytest.MonkeyPatch,
        *,
        autoregressive: bool,
    ) -> None:
        """Exercise corrected training, real UNet gradients and DDPM/DDIM inference."""
        processor = DiffusionProcessor(
            data_space=DataSpace(name="combined", channels=2, shape=(16, 16)),
            n_history_steps=1,
            n_forecast_steps=2,
            timesteps=steps,
            beta_schedule=schedule.value,
            start_out_channels=4,
            dropout_rate=0.0,
            use_autoregressive=autoregressive,
            loss=torch.nn.MSELoss(),
        )
        calls = _observe_zero_corruption(processor.diffusion, monkeypatch)
        inputs = torch.randn(2, 1, 2, 16, 16)

        trained = processor.rollout(inputs, torch.randn(2, 2, 2, 16, 16))

        assert len(calls) == 1
        assert trained.loss is not None
        assert torch.isfinite(trained.loss)
        trained.loss.backward()
        _assert_finite_nonzero_gradients(processor)
        processor.eval()
        # Sample with DDPM, then with deterministic DDIM
        for ddim_steps, eta in ((None, 1.0), (1, 0.0)):
            processor.set_sampler(ddim_steps=ddim_steps, eta=eta)
            with torch.no_grad():
                output = processor.rollout(inputs).prediction
            assert output.shape == (2, 2, 2, 16, 16)
            assert torch.isfinite(output).all()

    @parametrize_schedule
    @pytest.mark.parametrize(
        ("steps", "ddim_steps"),
        [(4, 4), (4, 2), (150, 10)],
        ids=["4-of-4", "2-of-4", "10-of-150"],
    )
    def test_deterministic_ddim_follows_the_forward_process(
        self,
        schedule: BetaSchedule,
        steps: int,
        ddim_steps: int,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """With exact velocities, each DDIM step lands on q_sample, including t=0."""
        processor = DiffusionProcessor(
            data_space=DataSpace(name="combined", channels=1, shape=(8, 8)),
            n_history_steps=1,
            n_forecast_steps=1,
            timesteps=steps,
            beta_schedule=schedule.value,
            start_out_channels=4,
            dropout_rate=0.0,
            loss=torch.nn.MSELoss(),
        )
        processor.set_sampler(ddim_steps=ddim_steps, eta=0.0)
        generator = torch.Generator().manual_seed(585)
        clean = torch.rand(2, 1, 8, 8, generator=generator)
        noise = torch.randn(clean.shape, generator=generator)
        oracle = _OracleVelocity(processor.diffusion, clean)
        monkeypatch.setattr(processor, "model", oracle)
        start = processor.diffusion.q_sample(
            clean, torch.full((2,), steps - 1, dtype=torch.long), noise
        )

        with torch.no_grad():
            output = processor._run_ddim_reverse_diffusion(
                start, torch.zeros(2, 1, 8, 8)
            )

        assert oracle.visited[-1][0] == 0
        for t, y in oracle.visited:
            expected = processor.diffusion.q_sample(
                clean, torch.full((2,), t, dtype=torch.long), noise
            )
            torch.testing.assert_close(y, expected, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(output, clean, rtol=1e-4, atol=1e-4)


class TestDDPMAtZero:
    @pytest.mark.parametrize("steps", [1, 4], ids=_steps_id)
    @pytest.mark.parametrize(
        "autoregressive", [False, True], ids=["parallel", "autoregressive"]
    )
    def test_training_uses_corrected_t0(
        self, steps: int, monkeypatch: pytest.MonkeyPatch, *, autoregressive: bool
    ) -> None:
        """The standalone DDPM reaches the same real forward process at timestep zero."""
        model = DDPM(
            name="t0-test",
            hemisphere="north",
            input_spaces=[
                {"channels": 1, "name": "sic", "shape": (16, 16)},
                {"channels": 1, "name": "era5", "shape": (8, 8)},
            ],
            output_space={"channels": 1, "name": "sic", "shape": (16, 16)},
            n_history_steps=1,
            n_forecast_steps=2,
            loss=DictConfig({"_target_": "torch.nn.MSELoss"}),
            metrics=[],
            optimizer={},
            scheduler={},
            lr_scheduler={},
            start_out_channels=4,
            dropout_rate=0.0,
            timesteps=steps,
            use_autoregressive=autoregressive,
            target_variable_indices=[0],
        )
        calls = _observe_zero_corruption(model.diffusion, monkeypatch)

        result = model.training_step(
            {
                "sic": torch.randn(2, 1, 1, 16, 16),
                "era5": torch.randn(2, 1, 1, 8, 8),
                "target": torch.randn(2, 2, 1, 16, 16),
            },
            0,
        )

        assert len(calls) == 1
        assert torch.isfinite(result.loss)
        result.loss.backward()
        _assert_finite_nonzero_gradients(model)
