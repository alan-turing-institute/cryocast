"""Tests for physical-space rollout and residual (tendency) prediction.

Background — the two defects these options exist to fix, both in the historical
"latent" rollout path and both measured as real failures on 2026-07-29:

1. NO IDENTITY PATH. With the absolute parameterisation, reproducing the input
   requires pushing it through a downsampling CNN, a patch-embedding ViT and an
   upsampling CNN, so persistence is not representable. Measured on the toy: the
   model scores active-cell MAE 0.093 at lead 1 where copying the input scores
   0.034. An additive finaliser skip connection during a physical rollout makes
   delta=0 exactly persistence.

2. UNCONSTRAINED LATENT FEEDBACK. `BaseProcessor.rollout` appends the processor's
   own output latent to its own input window, never re-encodes it, and never
   constrains it to the encoders' output distribution; in a multi-input model most
   of those fed-back channels are never supervised at all. The measured symptom is
   a near-fixed-point map whose forecast stops evolving with lead.
   `rollout_space="physical"` closes the loop in observation space.

The properties tested here, in order of importance:

* OFF is the default and byte-identical to the pre-feature model.
* A zero-output residual network reproduces persistence EXACTLY at every lead.
* The physical rollout genuinely advances the state (successive leads differ, and
  each lead's field depends on the previous prediction).
* No future information can enter through either option.
"""

from pathlib import Path
from typing import Any, ClassVar, cast

import numpy as np
import pytest
import torch
from omegaconf import DictConfig

from cryocast.models import EncodeProcessDecode
from cryocast.types import SkipAnchorType

TARGET_GROUP = "sic-ssmis"
SEED = 1234
# Residual (tendency) finaliser: unbounded output plus an additive skip connection.
# _build_model copies this into a fresh payload, so sharing it between tests is safe.
ADDITIVE_SKIP_FINALISER: dict[str, Any] = {
    "restrict_range": "none",
    "skip_connection": {"method": "additive"},
}
# A small ViT: unlike NullProcessor it reads the whole history window.
VIT_PROCESSOR: dict[str, Any] = {
    "_target_": "cryocast.models.processors.VitProcessor",
    "patch_size": 4,
    "emb_dim": 32,
    "depth": 1,
    "heads": 2,
    "mlp_dim": 32,
    "dropout": 0.0,
}


def _build_model(
    *,
    rollout_space: str | None = None,
    skip_anchor: str | None = None,
    relaxation_tau: float | None = None,
    trade_compute_for_memory: bool = False,
    encoder_extra: dict[str, Any] | None = None,
    decoder_extra: dict[str, Any] | None = None,
    finaliser: dict[str, Any] | None = None,
    processor: dict[str, Any] | None = None,
    grid: int = 32,
    latent: int = 16,
    n_forecast_steps: int = 4,
    n_history_steps: int = 3,
    input_channels: int = 1,
    output_channels: int = 1,
    extra_inputs: list[DictConfig] | None = None,
    target_variable_indices: list[int] | None = None,
    seed: int = SEED,
    target_is_input: bool = True,
    mask_dir: str | None = None,
) -> EncodeProcessDecode:
    input_name = TARGET_GROUP if target_is_input else "not_the_target"
    input_spaces = [
        DictConfig(
            {"channels": input_channels, "name": input_name, "shape": (grid, grid)}
        ),
        *(extra_inputs or []),
    ]
    encoders = DictConfig(
        {
            "latent_space": (latent, latent),
            **{
                space["name"]: {
                    "_target_": "cryocast.models.encoders.CNNEncoder",
                    "n_layers": 1,
                    **(encoder_extra or {}),
                }
                for space in input_spaces
            },
        }
    )
    decoder_payload: dict[str, Any] = {
        "_target_": "cryocast.models.decoders.CNNDecoder",
        "n_layers": 1,
    }
    decoder_payload.update(decoder_extra or {})
    decoder = DictConfig(decoder_payload)
    # Omit rollout_space when unset so the tests exercise the model's own default.
    rollout_kwargs: dict[str, Any] = (
        {} if rollout_space is None else {"rollout_space": rollout_space}
    )
    torch.manual_seed(seed)
    return EncodeProcessDecode(
        name="cnn-null-cnn",
        encoders=encoders,
        processor=DictConfig(
            processor or {"_target_": "cryocast.models.processors.NullProcessor"}
        ),
        decoder=decoder,
        finaliser=DictConfig(dict(finaliser or {})),
        hemisphere="north",
        input_spaces=input_spaces,
        n_forecast_steps=n_forecast_steps,
        n_history_steps=n_history_steps,
        output_space=DictConfig(
            {"channels": output_channels, "name": TARGET_GROUP, "shape": (grid, grid)}
        ),
        optimizer=DictConfig({}),
        scheduler=DictConfig({}),
        lr_scheduler=DictConfig({}),
        **rollout_kwargs,
        mask_dir=mask_dir,
        skip_anchor=skip_anchor,
        relaxation_tau=relaxation_tau,
        trade_compute_for_memory=trade_compute_for_memory,
        loss=DictConfig({"_target_": "torch.nn.HuberLoss", "delta": 0.5}),
        # Required since #396: the per-forecast-day metrics BaseModel builds. Two
        # cheap ones, matching the `cfg_metrics` fixture used by main's own tests.
        metrics=[
            {
                "name": "accuracy",
                "_target_": "cryocast.metrics.IceNetAccuracyPerForecastDay",
            },
            {"name": "mae", "_target_": "cryocast.metrics.MAEPerForecastDay"},
        ],
        # Required since #405: which variable(s) of the target INPUT group are the
        # prediction target. output_space is single-channel throughout these tests,
        # so [0] satisfies the channel-count check; the feedback-channel tests pass
        # their own index so the two stay consistent.
        target_variable_indices=[0]
        if target_variable_indices is None
        else target_variable_indices,
    )


def _inputs(
    model: EncodeProcessDecode,
    *,
    batch_size: int = 2,
    seed: int = 7,
) -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    return {
        space.name: torch.rand(
            batch_size,
            model.n_history_steps,
            space.channels,
            *space.shape,
            generator=generator,
        )
        for space in model.input_spaces
    }


def _climatology(
    model: EncodeProcessDecode, value: float, *, batch_size: int = 2
) -> torch.Tensor:
    """A constant climatology with shape (batch, n_forecast_steps, C_out, H, W)."""
    return torch.full(
        (
            batch_size,
            model.n_forecast_steps,
            model.output_space.channels,
            *model.output_space.shape,
        ),
        value,
    )


def _final_conv(model: EncodeProcessDecode) -> torch.nn.Conv2d:
    """The decoder's final convolution, with the cast mypy needs for indexing."""
    last = cast("torch.nn.Sequential", model.decoder.model)[-1]
    assert isinstance(last, torch.nn.Conv2d)
    return last


def _zero_decoder_output(model: EncodeProcessDecode) -> None:
    """Force the decoder to emit exactly zero, so the residual is zero everywhere."""
    last = _final_conv(model)
    with torch.no_grad():
        last.weight.zero_()
        if last.bias is not None:
            last.bias.zero_()


class TestDefaultsOff:
    """Neither option may change anything unless explicitly switched on."""

    def test_off_is_identical_to_absent(self) -> None:
        absent = _build_model()
        assert absent.rollout_strategy.space == "latent"
        explicit = _build_model(rollout_space="latent")
        inputs = _inputs(absent)
        absent.eval()
        explicit.eval()
        with torch.no_grad():
            assert torch.equal(absent(inputs), explicit(dict(inputs)))

    def test_state_dicts_match(self) -> None:
        """The options add no parameters, so checkpoints stay interchangeable."""
        latent = _build_model()
        physical = _build_model(
            rollout_space="physical",
            finaliser=ADDITIVE_SKIP_FINALISER,
        )
        assert set(latent.state_dict()) == set(physical.state_dict())
        assert sum(p.numel() for p in latent.parameters()) == sum(
            p.numel() for p in physical.parameters()
        )


class TestResidualIsExactlyPersistence:
    """The property that makes persistence reachable: zero tendency = persistence."""

    def test_zero_tendency_reproduces_persistence_at_every_lead(self) -> None:
        model = _build_model(
            rollout_space="physical",
            finaliser=ADDITIVE_SKIP_FINALISER,
        )
        _zero_decoder_output(model)
        inputs = _inputs(model)
        persistence = inputs[TARGET_GROUP][:, -1]  # newest observed frame
        model.eval()
        with torch.no_grad():
            prediction = model(inputs)
        assert prediction.shape[1] == model.n_forecast_steps
        for lead in range(model.n_forecast_steps):
            assert torch.equal(prediction[:, lead], persistence), (
                f"lead {lead + 1} is not exactly persistence"
            )

    def test_absolute_parameterisation_cannot_do_this(self) -> None:
        """Contrast: with a zeroed decoder the absolute path emits zeros, not the input.

        This is the failure in one line — the historical path's cheapest output is an
        empty field, and reproducing the input is a whole learning problem.
        """
        model = _build_model(rollout_space="physical")
        _zero_decoder_output(model)
        inputs = _inputs(model)
        model.eval()
        with torch.no_grad():
            prediction = model(inputs)
        assert torch.count_nonzero(prediction) == 0
        assert not torch.equal(prediction[:, 0], inputs[TARGET_GROUP][:, -1])

    def test_residual_output_is_bounded(self) -> None:
        model = _build_model(
            rollout_space="physical",
            finaliser=ADDITIVE_SKIP_FINALISER,
        )
        # a large positive bias would drive the sum far above 1 without the clamp
        bias = _final_conv(model).bias
        assert bias is not None
        with torch.no_grad():
            bias.fill_(5.0)
        model.eval()
        with torch.no_grad():
            prediction = model(_inputs(model))
        assert float(prediction.min()) >= 0.0
        assert float(prediction.max()) <= 1.0


def _small_tendency(model: EncodeProcessDecode, scale: float = 1e-3) -> None:
    """Give the zeroed tendency head a small non-zero weight.

    This is the regime a trained residual model lives in: a small signed correction on
    top of the previous state, well away from the [0, 1] clamp. At random init the
    tendency is large enough to saturate the clamp everywhere, which is precisely why
    the decoder's `zero_init_output` option exists.
    """
    generator = torch.Generator().manual_seed(99)
    final = _final_conv(model)
    with torch.no_grad():
        final.weight.copy_(torch.randn(final.weight.shape, generator=generator) * scale)
        if final.bias is not None:
            final.bias.zero_()


class TestPhysicalRolloutAdvancesTheState:
    def test_successive_leads_differ(self) -> None:
        """A non-zero tendency must produce a moving trajectory, not one field."""
        model = _build_model(
            rollout_space="physical",
            finaliser=ADDITIVE_SKIP_FINALISER,
            processor=VIT_PROCESSOR,
        )
        _small_tendency(model)
        model.eval()
        with torch.no_grad():
            prediction = model(_inputs(model))
        assert float(prediction.max()) < 1.0, "clamp saturated; not a valid test regime"
        for lead in range(1, model.n_forecast_steps):
            assert not torch.equal(prediction[:, lead], prediction[:, lead - 1])

    def test_later_leads_depend_on_the_previous_prediction(self) -> None:
        """Lead k+1 must be a function of the lead-k prediction, not of stale history.

        Two windows differing only in their OLDEST frame must give different final
        fields: the difference can only reach lead n by travelling through the
        intermediate predictions. Needs a processor that actually reads the whole
        window (NullProcessor does not), hence the ViT.
        """
        model = _build_model(
            rollout_space="physical",
            finaliser=ADDITIVE_SKIP_FINALISER,
            processor=VIT_PROCESSOR,
        )
        _small_tendency(model)
        model.eval()
        first = _inputs(model, seed=11)
        second = {key: value.clone() for key, value in first.items()}
        second[TARGET_GROUP][:, 0] = 0.0  # change only the OLDEST history frame
        with torch.no_grad():
            out_first = model(first)
            out_second = model(second)
        assert not torch.equal(out_first[:, -1], out_second[:, -1])

    def test_non_target_groups_are_held_at_last_observation(self) -> None:
        """An extra input group must be held at its newest observed frame.

        Only the newest era5 frame may reach the forecast: changing an older frame
        must leave it unchanged, while changing the newest must not. Needs a
        processor that reads the whole window (NullProcessor does not), hence the ViT.
        """
        extra = DictConfig({"channels": 2, "name": "era5", "shape": (32, 32)})
        model = _build_model(
            rollout_space="physical",
            finaliser=ADDITIVE_SKIP_FINALISER,
            processor=VIT_PROCESSOR,
            extra_inputs=[extra],
        )
        _small_tendency(model)
        model.eval()
        inputs = _inputs(model)
        older_changed = {key: value.clone() for key, value in inputs.items()}
        older_changed["era5"][:, :-1] = 0.0
        newest_changed = {key: value.clone() for key, value in inputs.items()}
        newest_changed["era5"][:, -1] = 0.0
        with torch.no_grad():
            baseline = model(inputs)
            assert torch.equal(model(older_changed), baseline)
            assert not torch.equal(model(newest_changed), baseline)

    @pytest.mark.parametrize(
        "target_variable_indices",
        [[1], [0, 2]],
        ids=["single-middle-channel", "non-contiguous-channels"],
    )
    def test_feedback_writes_only_the_target_variables(
        self, target_variable_indices: list[int]
    ) -> None:
        """A multi-channel target group: the prediction is fed back into its targets only.

        Target variables need not be neighbours: channels 0 and 2 of a 3-channel group
        behave exactly like the single channel 1.
        """
        model = _build_model(
            rollout_space="physical",
            finaliser=ADDITIVE_SKIP_FINALISER,
            input_channels=3,
            output_channels=len(target_variable_indices),
            target_variable_indices=target_variable_indices,
        )
        _zero_decoder_output(model)
        inputs = _inputs(model)
        model.eval()
        with torch.no_grad():
            prediction = model(inputs)
        # zero tendency anchored on the target channels => persistence of those
        # channels at every lead
        expected = inputs[TARGET_GROUP][:, -1, target_variable_indices]
        for lead in range(model.n_forecast_steps):
            assert torch.equal(prediction[:, lead], expected)


class TestNoFutureLeak:
    """forward() may only read the input groups and the climatology.

    The input groups hold the frames up to the forecast origin. The climatology comes
    from the training periods only, and is read only if relaxation is on. The "target"
    and "future_<input>" keys hold the future frames, and must never be read.
    """

    @pytest.mark.parametrize(
        "relaxation_tau",
        [None, 2.0],
        ids=["no-relaxation", "relaxation"],
    )
    def test_target_key_is_never_read(self, relaxation_tau: float | None) -> None:
        model = _build_model(
            rollout_space="physical",
            relaxation_tau=relaxation_tau,
            finaliser=ADDITIVE_SKIP_FINALISER,
        )
        model.eval()
        inputs = {**_inputs(model), "climatology": _climatology(model, 0.5)}
        with_truth = dict(inputs)
        with_truth["target"] = torch.ones(2, model.n_forecast_steps, 1, 32, 32)
        with torch.no_grad():
            assert torch.equal(model(inputs), model(with_truth))

    @pytest.mark.parametrize(
        ("rollout_space", "finaliser"),
        [("latent", None), ("physical", ADDITIVE_SKIP_FINALISER)],
        ids=["latent", "physical"],
    )
    def test_future_inputs_are_not_read(
        self, rollout_space: str, finaliser: dict[str, Any] | None
    ) -> None:
        """The future_<input> keys are ground truth for latent losses, never forward().

        Every input group gets a forecast-step entry, filled with two different values
        and none of them may change the forecast. Needs a processor that reads the whole
        window.
        """
        extra = DictConfig({"channels": 2, "name": "era5", "shape": (32, 32)})
        model = _build_model(
            rollout_space=rollout_space,
            finaliser=finaliser,
            processor=VIT_PROCESSOR,
            extra_inputs=[extra],
        )
        model.eval()
        inputs = _inputs(model)

        def with_future(fill: float) -> dict[str, torch.Tensor]:
            future = {
                f"future_{space.name}": torch.full(
                    (2, model.n_forecast_steps, space.channels, *space.shape), fill
                )
                for space in model.input_spaces
            }
            return {**inputs, **future}

        with torch.no_grad():
            baseline = model(inputs)
            assert torch.equal(model(with_future(0.0)), baseline)
            assert torch.equal(model(with_future(1.0)), baseline)

    @pytest.mark.parametrize(
        ("relaxation_tau", "reads_climatology"),
        [(None, False), (2.0, True)],
        ids=["no-relaxation", "relaxation"],
    )
    @pytest.mark.parametrize("rollout_space", ["latent", "physical"])
    def test_climatology_is_read_only_with_relaxation(
        self,
        rollout_space: str,
        relaxation_tau: float | None,
        reads_climatology: bool,  # noqa: FBT001
    ) -> None:
        model = _build_model(
            rollout_space=rollout_space,
            skip_anchor="previous",
            relaxation_tau=relaxation_tau,
            finaliser=ADDITIVE_SKIP_FINALISER,
        )
        _zero_decoder_output(model)
        model.eval()
        inputs = _inputs(model)
        with torch.no_grad():
            low = model({**inputs, "climatology": _climatology(model, 0.0)})
            high = model({**inputs, "climatology": _climatology(model, 1.0)})
        assert (not torch.equal(low, high)) is reads_climatology


class TestConfigValidation:
    def test_latent_relaxation_requires_skip_connection(self) -> None:
        """Without a skip connection, latent relaxation does not carry over steps."""
        with pytest.raises(ValueError, match="requires a finaliser skip connection"):
            _build_model(
                rollout_space="latent",
                skip_anchor="previous",
                relaxation_tau=30.0,
            )

    def test_physical_relaxation_accepts_no_skip_connection(self) -> None:
        """A physical rollout re-encodes each relaxed step, so no skip is needed."""
        model = _build_model(rollout_space="physical", relaxation_tau=30.0)
        assert model.finaliser.relaxation is not None

    def test_physical_rollout_requires_target_as_input(self) -> None:
        with pytest.raises(ValueError, match="to also be a model input"):
            _build_model(rollout_space="physical", target_is_input=False)

    def test_physical_rollout_rejects_latent_loss_processor(self) -> None:
        with pytest.raises(ValueError, match="computes its loss in latent space"):
            _build_model(
                rollout_space="physical",
                processor={
                    "_target_": "cryocast.models.processors.NullProcessor",
                    "computes_loss_in_latent_space": True,
                },
            )

    def test_physical_rollout_rejects_processor_without_forward(self) -> None:
        """A processor that only overrides rollout cannot predict one step."""
        model = _build_model(
            rollout_space="physical",
            processor={
                "_target_": "cryocast.models.processors.GSTAProcessor",
                "hid_channels": 8,
                "n_blocks": 2,
            },
        )
        with pytest.raises(
            ValueError,
            match="GSTAProcessor does not implement an autoregressive forward",
        ):
            model(_inputs(model))

    def test_residual_accepts_a_bounded_decoder(self) -> None:
        """A bounded output works for a residual (additive-skip) physical model.

        With an additive skip connection the Finaliser bounds SIGNED values
        symmetrically, so the tendency is never squashed into [0, 1]: a negative
        tendency must lower the forecast below persistence.
        """
        model = _build_model(
            rollout_space="physical",
            finaliser={**ADDITIVE_SKIP_FINALISER, "restrict_range": "clamp"},
        )
        # Force a constant tendency of -0.1 everywhere
        _zero_decoder_output(model)
        final = _final_conv(model)
        assert final.bias is not None
        with torch.no_grad():
            final.bias.fill_(-0.1)
        inputs = _inputs(model)
        model.eval()
        with torch.no_grad():
            prediction = model(inputs)
        persistence = inputs[TARGET_GROUP][:, -1]
        expected = (persistence - 0.1).clamp(0.0, 1.0)
        assert torch.allclose(prediction[:, 0], expected)
        assert float(prediction.min()) >= 0.0
        assert float(prediction.max()) <= 1.0


class TestAnchorSemantics:
    """Static and moving anchors are one mechanism differing only in the anchor frame.

    The static and the moving anchor use the same additive skip connection. Only the
    frame given as the anchor is different. `skip_anchor` selects it. If it is unset,
    each rollout space uses its default anchor.

    Each case drives the decoder to emit a CONSTANT tendency c, which makes the two
    anchor choices analytically separable:
        static anchor  ->  output_k = clamp(observation + c)      (same for every lead)
        moving anchor  ->  output_k = clamp(output_{k-1} + c)     (accumulates with k)
    """

    @staticmethod
    def _constant_tendency(model: EncodeProcessDecode, value: float) -> None:
        """Make the decoder emit `value` everywhere, whatever its input."""
        final = _final_conv(model)
        with torch.no_grad():
            final.weight.zero_()
            assert final.bias is not None, "decoder's final conv needs a bias"
            final.bias.fill_(value)

    @pytest.mark.parametrize(
        ("rollout_space", "skip_anchor", "accumulates"),
        [
            pytest.param("physical", None, True, id="physical-default-accumulates"),
            pytest.param(
                "physical", "previous", True, id="physical-previous-accumulates"
            ),
            pytest.param("latent", None, False, id="latent-default-is-static"),
            pytest.param("latent", "initial", False, id="latent-initial-is-static"),
            pytest.param("latent", "previous", True, id="latent-previous-accumulates"),
        ],
    )
    def test_anchor_accumulation(
        self,
        rollout_space: str,
        skip_anchor: str | None,
        accumulates: bool,  # noqa: FBT001
    ) -> None:
        """Moving vs static anchor under a constant tendency.

        With a moving anchor each lead corrects the PREVIOUS lead, so the tendency
        accumulates. With a static anchor EVERY lead is anchored on the newest
        observation, so it does not.
        """
        model = _build_model(
            rollout_space=rollout_space,
            skip_anchor=skip_anchor,
            finaliser=ADDITIVE_SKIP_FINALISER,
        )
        step = 0.05
        self._constant_tendency(model, step)
        model.eval()
        inputs = _inputs(model, seed=5)
        with torch.no_grad():
            prediction = model(inputs)

        anchor = inputs[TARGET_GROUP][:, -1]
        for lead in range(model.n_forecast_steps):
            expected = (anchor + step).clamp(0.0, 1.0)
            assert torch.allclose(prediction[:, lead], expected)
            if accumulates:
                anchor = expected

    @pytest.mark.parametrize(
        ("rollout_space", "expected"),
        [("latent", SkipAnchorType.INITIAL), ("physical", SkipAnchorType.PREVIOUS)],
        ids=["latent", "physical"],
    )
    def test_default_resolves_per_rollout_space(
        self, rollout_space: str, expected: SkipAnchorType
    ) -> None:
        model = _build_model(
            rollout_space=rollout_space, finaliser=ADDITIVE_SKIP_FINALISER
        )
        assert model.rollout_strategy.anchor is expected
        # The unresolved value is saved, so that the default can follow the rollout
        # space when the checkpoint is loaded
        assert model.hparams["skip_anchor"] is None


class TestTrainEvalParity:
    """training_step must score the SAME architecture that validation scores.

    Main's #422 overrode ``training_step`` in ``EncodeProcessDecode`` with an
    inlined LATENT path that never calls ``forward()``, while
    ``BaseModel.validation_step``/``test_step`` call ``self(batch)``. Without the
    ``rollout_space`` branch in ``training_step``, a physical-rollout model would
    TRAIN on the latent rollout and be VALIDATED on the physical one - two
    different architectures, with no error raised. These tests pin the routing.
    """

    @staticmethod
    def _batch(model: EncodeProcessDecode) -> dict[str, torch.Tensor]:
        batch = _inputs(model, seed=11)
        generator = torch.Generator().manual_seed(13)
        batch["target"] = torch.rand(
            2,
            model.n_forecast_steps,
            model.output_space.channels,
            *model.output_space.shape,
            generator=generator,
        )
        return batch

    def test_training_step_matches_forward_physical(self) -> None:
        """Both the prediction and the loss come from the physical forward pass."""
        model = _build_model(
            rollout_space="physical",
            finaliser=ADDITIVE_SKIP_FINALISER,
        )
        _small_tendency(model)
        model.eval()  # kill dropout so the two passes are deterministic
        batch = self._batch(model)
        with torch.no_grad():
            out = model.training_step(dict(batch), 0)
            expected = model(dict(batch))
            expected_loss = model.loss(expected, batch["target"])
        assert torch.allclose(out.prediction, expected)
        assert torch.allclose(out.loss, expected_loss)

    def test_latent_path_is_unchanged_by_the_routing(self) -> None:
        """The default (latent) model still takes main's training_step path."""
        model = _build_model(rollout_space="latent")
        model.eval()
        batch = self._batch(model)
        with torch.no_grad():
            out = model.training_step(dict(batch), 0)
            expected = model(dict(batch))
        assert torch.allclose(out.prediction, expected)


class TestDecoderZeroInitOutput:
    """`zero_init_output` lives on the decoder (review: PR #410, C3)."""

    def test_zero_init_output_makes_residual_exactly_persistence(self) -> None:
        model = _build_model(
            rollout_space="physical",
            decoder_extra={"zero_init_output": True},
            finaliser=ADDITIVE_SKIP_FINALISER,
        )
        inputs = _inputs(model)
        persistence = inputs[TARGET_GROUP][:, -1]
        model.eval()
        with torch.no_grad():
            prediction = model(inputs)
        for lead in range(model.n_forecast_steps):
            assert torch.equal(prediction[:, lead], persistence)

    def test_default_is_off(self) -> None:
        model = _build_model(
            rollout_space="physical",
            finaliser=ADDITIVE_SKIP_FINALISER,
        )
        final = _final_conv(model)
        assert final.weight.abs().max() > 0


class TestClimatologyRelaxation:
    """Relaxation pulls each forecast step towards climatology, in both rollouts.

    With a zero tendency and a constant climatology c, each step loses a fixed fraction
    of its anomaly, so the forecast is damped anomaly persistence:
        output_k = c + (1 - rate)^k * (observation - c),  k = 1..n_forecast_steps
    """

    @staticmethod
    def _model(
        rollout_space: str,
        relaxation_tau: float | None,
        *,
        zero_tendency: bool = True,
        **kwargs: Any,
    ) -> EncodeProcessDecode:
        kwargs.setdefault("finaliser", ADDITIVE_SKIP_FINALISER)
        model = _build_model(
            rollout_space=rollout_space,
            skip_anchor="previous",
            relaxation_tau=relaxation_tau,
            **kwargs,
        )
        if zero_tendency:
            _zero_decoder_output(model)
        return model

    def test_off_by_default(self) -> None:
        model = _build_model()
        assert model.rollout_strategy.relaxation_tau is None
        assert model.finaliser.relaxation is None

    @pytest.mark.parametrize("rollout_space", ["latent", "physical"])
    def test_zero_tendency_is_damped_anomaly_persistence(
        self, rollout_space: str
    ) -> None:
        model = self._model(rollout_space, 2.0)
        assert model.finaliser.relaxation is not None
        model.eval()
        inputs = _inputs(model)
        climatology = 0.3
        observation = inputs[TARGET_GROUP][:, -1]
        with torch.no_grad():
            prediction = model(
                {**inputs, "climatology": _climatology(model, climatology)}
            )
        for lead in range(model.n_forecast_steps):
            decay = (1.0 - model.finaliser.relaxation.rate) ** (lead + 1)
            expected = climatology + decay * (observation - climatology)
            assert torch.allclose(prediction[:, lead], expected, atol=1e-6), (
                f"lead {lead + 1} is not damped anomaly persistence"
            )

    @pytest.mark.parametrize("rollout_space", ["latent", "physical"])
    def test_masked_cells_stay_at_zero(
        self, tmp_path: Path, rollout_space: str
    ) -> None:
        """Masked cells stay at 0 even if the climatology there is not 0."""
        mask = np.ones((32, 32), dtype=np.uint8)
        mask[0, :] = 0
        for mask_type in ("active", "land"):
            np.save(tmp_path / f"{mask_type}_mask.npy", mask)
        model = self._model(
            rollout_space,
            1.0,
            finaliser={**ADDITIVE_SKIP_FINALISER, "mask_type": "active"},
            mask_dir=str(tmp_path),
        )
        model.eval()
        inputs = _inputs(model)
        with torch.no_grad():
            prediction = model({**inputs, "climatology": _climatology(model, 1.0)})
        assert torch.count_nonzero(prediction[..., 0, :]) == 0
        assert torch.count_nonzero(prediction[..., 1:, :]) > 0

    @pytest.mark.parametrize("rollout_space", ["latent", "physical"])
    def test_output_stays_in_range(self, rollout_space: str) -> None:
        model = self._model(
            rollout_space, 1.0, zero_tendency=False, processor=VIT_PROCESSOR
        )
        model.eval()
        inputs = _inputs(model)
        with torch.no_grad():
            prediction = model({**inputs, "climatology": _climatology(model, 1.0)})
        assert float(prediction.min()) >= 0.0
        assert float(prediction.max()) <= 1.0

    def test_missing_climatology_raises(self) -> None:
        model = self._model("physical", 2.0)
        model.eval()
        with (
            torch.no_grad(),
            pytest.raises(ValueError, match="no 'climatology' entry"),
        ):
            model(_inputs(model))

    @pytest.mark.parametrize("training", [True, False], ids=["train", "eval"])
    def test_relaxes_in_train_and_eval(self, training: bool) -> None:  # noqa: FBT001
        model = self._model("physical", 2.0)
        model.train(training)
        inputs = _inputs(model)
        persistence = inputs[TARGET_GROUP][:, -1:].expand(
            -1, model.n_forecast_steps, -1, -1, -1
        )
        with torch.no_grad():
            prediction = model({**inputs, "climatology": _climatology(model, 0.0)})
        assert not torch.equal(prediction, persistence)


class TestTradeComputeForMemory:
    """`trade_compute_for_memory` checkpoints each physical step without changing results."""

    GROUPNORM: ClassVar[dict[str, Any]] = {"norm_type": "groupnorm"}

    def _saved_bytes_and_grads(
        self, *, trade_compute_for_memory: bool, relaxation_tau: float | None
    ) -> tuple[int, torch.Tensor, list[torch.Tensor | None]]:
        model = _build_model(
            rollout_space="physical",
            relaxation_tau=relaxation_tau,
            trade_compute_for_memory=trade_compute_for_memory,
            encoder_extra=self.GROUPNORM,
            decoder_extra=self.GROUPNORM,
            finaliser=ADDITIVE_SKIP_FINALISER,
            # Dropout checks that the recomputed step uses the same random state
            processor={**VIT_PROCESSOR, "dropout": 0.2},
        )
        model.train()
        inputs = {**_inputs(model), "climatology": _climatology(model, 0.5)}
        saved_bytes = 0

        def pack(tensor: torch.Tensor) -> torch.Tensor:
            nonlocal saved_bytes
            saved_bytes += tensor.numel() * tensor.element_size()
            return tensor

        torch.manual_seed(0)
        with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
            prediction = model(inputs)
        prediction.square().sum().backward()
        return saved_bytes, prediction, [p.grad for p in model.parameters()]

    @pytest.mark.parametrize("relaxation_tau", [None, 2.0], ids=["plain", "relaxed"])
    def test_keeps_results_and_saves_memory(self, relaxation_tau: float | None) -> None:
        reference_bytes, reference, reference_grads = self._saved_bytes_and_grads(
            trade_compute_for_memory=False, relaxation_tau=relaxation_tau
        )
        recompute_bytes, result, grads = self._saved_bytes_and_grads(
            trade_compute_for_memory=True, relaxation_tau=relaxation_tau
        )

        torch.testing.assert_close(result, reference)
        assert any(grad is not None for grad in grads)
        for grad, reference_grad in zip(grads, reference_grads, strict=True):
            torch.testing.assert_close(grad, reference_grad)
        assert recompute_bytes < reference_bytes / 2

    @pytest.mark.parametrize(
        ("trade_compute_for_memory", "encoder_extra", "decoder_extra", "option"),
        [
            (False, {"encode_chunk_size": 2}, GROUPNORM, "encode_chunk_size"),
            (False, GROUPNORM, {"decode_chunk_size": 2}, "decode_chunk_size"),
            (True, None, GROUPNORM, "trade_compute_for_memory"),
            (True, GROUPNORM, None, "trade_compute_for_memory"),
        ],
        ids=["encode_chunk", "decode_chunk", "physical-encoder", "physical-decoder"],
    )
    def test_rejects_batchnorm(
        self,
        encoder_extra: dict[str, Any] | None,
        decoder_extra: dict[str, Any] | None,
        option: str,
        *,
        trade_compute_for_memory: bool,
    ) -> None:
        # The options are checked when the model is created, not in the first
        # rollout, so that a bad configuration fails before training starts.
        with pytest.raises(ValueError, match=f"{option} cannot be used with batch"):
            _build_model(
                rollout_space="physical",
                trade_compute_for_memory=trade_compute_for_memory,
                encoder_extra=encoder_extra,
                decoder_extra=decoder_extra,
            )

    def test_latent_rollout_recomputes_processor_steps(self) -> None:
        # Only the processor runs again, so batch normalisation in the encoders and
        # decoder (the CNNEncoder and CNNDecoder default) is allowed.
        model = _build_model(
            rollout_space="latent",
            trade_compute_for_memory=True,
            processor=VIT_PROCESSOR,
        )
        assert model.processor.recompute_steps

    @pytest.mark.parametrize(
        ("processor", "match"),
        [
            (
                {
                    "_target_": "cryocast.models.processors.UNetProcessor",
                    "norm_type": "batchnorm",
                    "start_out_channels": 4,
                },
                "trade_compute_for_memory cannot be used with batch",
            ),
            (
                {
                    "_target_": "cryocast.models.processors.GSTAProcessor",
                    "hid_channels": 8,
                    "n_blocks": 2,
                },
                "GSTAProcessor does not support",
            ),
        ],
        ids=["batchnorm", "no-per-step-loop"],
    )
    def test_latent_rollout_rejects_processor(
        self, processor: dict[str, Any], match: str
    ) -> None:
        with pytest.raises(ValueError, match=match):
            _build_model(
                rollout_space="latent",
                trade_compute_for_memory=True,
                processor=processor,
            )
