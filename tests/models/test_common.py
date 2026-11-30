import copy
from pathlib import Path

import numpy as np
import pytest
import torch

from cryocast.models.common import (
    ChannelAdaptor,
    ConvBlockUpsample,
    ConvLSTMCell,
    ConvNormActUpsample,
    Freezable,
    LiteMLA,
    Mask,
    NormalisedFold,
    ResBlock,
    ResidualDownsample,
    ResidualUpsample,
    RestrictRange,
    checkpointed_chunks,
)
from cryocast.models.common.gated_attention import GatedAttention, GatedAttentionBlock
from cryocast.types import RangeRestriction


class TestChannelAdaptor:
    def test_identity_when_equal(self) -> None:
        x = torch.randn(2, 5, 3, 3)
        assert torch.equal(ChannelAdaptor(5, 5)(x), x)

    def test_shrink_exact_multiple_averages_contiguous_groups(self) -> None:
        # channel c holds the constant value c; groups of 4 average to 1.5 and 5.5
        x = torch.arange(8, dtype=torch.float32).view(1, 8, 1, 1).expand(1, 8, 2, 2)
        y = ChannelAdaptor(8, 2)(x)
        assert y.shape == (1, 2, 2, 2)
        assert torch.allclose(y[:, 0], torch.full((1, 2, 2), 1.5))
        assert torch.allclose(y[:, 1], torch.full((1, 2, 2), 5.5))

    def test_grow_exact_multiple_duplicates_contiguous_groups(self) -> None:
        x = torch.tensor([10.0, 20.0]).view(1, 2, 1, 1).expand(1, 2, 2, 2)
        y = ChannelAdaptor(2, 8)(x)
        assert y.shape == (1, 8, 2, 2)
        assert torch.allclose(y[:, :4], torch.full((1, 4, 2, 2), 10.0))
        assert torch.allclose(y[:, 4:], torch.full((1, 4, 2, 2), 20.0))

    @pytest.mark.parametrize(
        ("in_channels", "out_channels"),
        [(7, 3), (3, 7), (5, 5)],
        ids=["shrink-7to3", "grow-3to7", "equal-5to5"],
    )
    def test_non_exact_ratio_produces_correct_shape(
        self, in_channels: int, out_channels: int
    ) -> None:
        # Non-divisible ratios (e.g. a multi-dataset combined latent) must not raise.
        x = torch.randn(2, in_channels, 4, 4)
        y = ChannelAdaptor(in_channels, out_channels)(x)
        assert y.shape == (2, out_channels, 4, 4)


class TestCheckpointedChunks:
    @pytest.mark.parametrize(
        "test_chunk_size", [1, 3, 10], ids=["chunk1", "chunk3", "chunk10"]
    )
    @pytest.mark.parametrize("test_grad", [True, False], ids=["grad", "no_grad"])
    def test_matches_unchunked(self, test_chunk_size: int, *, test_grad: bool) -> None:
        torch.manual_seed(0)
        module = torch.nn.Sequential(
            torch.nn.Conv2d(2, 4, kernel_size=3, padding=1),
            torch.nn.GroupNorm(2, 4),
            torch.nn.ReLU(),
            torch.nn.Conv2d(4, 3, kernel_size=3, padding=1),
        )
        frames = torch.randn(6, 2, 8, 8)

        def output_and_grads(
            chunk_size: int | None,
        ) -> tuple[torch.Tensor, list[torch.Tensor | None]]:
            module.zero_grad(set_to_none=True)
            with torch.set_grad_enabled(test_grad):
                output = checkpointed_chunks(module, frames, chunk_size)
            if not test_grad:
                return output, []
            output.square().sum().backward()
            return output, [p.grad for p in module.parameters()]

        expected, expected_grads = output_and_grads(None)
        result, result_grads = output_and_grads(test_chunk_size)

        torch.testing.assert_close(result, expected)
        # Checkpointed chunks add per-frame gradients in a different order
        for grad, expected_grad in zip(result_grads, expected_grads, strict=True):
            torch.testing.assert_close(grad, expected_grad, rtol=1e-4, atol=1e-4)


class TestConvBlockUpsample:
    @pytest.mark.parametrize("kernel_size", [2, 3, 4, 5], ids=lambda k: f"k{k}")
    @pytest.mark.parametrize("in_channels", [4, 16], ids=lambda c: f"in{c}")
    @pytest.mark.parametrize(
        ("height", "width"), [(8, 8), (12, 20)], ids=["8x8", "12x20"]
    )
    def test_output_shape(
        self, kernel_size: int, in_channels: int, height: int, width: int
    ) -> None:
        layer = ConvBlockUpsample(in_channels, kernel_size=kernel_size)
        x = torch.zeros(1, in_channels, height, width)
        y = layer(x)
        assert y.shape == (1, in_channels // 2, height * 2, width * 2)


class _FreezableBlock(Freezable):
    """Freezable module with a child module, to test that train() reaches children."""

    def __init__(self) -> None:
        super().__init__()
        self.linear = torch.nn.Linear(2, 2)
        self.dropout = torch.nn.Dropout(0.5)


class TestFreezable:
    def test_not_frozen_by_default(self) -> None:
        block = _FreezableBlock()
        assert not block.frozen
        assert all(p.requires_grad for p in block.parameters())
        block.eval()
        assert not any(m.training for m in block.modules())
        block.train()
        assert all(m.training for m in block.modules())

    def test_freeze_reaches_children(self) -> None:
        parent = _FreezableBlock()
        child = _FreezableBlock()
        parent.add_module("child", child)

        assert parent.freeze() is parent
        parent.train()

        assert parent.frozen
        assert child.frozen
        assert not any(p.requires_grad for p in parent.parameters())
        assert not any(m.training for m in parent.modules())

    def test_unfreeze_reaches_children(self) -> None:
        parent = _FreezableBlock()
        child = _FreezableBlock()
        parent.add_module("child", child)
        parent.freeze()

        assert parent.unfreeze() is parent
        parent.train()

        assert not parent.frozen
        assert not child.frozen
        assert all(p.requires_grad for p in parent.parameters())
        assert all(m.training for m in parent.modules())

    def test_frozen_child_stays_in_eval_mode_when_parent_trains(self) -> None:
        parent = torch.nn.ModuleDict(
            {"frozen": _FreezableBlock().freeze(), "trainable": _FreezableBlock()}
        )
        parent.eval()
        parent.train()
        assert parent.training
        assert not any(m.training for m in parent["frozen"].modules())
        assert all(m.training for m in parent["trainable"].modules())

    def test_frozen_survives_deepcopy(self) -> None:
        block = copy.deepcopy(_FreezableBlock().freeze())
        block.train()
        assert block.frozen
        assert not block.training


class TestConvLSTMCell:
    @pytest.mark.parametrize(
        ("test_in_channels", "test_hidden_channels", "test_kernel_size", "match"),
        [
            (0, 5, 3, r"in_channels must be greater than 0."),
            (3, 0, 3, r"hidden_channels must be greater than 0."),
            (3, 5, 0, r"kernel_size must be a positive odd integer."),
            (3, 5, 2, r"kernel_size must be a positive odd integer."),
        ],
        ids=[
            "in_channels-zero",
            "hidden_channels-zero",
            "kernel_size-zero",
            "kernel_size-even",
        ],
    )
    def test_rejects_invalid_hyperparameters(
        self,
        test_in_channels: int,
        test_hidden_channels: int,
        test_kernel_size: int,
        match: str,
    ) -> None:
        with pytest.raises(ValueError, match=match):
            ConvLSTMCell(
                in_channels=test_in_channels,
                hidden_channels=test_hidden_channels,
                kernel_size=test_kernel_size,
            )

    def test_preserves_spatial_shape_and_backpropagates(self) -> None:
        cell = ConvLSTMCell(in_channels=3, hidden_channels=5, kernel_size=3)
        x = torch.randn(2, 3, 8, 10, requires_grad=True)
        hidden = torch.zeros(2, 5, 8, 10)
        state = torch.zeros(2, 5, 8, 10)

        next_hidden, next_state = cell(x, (hidden, state))

        assert next_hidden.shape == (2, 5, 8, 10)
        assert next_state.shape == (2, 5, 8, 10)
        next_hidden.sum().backward()
        assert x.grad is not None
        assert torch.isfinite(x.grad).all()


class TestConvNormActUpsample:
    @pytest.mark.parametrize("kernel_size", [2, 3, 4, 5], ids=lambda k: f"k{k}")
    @pytest.mark.parametrize("in_channels", [4, 16], ids=lambda c: f"in{c}")
    @pytest.mark.parametrize("out_channels", [5, 13], ids=lambda c: f"out{c}")
    @pytest.mark.parametrize(
        ("height", "width"), [(8, 8), (12, 20)], ids=["8x8", "12x20"]
    )
    def test_output_shape(
        self,
        kernel_size: int,
        in_channels: int,
        out_channels: int,
        height: int,
        width: int,
    ) -> None:
        layer = ConvNormActUpsample(in_channels, out_channels, kernel_size=kernel_size)
        x = torch.zeros(1, in_channels, height, width)
        y = layer(x)
        assert y.shape == (1, out_channels, height * 2, width * 2)


class TestGatedAttention:
    @pytest.mark.parametrize("dilation", [0, -1], ids=["zero", "negative"])
    def test_dilation_below_one_raises(self, dilation: int) -> None:
        with pytest.raises(ValueError, match=r"dilation\(.*\) must be at least 1."):
            GatedAttention(channels=4, kernel_size=5, dilation=dilation)

    @pytest.mark.parametrize(
        ("kernel_size", "dilation"), [(1, 2), (2, 3)], ids=["k1-d2", "k2-d3"]
    )
    def test_kernel_size_below_dilation_raises(
        self, kernel_size: int, dilation: int
    ) -> None:
        with pytest.raises(
            ValueError, match=r"kernel_size \(.*\) must be >= dilation \(.*\)."
        ):
            GatedAttention(channels=4, kernel_size=kernel_size, dilation=dilation)


class TestGatedAttentionBlock:
    @pytest.mark.parametrize("value", [-0.1, 1.1], ids=["below_zero", "above_one"])
    @pytest.mark.parametrize(
        "kwarg", ["drop_path_prob", "mlp_drop_prob"], ids=lambda k: k
    )
    def test_probability_outside_unit_interval_raises(
        self, kwarg: str, value: float
    ) -> None:
        probabilities = {"drop_path_prob": 0.5, "mlp_drop_prob": 0.0, kwarg: value}
        with pytest.raises(
            ValueError, match=rf"{kwarg}\(.*\) must be between 0 and 1."
        ):
            GatedAttentionBlock(
                4,
                4,
                kernel_size=5,
                dilation=1,
                mlp_ratio=2.0,
                **probabilities,
            )


class TestLiteMLA:
    @pytest.mark.parametrize("autocast", [False, True], ids=["fp16", "autocast"])
    def test_fp16_attention_accumulates_without_overflow(
        self, *, autocast: bool
    ) -> None:
        attention = LiteMLA(channels=16, heads=1, scales=())
        # qkv 16x72x72 is 82944 > FP16 max (65504)
        qkv = torch.ones((1, 48, 72, 72), dtype=torch.float16)

        with torch.autocast("cpu", dtype=torch.float16, enabled=autocast):
            result = attention.relu_linear_attention(qkv)
        reference = attention.relu_linear_attention(qkv.float())

        assert result.dtype == torch.float16
        assert torch.isfinite(result).all()
        torch.testing.assert_close(result.float(), reference, rtol=1e-3, atol=1e-3)


class TestNormalisedFold:
    @pytest.mark.parametrize(
        "input_chw", [(4, 57, 67), (1, 60, 50)], ids=["4x57x67", "1x60x50"]
    )
    @pytest.mark.parametrize(
        "latent_hw", [(32, 32), (20, 10)], ids=["latent32x32", "latent20x10"]
    )
    def test_overlap_handling(
        self, input_chw: tuple[int, int, int], latent_hw: tuple[int, int]
    ) -> None:
        input_ones = torch.ones(1, *input_chw)
        input_hw = input_chw[1:]
        unfold = torch.nn.Unfold(
            kernel_size=latent_hw,
            stride=latent_hw,
            padding=latent_hw,
        )
        fold = NormalisedFold(
            output_size=input_hw,
            kernel_size=latent_hw,
            stride=latent_hw,
            padding=latent_hw,
        )
        output = fold(unfold(input_ones))
        assert torch.allclose(output, input_ones)


class TestMask:
    def test_none_returns_input_unchanged(self) -> None:
        mask = Mask(mask_type=None, output_shape=(2, 2))
        values = torch.randn(1, 1, 2, 2)

        assert torch.equal(mask(values), values)

    def test_loaded_mask_is_applied(self, tmp_path: Path) -> None:
        np.save(
            tmp_path / "land_mask.npy",
            np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
        )
        mask = Mask(mask_type="land", output_shape=(2, 2), mask_dir=tmp_path)
        values = torch.ones(1, 1, 2, 2)

        result = mask(values)

        expected = torch.tensor([[[[1.0, 0.0], [0.0, 1.0]]]])
        assert torch.equal(result, expected)


class TestResBlock:
    @pytest.mark.parametrize(
        "attention_heads", [None, 2], ids=["no_attention", "attention"]
    )
    def test_shape_and_gradient(self, attention_heads: int | None) -> None:
        channels = 8
        block = ResBlock(
            channels, attention_heads=attention_heads, kernel_size=3, padding=1
        )
        assert (block.attn is None) == (attention_heads is None)
        assert (block.attn_norm is None) == (attention_heads is None)
        x = torch.randn(2, channels, 6, 6, requires_grad=True)

        y = block(x)

        assert y.shape == x.shape
        y.sum().backward()
        assert x.grad is not None
        assert torch.isfinite(x.grad).all()
        assert not torch.equal(x.grad, torch.zeros_like(x.grad))
        bad_gradients = [
            name
            for name, param in block.named_parameters()
            if param.grad is None or not torch.isfinite(param.grad).all()
        ]
        assert not bad_gradients


class TestResidualResample:
    @pytest.mark.parametrize(
        ("block_cls", "in_channels", "out_channels", "in_size", "out_size"),
        [(ResidualDownsample, 4, 8, 8, 4), (ResidualUpsample, 8, 4, 4, 8)],
        ids=["downsample", "upsample"],
    )
    @pytest.mark.parametrize(
        "pixel_shuffle", [True, False], ids=["pixel_shuffle", "no_pixel_shuffle"]
    )
    def test_zeroed_parametric_leaves_only_the_shortcut(
        self,
        *,
        block_cls: type[ResidualDownsample | ResidualUpsample],
        in_channels: int,
        out_channels: int,
        in_size: int,
        out_size: int,
        pixel_shuffle: bool,
    ) -> None:
        block = block_cls(
            in_channels=in_channels,
            out_channels=out_channels,
            factor=2,
            pixel_shuffle=pixel_shuffle,
            kernel_size=1,
        )
        for p in block.parametric.parameters():
            p.data.zero_()

        x = torch.randn(2, in_channels, in_size, in_size)
        assert block.shortcut is not None
        y = block(x)
        assert torch.allclose(y, block.shortcut(x))
        assert y.shape == (2, out_channels, out_size, out_size)


class TestRestrictRange:
    def test_clamp_bounds_values(self) -> None:
        restrict = RestrictRange(RangeRestriction.CLAMP, min_val=0.0, max_val=1.0)
        values = torch.tensor([[[[-1.0, 0.25], [0.75, 2.0]]]])

        result = restrict(values)

        expected = torch.tensor([[[[0.0, 0.25], [0.75, 1.0]]]])
        assert torch.equal(result, expected)

    @pytest.mark.parametrize(
        "method",
        [RangeRestriction.SIGMOID, RangeRestriction.TANH],
        ids=["sigmoid", "tanh"],
    )
    def test_smooth_restrictions_stay_in_range(
        self, *, method: RangeRestriction
    ) -> None:
        restrict = RestrictRange(method, min_val=-2.0, max_val=3.0)
        values = torch.tensor([[[[-100.0, 0.0, 100.0]]]])

        result = restrict(values)

        assert torch.all(result >= -2.0)
        assert torch.all(result <= 3.0)
