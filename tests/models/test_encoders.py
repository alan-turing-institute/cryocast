import re
from contextlib import AbstractContextManager, nullcontext

import pytest
import torch

from cryocast.models.encoders import (
    BaseEncoder,
    CNNEncoder,
    DeepCompressionEncoder,
    NaiveLinearEncoder,
    PiecewiseEncoder,
)
from cryocast.types import DataSpace


class TestEncoders:
    @pytest.mark.parametrize("test_batch_size", [1, 2], ids=["batch1", "batch2"])
    @pytest.mark.parametrize(
        "test_encoder_cls",
        [CNNEncoder, NaiveLinearEncoder, PiecewiseEncoder],
        ids=["CNNEncoder", "NaiveLinearEncoder", "PiecewiseEncoder"],
    )
    @pytest.mark.parametrize(
        "test_input_chw",
        [(4, 64, 64), (1, 20, 200)],
        ids=["input4x64x64", "input1x20x200"],
    )
    @pytest.mark.parametrize(
        "test_latent_hw", [(32, 32), (40, 73)], ids=["latent32x32", "latent40x73"]
    )
    @pytest.mark.parametrize(
        "test_n_history_steps", [1, 5], ids=["history1", "history5"]
    )
    def test_forward_shape(
        self,
        test_batch_size: int,
        test_encoder_cls: type[CNNEncoder | NaiveLinearEncoder | PiecewiseEncoder],
        test_input_chw: tuple[int, int, int],
        test_latent_hw: tuple[int, int],
        test_n_history_steps: int,
    ) -> None:
        input_space = DataSpace(
            name="input", channels=test_input_chw[0], shape=test_input_chw[1:]
        )
        encoder: BaseEncoder = test_encoder_cls(
            data_space_in=input_space,
            latent_space=test_latent_hw,
        )
        encoder.verify_output_channels()
        result: torch.Tensor = encoder.rollout(
            torch.randn(
                test_batch_size,
                test_n_history_steps,
                input_space.channels,
                *input_space.shape,
            )
        )
        assert result.shape == (
            test_batch_size,
            test_n_history_steps,
            encoder.data_space_out.channels,
            *test_latent_hw,
        )


class TestDeepCompressionEncoder:
    @pytest.mark.parametrize(
        "pixel_shuffle", [True, False], ids=["pixel_shuffle", "no_pixel_shuffle"]
    )
    @pytest.mark.parametrize(
        ("patch_size", "stride", "hid_channels"),
        [
            (1, 2, (4, 8, 16)),
            (2, 2, (4, 8, 16)),
            (1, 3, (4, 8)),
            (2, 1, (4,)),
        ],
        ids=[
            "patch1-stride2-hid4x8x16",
            "patch2-stride2-hid4x8x16",
            "patch1-stride3-hid4x8",
            "patch2-stride1-hid4",
        ],
    )
    @pytest.mark.parametrize(
        "latent_hw",
        [(4, 4), (2, 6), (5, 3)],
        ids=["latent4x4", "latent2x6", "latent5x3"],
    )
    def test_forward_shape(
        self,
        *,
        pixel_shuffle: bool,
        patch_size: int,
        stride: int,
        hid_channels: tuple[int, ...],
        latent_hw: tuple[int, int],
    ) -> None:
        hid_blocks = [1] * len(hid_channels)
        spatial_factor = patch_size * stride ** (len(hid_channels) - 1)
        input_space = DataSpace(
            name="input",
            channels=3,
            shape=(spatial_factor * latent_hw[0], spatial_factor * latent_hw[1]),
        )

        encoder = DeepCompressionEncoder(
            data_space_in=input_space,
            latent_space=latent_hw,
            hid_channels=hid_channels,
            hid_blocks=hid_blocks,
            patch_size=patch_size,
            pixel_shuffle=pixel_shuffle,
            stride=stride,
        )
        encoder.verify_output_channels()
        result = encoder.rollout(torch.randn(2, 3, *input_space.chw))
        assert result.shape == (2, 3, encoder.data_space_out.channels, *latent_hw)

    def test_shape_mismatch_raises(self) -> None:
        stride = 2
        hid_channels = [4, 8, 16]
        hid_blocks = [1, 1, 1]
        spatial_factor = stride ** (len(hid_channels) - 1)
        latent_hw = (4, 4)
        input_space = DataSpace(
            name="input",
            channels=3,
            shape=(
                spatial_factor * latent_hw[0],
                spatial_factor * (latent_hw[1] + 1),
            ),
        )
        with pytest.raises(ValueError, match="will encode inputs of shape"):
            DeepCompressionEncoder(
                data_space_in=input_space,
                latent_space=latent_hw,
                hid_channels=hid_channels,
                hid_blocks=hid_blocks,
                stride=stride,
            )


class TestPiecewiseEncoder:
    @pytest.mark.parametrize(
        "test_input_chw",
        [(4, 64, 64), (1, 20, 200)],
        ids=["input4x64x64", "input1x20x200"],
    )
    @pytest.mark.parametrize(
        "test_latent_hw", [(32, 32), (40, 73)], ids=["latent32x32", "latent40x73"]
    )
    def test_ones_are_encoded_to_zero_or_one(
        self,
        test_input_chw: tuple[int, int, int],
        test_latent_hw: tuple[int, int],
    ) -> None:
        input_space = DataSpace(
            name="input", channels=test_input_chw[0], shape=test_input_chw[1:]
        )
        encoder = PiecewiseEncoder(
            conv_subblocks_initial=0,
            conv_subblocks_final=0,
            data_space_in=input_space,
            latent_space=test_latent_hw,
        )

        latent_ntchw = encoder.rollout(torch.ones((1, 1, *input_space.chw)))

        # The output holds only 0s and 1s, with some of each
        assert torch.all(torch.isin(latent_ntchw, torch.tensor([0, 1])))
        assert torch.count_nonzero(1 - latent_ntchw) > 0
        assert torch.count_nonzero(latent_ntchw) > 0

    @pytest.mark.parametrize(
        ("patch_shape", "expected_patches"),
        [
            ((2, 2), [(1, 2, 6, 7), (2, 3, 7, 8), (7, 8, 12, 13)]),
            (
                (3, 3),
                [(1, 2, 3, 6, 7, 8, 11, 12, 13), (7, 8, 9, 12, 13, 14, 17, 18, 19)],
            ),
        ],
        ids=["patch2x2", "patch3x3"],
    )
    def test_patches_are_extracted(
        self,
        patch_shape: tuple[int, int],
        expected_patches: list[tuple[int, ...]],
    ) -> None:
        # The input is a 5x5 grid of the values 1 to 25
        input_ntchw = torch.arange(1, 26, dtype=torch.float).reshape(1, 1, 1, 5, 5)
        encoder = PiecewiseEncoder(
            conv_subblocks_initial=0,
            conv_subblocks_final=0,
            data_space_in=DataSpace(name="input", channels=1, shape=(5, 5)),
            latent_space=patch_shape,
        )
        # Each latent channel is one p x p patch of the input
        latent_patches = encoder.rollout(input_ntchw)[0, 0]
        for expected_values in expected_patches:
            expected_patch = torch.tensor(expected_values, dtype=torch.float).reshape(
                patch_shape
            )
            assert any(
                torch.allclose(expected_patch, patch) for patch in latent_patches
            )


class TestVerifyOutputChannels:
    def _make_encoder(
        self,
        *,
        declared_channels: int,
        actual_channels: int,
        name: str = "input",
    ) -> NaiveLinearEncoder:
        input_space = DataSpace(name=name, channels=actual_channels, shape=(8, 8))
        encoder = NaiveLinearEncoder(data_space_in=input_space, latent_space=(4, 4))
        # Override the declared output channels to simulate a mismatch with reality
        encoder.data_space_out = DataSpace(
            channels=declared_channels,
            name=encoder.data_space_out.name,
            shape=encoder.data_space_out.shape,
        )
        return encoder

    def test_raises_with_channel_counts_and_encoder_name(self) -> None:
        encoder = self._make_encoder(
            declared_channels=5, actual_channels=3, name="my-dataset"
        )
        with pytest.raises(
            ValueError,
            match=re.escape(
                "NaiveLinearEncoder ('my-dataset') declared 5 output channel(s) but "
                "forward() actually produced 3"
            ),
        ):
            encoder.verify_output_channels()

    @pytest.mark.parametrize(
        "initial_training_mode", [True, False], ids=["train", "eval"]
    )
    @pytest.mark.parametrize(
        ("actual_channels", "expectation"),
        [
            (5, nullcontext()),
            (3, pytest.raises(ValueError, match="declared 5")),
        ],
        ids=["passes", "raises"],
    )
    def test_restores_training_mode(
        self,
        *,
        initial_training_mode: bool,
        actual_channels: int,
        expectation: AbstractContextManager[object],
    ) -> None:
        encoder = self._make_encoder(
            declared_channels=5, actual_channels=actual_channels
        )
        encoder.train(initial_training_mode)
        with expectation:
            encoder.verify_output_channels()
        assert encoder.training is initial_training_mode

    @staticmethod
    def _running_stats(
        batch_norm: torch.nn.BatchNorm2d,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert batch_norm.running_mean is not None
        assert batch_norm.running_var is not None
        return batch_norm.running_mean.clone(), batch_norm.running_var.clone()

    def test_does_not_mutate_batchnorm_running_stats(self) -> None:
        # verify_output_channels feeds a zero probe through the encoder; it must not
        # leak that probe into BatchNorm running statistics used by real training.
        input_space = DataSpace(name="input", channels=3, shape=(8, 8))
        encoder = NaiveLinearEncoder(data_space_in=input_space, latent_space=(4, 4))
        batch_norm = next(
            module
            for module in encoder.modules()
            if isinstance(module, torch.nn.BatchNorm2d)
        )
        running_mean_before, running_var_before = self._running_stats(batch_norm)

        encoder.verify_output_channels()

        running_mean_after, running_var_after = self._running_stats(batch_norm)
        assert torch.equal(running_mean_after, running_mean_before)
        assert torch.equal(running_var_after, running_var_before)


class TestEncoderCheckpointing:
    input_space = DataSpace(name="input", channels=2, shape=(16, 16))

    def _encoder(self, encode_chunk_size: int | None) -> CNNEncoder:
        torch.manual_seed(0)
        return CNNEncoder(
            encode_chunk_size=encode_chunk_size,
            data_space_in=self.input_space,
            latent_space=(8, 8),
            n_layers=1,
            norm_type="groupnorm",
        )

    @pytest.mark.parametrize(
        ("test_chunk_size", "expected_frames_per_call"),
        [(None, [6]), (4, [4, 2])],
        ids=["unchunked", "chunk4"],
    )
    def test_rollout_uses_chunk_size(
        self, test_chunk_size: int | None, expected_frames_per_call: list[int]
    ) -> None:
        # The chunking itself is tested in tests/models/test_common.py
        module = self._encoder(test_chunk_size)
        frames_per_call: list[int] = []
        module.register_forward_hook(
            lambda _module, args, _output: frames_per_call.append(args[0].shape[0])
        )
        x = torch.randn(2, 3, self.input_space.channels, *self.input_space.shape)

        with torch.no_grad():
            module.rollout(x)
        assert frames_per_call == expected_frames_per_call

    def test_non_positive_chunk_size_raises(self) -> None:
        with pytest.raises(ValueError, match="encode_chunk_size must be positive"):
            self._encoder(0)
