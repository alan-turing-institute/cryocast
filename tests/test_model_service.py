import logging
import os
import sys
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, ClassVar, cast
from unittest.mock import MagicMock, call

import pytest
import torch
from omegaconf import DictConfig, OmegaConf

from cryocast.model_service import ModelService
from cryocast.model_service.checkpoints import CheckpointFile
from cryocast.model_service.model_fitter import ModelFitter
from cryocast.models import BaseModel, EncodeProcessDecode
from cryocast.models.multistage import TrainingStage, extract_stages
from cryocast.types import DataSpace

if TYPE_CHECKING:
    from cryocast.models.multistage import DecoderStage, EncoderStage, ProcessorStage

EXTRACT_STAGES = "cryocast.model_service.model_service.extract_stages"
MAE_METRIC_CFG = {"name": "mae", "_target_": "cryocast.metrics.MAEPerForecastDay"}


class FakeCommonDataModule:
    def __init__(self, config: DictConfig) -> None:
        """Mock CommonDataModule."""
        self.config = config
        self.datasets = {"input": SimpleNamespace(variable_names=["mock_var"])}
        self.hemisphere = "north"
        self.input_spaces = [DataSpace(5, "input", (20, 20))]
        self.latitudes = {"input": [0.0] * 400}
        self.longitudes = {"input": [0.0] * 400}
        self.mask_directory = Path("nonexistent")
        self.n_forecast_steps = 2
        self.n_history_steps = 3
        self.output_space = DataSpace(1, "output", (10, 10))
        self.target_variable_indices = [0]
        self.target_variables = ["mock_var"]


class FakeModel:
    ignored_hparams: ClassVar[frozenset[str]] = frozenset()
    metrics: list[dict[str, Any]] | None = None
    # Matches the data described by FakeCommonDataModule
    input_spaces: ClassVar[list[DataSpace]] = [DataSpace(5, "input", (20, 20))]
    n_forecast_steps = 2
    n_history_steps = 3
    output_space = DataSpace(1, "output", (10, 10))

    @classmethod
    def load_from_checkpoint(
        cls,
        checkpoint_file: str | Path,
        *,
        mask_dir: str | None = None,
        latitudes_fn: Callable[[], dict[str, list[float]]] | None = None,
        longitudes_fn: Callable[[], dict[str, list[float]]] | None = None,
        map_location: str | None = None,
        metrics: list[dict[str, Any]] | None = None,
        weights_only: bool = False,
    ) -> "FakeModel":
        del (
            mask_dir,
            checkpoint_file,
            latitudes_fn,
            longitudes_fn,
            map_location,
            weights_only,
        )
        model = cls()
        model.metrics = metrics
        return model


_CNN_ENCODER = {
    "_target_": "cryocast.models.encoders.CNNEncoder",
    "n_layers": 1,
    "n_subblocks": 1,
    "activation": "LeakyReLU",
}


def _build_multistage_service(mask_dir: Path) -> ModelService:
    """Build a ModelService around a real latent-diffusion model.

    The default CNNEncoder carries BatchNorm buffers, so the input encoder is stateful.
    """
    space = DataSpace(1, "sic", (16, 16))
    decoder = {"_target_": "cryocast.models.decoders.NaiveLinearDecoder"}
    processor = {
        "_target_": "cryocast.models.processors.DiffusionProcessor",
        "timesteps": 2,
        "start_out_channels": 8,
        "time_embed_dim": 256,
        "normalization": "none",
        "dropout_rate": 0.0,
        "loss": {"_target_": "torch.nn.MSELoss"},
    }
    service = ModelService.__new__(ModelService)
    service.config_ = OmegaConf.create(
        {
            "loss": {"_target_": "torch.nn.MSELoss"},
            "model": {"decoder": decoder},
            "reporting": {"metrics": []},
            "train": {
                "lr_scheduler": {},
                "optimizer": {"_target_": "torch.optim.Adam", "lr": 1e-3},
                "scheduler": {},
            },
        }
    )
    service.data_module_ = cast(
        "Any",
        SimpleNamespace(
            datasets={"sic": SimpleNamespace(variable_names=["sic"])},
            hemisphere="north",
            input_spaces=[space],
            latitudes={},
            longitudes={},
            mask_directory=mask_dir,
            n_forecast_steps=2,
            n_history_steps=2,
            output_space=space,
            target_variable_indices=[0],
            target_variables=["sic"],
        ),
    )
    service.model_ = EncodeProcessDecode(
        **service.data_context.to_kwargs(),
        **service.training_context.to_kwargs(),
        encoders=DictConfig({"latent_space": [16, 16], "sic": _CNN_ENCODER}),
        processor=DictConfig(processor),
        decoder=DictConfig(decoder),
        name="multistage",
    )
    return service


def _build_stages(service: ModelService, *, last: str) -> dict[str, BaseModel]:
    """Build each stage of multistage training in order, without training it.

    Args:
        service: The service with the model to train.
        last: Name of the last stage to build.

    Returns:
        The model of each stage, by stage name.

    """
    models: dict[str, BaseModel] = {}
    for stage in extract_stages(
        service.model, service.data_context, service.training_context
    ):
        models[stage.name] = stage.build()
        if stage.name == last:
            break
    return models


def _stage(
    name: str, *, resumable: bool = True, trainable: bool = True
) -> tuple[TrainingStage, MagicMock]:
    """Return a stage and the fake model that it builds."""
    model = MagicMock()
    model.parameters.return_value = [
        torch.nn.Parameter(torch.ones(1), requires_grad=trainable)
    ]
    return TrainingStage(name, f"{name}_key", lambda: model, resumable), model


def _staged_service(
    *,
    fit: MagicMock | None = None,
    run_dir: Path | None = None,
    train_config: dict[str, Any] | None = None,
) -> ModelService:
    """Build a ModelService around a fake model, to train in stages from `_stage`.

    Patch `EXTRACT_STAGES` to give the stages.
    """
    service = ModelService.__new__(ModelService)
    service.config_ = OmegaConf.create(
        {
            "loss": {},
            "reporting": {"metrics": []},
            "train": {"lr_scheduler": {}, "optimizer": {}, "scheduler": {}}
            | (train_config or {}),
        }
    )
    service.data_module_ = MagicMock()
    service.fitter_ = MagicMock(fit=fit or MagicMock())
    service.fitter_.build_run_directory.return_value = run_dir or Path()
    service.model_ = MagicMock()
    return service


def _write_checkpoint(path: Path, state_dict: dict[str, torch.Tensor]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": state_dict}, path)
    return path


class TestModelService:
    def test_init_seeds_when_random_seed_configured(self) -> None:
        """Seed global RNGs and set reproducibility env vars when a seed is set."""
        config = DictConfig({"random": {"seed": 42}})

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(os, "environ", os.environ.copy())
            mock_seed_everything = MagicMock()
            mp.setattr(
                "cryocast.model_service.model_service.seed_everything",
                mock_seed_everything,
            )
            mp.setattr(
                "cryocast.model_service.model_service.patch_open_file_limit",
                MagicMock(),
            )
            mp.setattr(
                "cryocast.model_service.model_service.patch_interpolate_antialias",
                MagicMock(),
            )
            service = ModelService(config)

            assert os.environ["PYTHONHASHSEED"] == "42"
            assert os.environ["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"

        mock_seed_everything.assert_called_once_with(42, workers=True)
        assert service.config == config

    def test_from_config_loads_model(self, cfg_model_service: DictConfig) -> None:
        mock_instantiate = MagicMock()
        mock_instantiate.return_value = FakeModel()

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(
                "cryocast.model_service.model_service.CommonDataModule",
                FakeCommonDataModule,
            )
            mp.setattr(
                "cryocast.model_service.model_service.hydra.utils.instantiate",
                mock_instantiate,
            )
            service = ModelService.from_config(cfg_model_service)
            assert isinstance(service.model, FakeModel)

        args, kwargs = mock_instantiate.call_args
        assert args[0] is cfg_model_service["model"]
        assert kwargs["input_spaces"] == [DataSpace(5, "input", (20, 20)).to_dict()]
        assert kwargs["output_space"] == DataSpace(1, "output", (10, 10)).to_dict()
        assert kwargs["n_forecast_steps"] == 2
        assert kwargs["n_history_steps"] == 3
        assert kwargs["metrics"] == cfg_model_service["reporting"]["metrics"]
        assert kwargs["optimizer"] == cfg_model_service["train"]["optimizer"]
        assert kwargs["scheduler"] == cfg_model_service["train"]["scheduler"]
        assert kwargs["lr_scheduler"] == cfg_model_service["train"]["lr_scheduler"]
        assert kwargs["_recursive_"] is False
        assert kwargs["_convert_"] == "object"

    def test_from_checkpoint_loads_model(
        self, cfg_model_service: DictConfig, tmp_path: Path
    ) -> None:
        # Generate a checkpoint file and corresponding model_config.yaml
        checkpoint_dir = tmp_path / "checkpoints"
        checkpoint_dir.mkdir(parents=True)
        path = checkpoint_dir / "model.ckpt"
        path.write_text("checkpoint")
        checkpoint_file = CheckpointFile(path)

        files_dir = tmp_path / "files"
        files_dir.mkdir(parents=True)
        OmegaConf.save(cfg_model_service, files_dir / "model_config.yaml")

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(
                "cryocast.model_service.model_service.CommonDataModule",
                FakeCommonDataModule,
            )
            mp.setattr(
                "cryocast.model_service.model_service.hydra.utils.get_class",
                lambda _target: FakeModel,
            )
            mp.setattr(
                "cryocast.model_service.model_service.torch.load",
                lambda *_a, **_k: {"epoch": 3},
            )
            service = ModelService.from_checkpoint(DictConfig({}), checkpoint_file)
            assert isinstance(service.model, FakeModel)
            assert service.config == cfg_model_service
            assert service.model.checkpoint_epoch == 3

    def test_from_checkpoint_sets_checkpoint_epoch_to_none_when_absent(
        self, cfg_model_service: DictConfig, tmp_path: Path
    ) -> None:
        """Don't crash when the raw checkpoint dict has no 'epoch' key."""
        checkpoint_dir = tmp_path / "checkpoints"
        checkpoint_dir.mkdir(parents=True)
        path = checkpoint_dir / "model.ckpt"
        path.write_text("checkpoint")
        checkpoint_file = CheckpointFile(path)

        files_dir = tmp_path / "files"
        files_dir.mkdir(parents=True)
        OmegaConf.save(cfg_model_service, files_dir / "model_config.yaml")

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(
                "cryocast.model_service.model_service.CommonDataModule",
                FakeCommonDataModule,
            )
            mp.setattr(
                "cryocast.model_service.model_service.hydra.utils.get_class",
                lambda _target: FakeModel,
            )
            mp.setattr(
                "cryocast.model_service.model_service.torch.load", lambda *_a, **_k: {}
            )
            service = ModelService.from_checkpoint(DictConfig({}), checkpoint_file)

        assert service.model.checkpoint_epoch is None

    def test_from_checkpoint_config_precedence(
        self, cfg_model_service: DictConfig, tmp_path: Path
    ) -> None:
        """Take the model description from the checkpoint and the rest from config."""
        checkpoint_dir = tmp_path / "checkpoints"
        checkpoint_dir.mkdir(parents=True)
        path = checkpoint_dir / "last.ckpt"
        path.write_text("checkpoint")
        checkpoint_file = CheckpointFile(path)

        ckpt_config = cfg_model_service.copy()
        ckpt_config["train"]["trainer"] = {"max_epochs": 10}
        files_dir = tmp_path / "files"
        files_dir.mkdir(parents=True)
        OmegaConf.save(ckpt_config, files_dir / "model_config.yaml")

        current_config = cfg_model_service.copy()
        current_config["train"]["trainer"] = {"max_epochs": 200}
        current_config["model"]["name"] = "will_not_overwrite"
        current_config["window"]["n_history_steps"] = 99

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(
                "cryocast.model_service.model_service.CommonDataModule",
                FakeCommonDataModule,
            )
            mp.setattr(
                "cryocast.model_service.model_service.hydra.utils.get_class",
                lambda _target: FakeModel,
            )
            mp.setattr(
                "cryocast.model_service.model_service.torch.load", lambda *_a, **_k: {}
            )
            service = ModelService.from_checkpoint(current_config, checkpoint_file)

        assert service.config["train"]["trainer"]["max_epochs"] == 200
        assert service.config["model"]["name"] == "mock-model"
        assert service.config["window"]["n_history_steps"] == 3
        assert service.checkpoint_file == checkpoint_file

    def test_from_checkpoint_falls_back_to_provided_config_when_ckpt_config_missing(
        self,
        cfg_model_service: DictConfig,
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """Warn and use the current config when there is no saved model_config.yaml."""
        checkpoint_dir = tmp_path / "checkpoints"
        checkpoint_dir.mkdir(parents=True)
        path = checkpoint_dir / "model.ckpt"
        path.write_text("checkpoint")
        checkpoint_file = CheckpointFile(path)
        # Deliberately do not create a "files/model_config.yaml" alongside it.

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(
                "cryocast.model_service.model_service.CommonDataModule",
                FakeCommonDataModule,
            )
            mp.setattr(
                "cryocast.model_service.model_service.hydra.utils.get_class",
                lambda _target: FakeModel,
            )
            mp.setattr(
                "cryocast.model_service.model_service.torch.load",
                lambda *_a, **_k: {"epoch": 3},
            )
            with caplog.at_level(
                logging.WARNING, logger="cryocast.model_service.checkpoints"
            ):
                service = ModelService.from_checkpoint(
                    cfg_model_service, checkpoint_file
                )

        assert isinstance(service.model, FakeModel)
        assert service.config == cfg_model_service
        assert "Could not load the checkpoint configuration" in caplog.text

    def test_config_raises_when_not_initialised(self) -> None:
        service = ModelService.__new__(ModelService)
        service.config_ = DictConfig({})

        with pytest.raises(AttributeError, match="config"):
            _ = service.config

    def test_data_module_lazily_constructs_and_caches(
        self, cfg_model_service: DictConfig
    ) -> None:
        """Build the data module once from config, then reuse the cached instance."""
        service = ModelService.__new__(ModelService)
        service.config_ = cfg_model_service
        service.data_module_ = None

        with pytest.MonkeyPatch.context() as mp:
            mock_data_module_cls = MagicMock(
                return_value=FakeCommonDataModule(cfg_model_service)
            )
            mp.setattr(
                "cryocast.model_service.model_service.CommonDataModule",
                mock_data_module_cls,
            )
            first = service.data_module
            second = service.data_module

        assert first is second
        mock_data_module_cls.assert_called_once_with(cfg_model_service)

    def test_fitter_lazily_constructs_and_caches(self) -> None:
        """Build the fitter once from the config and data module, then reuse it."""
        service = ModelService.__new__(ModelService)
        service.config_ = DictConfig({"train": {}})
        service.data_module_ = MagicMock()
        service.fitter_ = None
        service.fully_deterministic = True

        first = service.fitter
        second = service.fitter

        assert first is second
        assert first.config is service.config_
        assert first.data_module is service.data_module_
        assert first.fully_deterministic is True

    def test_evaluate_runs_trainer_test(self) -> None:
        service = ModelService.__new__(ModelService)
        service.config_ = DictConfig({"evaluate": {"trainer": {}}})
        service.model_ = MagicMock()
        service.data_module_ = MagicMock()
        trainer = MagicMock()

        mock_build_trainer = MagicMock(return_value=trainer)
        service.fitter_ = MagicMock(build_trainer=mock_build_trainer)
        service.evaluate()

        mock_build_trainer.assert_called_once_with(
            config=service.config_["evaluate"], project="evaluate"
        )
        trainer.test.assert_called_once_with(
            model=service.model_, datamodule=service.data_module_
        )

    @pytest.mark.parametrize(
        ("stage", "expected"),
        [
            ("encoder-sic", False),
            ("decoder", False),
            ("processor", True),
            ("full", True),
        ],
    )
    def test_fit_loads_future_inputs_only_for_stages_that_need_them(
        self, tmp_path: Path, stage: str, *, expected: bool
    ) -> None:
        """Only latent-loss stages make the data module read future inputs.

        The encoder and decoder stages share the data module with the processor, but
        never read the `future_<input>` keys, so loading them would waste I/O.
        """
        service = _build_multistage_service(tmp_path)
        stage_model = (
            service.model
            if stage == "full"
            else _build_stages(service, last=stage)[stage]
        )
        data_module = MagicMock()
        config = DictConfig({"optimizer": "o", "scheduler": "s", "lr_scheduler": "l"})
        trainer = MagicMock(max_epochs=1, num_devices=1)
        # Record the calls made before training starts
        calls_before_fit: list[Any] = []
        trainer.fit.side_effect = lambda **_: calls_before_fit.extend(
            data_module.configure_future_inputs.call_args_list
        )

        fitter = ModelFitter(service.config, data_module)

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(fitter, "build_trainer", MagicMock(return_value=trainer))
            for backend in ("cuda", "mps", "xpu"):
                mp.setattr(
                    f"cryocast.model_service.model_fitter.torch.{backend}.is_available",
                    lambda: False,
                )
            fitter.fit(stage_model, config=config, job_stage=stage)

        assert calls_before_fit == [call(include=expected)]

    def test_train_single_stage(self) -> None:
        service = ModelService.__new__(ModelService)
        service.model_ = MagicMock(spec=EncodeProcessDecode)
        service.config_ = DictConfig({"train": "train_config"})
        service.checkpoint_file = None

        mock_fit = MagicMock()
        service.fitter_ = MagicMock(fit=mock_fit)
        service.train()

        mock_fit.assert_called_once_with(
            service.model_, config="train_config", checkpoint_file=None
        )

    def test_train_single_stage_rejects_untrainable_model(self) -> None:
        service = ModelService.__new__(ModelService)
        service.model_ = MagicMock(spec=EncodeProcessDecode)
        service.model_.verify_single_stage_trainable.side_effect = ValueError(
            "decoder is frozen"
        )
        service.config_ = DictConfig({"train": "train_config"})
        service.checkpoint_file = None

        mock_fit = MagicMock()
        service.fitter_ = MagicMock(fit=mock_fit)
        with pytest.raises(ValueError, match="decoder is frozen"):
            service.train()

        mock_fit.assert_not_called()

    def test_train_resumes_from_loaded_checkpoint(self, tmp_path: Path) -> None:
        """Resume training from the checkpoint that the model was loaded from."""
        service = ModelService.__new__(ModelService)
        service.model_ = MagicMock()
        service.config_ = DictConfig({"train": "train_config"})
        path = tmp_path / "last.ckpt"
        path.write_text("checkpoint")
        checkpoint_file = CheckpointFile(path)
        service.checkpoint_file = checkpoint_file

        mock_fit = MagicMock()
        service.fitter_ = MagicMock(fit=mock_fit)
        service.train()

        mock_fit.assert_called_once_with(
            service.model_, config="train_config", checkpoint_file=checkpoint_file
        )

    def test_model_gives_the_extract_stages(self, tmp_path: Path) -> None:
        """Train each encoder, the decoder and the processor, then finetune."""
        service = _build_multistage_service(tmp_path)

        stages = extract_stages(
            service.model, service.data_context, service.training_context
        )

        assert [
            (stage.name, stage.config_key, stage.resumable) for stage in stages
        ] == [
            ("encoder-sic", "encoders", True),
            ("decoder", "decoder", True),
            ("processor", "processor", True),
            ("finetune", "finetune", False),
        ]

    def test_merged_config_applies_stage_overrides(self) -> None:
        """Merge stage-specific values over the common training configuration."""
        service = _staged_service(
            train_config={
                "optimizer": {"lr": 0.001, "weight_decay": 0.01},
                "trainer": {"max_epochs": 20, "accelerator": "auto"},
                "multistage": {
                    "processor": {
                        "optimizer": {"lr": 0.01},
                        "trainer": {"max_epochs": 3},
                    }
                },
            },
        )

        merged = service._merged_config("processor")

        assert merged["optimizer"]["lr"] == 0.01
        assert merged["optimizer"]["weight_decay"] == 0.01
        assert merged["trainer"]["max_epochs"] == 3
        assert merged["trainer"]["accelerator"] == "auto"

    def test_train_multistage_trains_each_stage_and_loads_its_best_weights(
        self, tmp_path: Path
    ) -> None:
        """Train the stages in order, then load each saved checkpoint into its model."""
        trainers = [MagicMock(), MagicMock()]
        fit = MagicMock(side_effect=trainers)
        (first, first_model), (second, second_model) = _stage("a"), _stage("b")
        service = _staged_service(fit=fit)
        weights = {"a": torch.zeros(1), "b": torch.ones(1)}
        paths = {
            name: _write_checkpoint(tmp_path / f"{name}.ckpt", {"w": value})
            for name, value in weights.items()
        }

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(EXTRACT_STAGES, lambda *_args: [first, second])
            mp.setattr(service, "_merged_config", lambda key: f"merged_{key}")
            mock_save = MagicMock(
                side_effect=lambda _trainer, name: CheckpointFile(paths[name])
            )
            mp.setattr(service, "_save_stage_checkpoint", mock_save)
            result = service.train_multistage()

        assert fit.call_args_list == [
            call(first_model, config="merged_a_key", job_stage="a"),
            call(second_model, config="merged_b_key", job_stage="b"),
        ]
        assert mock_save.call_args_list == [
            call(trainers[0], "a"),
            call(trainers[1], "b"),
        ]
        for name, model in (("a", first_model), ("b", second_model)):
            (state_dict,), _ = model.load_state_dict.call_args
            torch.testing.assert_close(state_dict, {"w": weights[name]})
        assert result is trainers[1]

    def test_train_multistage_resumes_only_resumable_stages(
        self, tmp_path: Path
    ) -> None:
        """Load a resumable stage from its checkpoint, but always train the others."""
        trainer = MagicMock()
        fit = MagicMock(return_value=trainer)
        resumable, resumable_model = _stage("a")
        always, always_model = _stage("b", resumable=False)
        service = _staged_service(fit=fit)
        checkpoint_dir = tmp_path / "checkpoints"
        for name in ("a.epoch=1-step=2", "a.epoch=3-step=4", "b.epoch=1-step=2"):
            _write_checkpoint(checkpoint_dir / f"{name}.ckpt", {"w": torch.zeros(1)})
        saved = _write_checkpoint(tmp_path / "saved.ckpt", {"w": torch.ones(1)})

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(EXTRACT_STAGES, lambda *_args: [resumable, always])
            mock_save = MagicMock(return_value=CheckpointFile(saved))
            mp.setattr(service, "_save_stage_checkpoint", mock_save)
            result = service.train_multistage(checkpoint_dir=checkpoint_dir)

        fit.assert_called_once_with(
            always_model, config=service._merged_config("b_key"), job_stage="b"
        )
        resumable_model.load_state_dict.assert_called_once()
        always_model.load_state_dict.assert_called_once()
        torch.testing.assert_close(
            always_model.load_state_dict.call_args.args[0], {"w": torch.ones(1)}
        )
        assert result is trainer

    def test_train_multistage_skips_stages_without_trainable_parameters(
        self, tmp_path: Path
    ) -> None:
        """Do not fit or load a stage that has no trainable parameters."""
        trainer = MagicMock()
        fit = MagicMock(return_value=trainer)
        frozen, frozen_model = _stage("a", trainable=False)
        trainable, trainable_model = _stage("b")
        service = _staged_service(fit=fit)
        saved = _write_checkpoint(tmp_path / "saved.ckpt", {"w": torch.ones(1)})

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(EXTRACT_STAGES, lambda *_args: [frozen, trainable])
            mp.setattr(
                service,
                "_save_stage_checkpoint",
                MagicMock(return_value=CheckpointFile(saved)),
            )
            result = service.train_multistage()

        fit.assert_called_once_with(
            trainable_model, config=service._merged_config("b_key"), job_stage="b"
        )
        frozen_model.load_state_dict.assert_not_called()
        trainable_model.load_state_dict.assert_called_once()
        assert result is trainer

    def test_train_multistage_raises_if_no_stage_trained(self, tmp_path: Path) -> None:
        stage, _ = _stage("a")
        service = _staged_service()
        _write_checkpoint(tmp_path / "a.epoch=1-step=2.ckpt", {"w": torch.zeros(1)})

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(EXTRACT_STAGES, lambda *_args: [stage])
            with pytest.raises(ValueError, match="No stage trained"):
                service.train_multistage(checkpoint_dir=tmp_path)

    def test_save_stage_checkpoint_saves_when_no_best_checkpoint(
        self, tmp_path: Path
    ) -> None:
        """Save a deterministic stage checkpoint when callbacks have no best path."""
        run_dir = tmp_path / "run"
        trainer = MagicMock()
        trainer.current_epoch = 4
        trainer.global_step = 17
        trainer.checkpoint_callbacks = []
        trainer.is_global_zero = True

        def save_checkpoint(path: Path, **_kwargs: object) -> None:
            path.parent.mkdir(parents=True)
            path.write_text("checkpoint")

        trainer.save_checkpoint.side_effect = save_checkpoint
        service = _staged_service(run_dir=run_dir)

        result = service._save_stage_checkpoint(trainer, "processor")

        expected = run_dir / "checkpoints" / "processor.epoch=4-step=17.ckpt"
        trainer.save_checkpoint.assert_called_once_with(expected, weights_only=False)
        assert result == CheckpointFile(expected)

    def test_save_stage_checkpoint_moves_single_best_checkpoint(
        self, tmp_path: Path
    ) -> None:
        """Move one callback-selected best checkpoint to the stage checkpoint path."""
        run_dir = tmp_path / "run"
        (run_dir / "checkpoints").mkdir(parents=True)
        best_path = tmp_path / "best.ckpt"
        best_path.write_text("checkpoint")
        trainer = MagicMock()
        trainer.current_epoch = 2
        trainer.global_step = 8
        trainer.is_global_zero = True
        trainer.checkpoint_callbacks = [SimpleNamespace(best_model_path=str(best_path))]
        service = _staged_service(run_dir=run_dir)

        result = service._save_stage_checkpoint(trainer, "decoder")

        expected = run_dir / "checkpoints" / "decoder.best.ckpt"
        assert result == CheckpointFile(expected)
        assert expected.read_text() == "checkpoint"
        trainer.save_checkpoint.assert_not_called()
        trainer.strategy.barrier.assert_called_once_with()

    def test_save_stage_checkpoint_rejects_multiple_best_paths(
        self, tmp_path: Path
    ) -> None:
        """Reject ambiguous checkpoint selection from multiple callbacks."""
        trainer = MagicMock()
        trainer.current_epoch = 1
        trainer.global_step = 2
        trainer.checkpoint_callbacks = [
            SimpleNamespace(best_model_path=str(tmp_path / "a.ckpt")),
            SimpleNamespace(best_model_path=str(tmp_path / "b.ckpt")),
        ]
        service = _staged_service(run_dir=tmp_path)

        with pytest.raises(ValueError, match="2 checkpoints"):
            service._save_stage_checkpoint(trainer, "encoder")

    def test_stages_share_modules_with_the_full_model(self, tmp_path: Path) -> None:
        """Each stage trains modules of the full model, and freezes the others."""
        service = _build_multistage_service(tmp_path)
        model = cast("EncodeProcessDecode", service.model)

        stages = _build_stages(service, last="processor")

        assert list(stages) == ["encoder-sic", "decoder", "processor"]
        encoder_stage = cast("EncoderStage", stages["encoder-sic"])
        decoder_stage = cast("DecoderStage", stages["decoder"])
        processor_stage = cast("ProcessorStage", stages["processor"])
        assert encoder_stage.encoder is model.encoders[0]
        assert decoder_stage.encoders is model.encoders
        assert decoder_stage.decoder is model.decoder
        assert decoder_stage.finaliser is model.finaliser
        assert processor_stage.encoders is model.encoders
        assert processor_stage.processor is model.processor
        assert processor_stage.decoder is model.decoder
        assert processor_stage.finaliser is model.finaliser
        assert processor_stage.rollout_strategy == model.rollout_strategy
        # After the processor stage, only the processor is trainable
        assert model.encoders.frozen
        assert model.decoder.frozen
        assert model.finaliser.frozen
        assert all(p.requires_grad for p in model.processor.parameters())

    def test_processor_stage_forwards_trade_compute_for_memory(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The processor stage uses the checkpointing option of the full model."""
        service = _build_multistage_service(tmp_path)
        model = cast("EncodeProcessDecode", service.model)
        monkeypatch.setattr(model, "trade_compute_for_memory", True)
        # The diffusion processor rejects the option, so record the arguments only
        mock_processor_stage = MagicMock()
        monkeypatch.setattr(
            sys.modules["cryocast.models.multistage.extract_stages"],
            "ProcessorStage",
            mock_processor_stage,
        )
        stage = next(
            stage
            for stage in extract_stages(
                model, service.data_context, service.training_context
            )
            if stage.name == "processor"
        )

        stage.build()

        mock_processor_stage.assert_called_once()
        assert mock_processor_stage.call_args.kwargs["trade_compute_for_memory"]

    def test_trained_stage_weights_load_into_the_full_model(
        self, tmp_path: Path
    ) -> None:
        """Load the best weights of a stage into the modules of the full model."""
        service = _build_multistage_service(tmp_path)
        model = cast("EncodeProcessDecode", service.model)
        stage = next(
            stage
            for stage in extract_stages(
                model, service.data_context, service.training_context
            )
            if stage.name == "decoder"
        )
        expected = {
            key: value + 0.5 if value.is_floating_point() else value
            for key, value in stage.build().state_dict().items()
        }
        path = tmp_path / "decoder.epoch=2-step=10.ckpt"
        torch.save({"state_dict": expected}, path)
        service.fitter_ = MagicMock()

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(EXTRACT_STAGES, lambda *_args: [stage])
            mp.setattr(
                service,
                "_save_stage_checkpoint",
                MagicMock(return_value=CheckpointFile(path)),
            )
            service.train_multistage()

        torch.testing.assert_close(
            model.decoder.state_dict(),
            {
                key.removeprefix("decoder."): value
                for key, value in expected.items()
                if key.startswith("decoder.")
            },
        )

    def test_finetune_stage_unfreezes_the_model(self, tmp_path: Path) -> None:
        """Finetune trains every module that the training objective can train."""
        service = _build_multistage_service(tmp_path)
        model = cast("EncodeProcessDecode", service.model)

        stages = _build_stages(service, last="finetune")

        assert stages["finetune"] is model
        assert not model.encoders.frozen
        assert all(p.requires_grad for p in model.encoders.parameters())
        assert all(encoder.training for encoder in model.encoders)
        # The auxiliary losses are off by default, so the latent objective cannot
        # train the decoder and the finaliser
        assert model.decoder.frozen
        assert model.finaliser.frozen

    @pytest.mark.parametrize("seed", [0, 99, 123], ids=lambda s: f"seed-{s}")
    def test_finetune_stage_preserves_latent_loss(
        self, tmp_path: Path, seed: int
    ) -> None:
        """The same diffusion randomness must give the same loss across the handover."""
        service = _build_multistage_service(tmp_path)
        model = cast("EncodeProcessDecode", service.model)
        processor_stage = cast(
            "ProcessorStage", _build_stages(service, last="processor")["processor"]
        )
        future_sic = torch.rand(2, 2, 1, 16, 16)
        batch = {
            "sic": torch.rand(2, 2, 1, 16, 16),
            "future_sic": future_sic,
            "target": future_sic.clone(),
        }

        def loss(module: EncodeProcessDecode) -> torch.Tensor:
            module.eval()
            with (
                pytest.MonkeyPatch.context() as mp,
                torch.random.fork_rng(devices=[]),
                torch.no_grad(),
            ):
                mp.setattr(module, "log", MagicMock())
                torch.manual_seed(seed)
                return module.training_step(batch, 0).loss

        expected = loss(processor_stage)
        finetune = extract_stages(
            model, service.data_context, service.training_context
        )[-1]
        finetune.build()

        # The auxiliary losses are off by default, so both losses are the latent loss
        finetune_loss = loss(model)

        assert torch.isfinite(expected)
        torch.testing.assert_close(finetune_loss, expected, rtol=0, atol=0)


def _describe_data(**overrides: object) -> SimpleNamespace:
    """Describe a model or data module with the attributes that are compared."""
    attributes: dict[str, object] = {
        "input_spaces": [DataSpace(5, "input", (20, 20))],
        "n_forecast_steps": 2,
        "n_history_steps": 3,
        "output_space": DataSpace(1, "output", (10, 10)),
    }
    return SimpleNamespace(**(attributes | overrides))


def _service_with(model: SimpleNamespace, data_module: SimpleNamespace) -> ModelService:
    """Build a ModelService around a model and a data module."""
    service = ModelService.__new__(ModelService)
    service.model_ = model  # type: ignore[assignment]
    service.data_module_ = data_module  # type: ignore[assignment]
    return service


class TestVerifyModelMatchesData:
    def test_accepts_matching_data(self) -> None:
        """Accept data that matches the model."""
        _service_with(_describe_data(), _describe_data())._verify_model_matches_data()

    def test_ignores_input_order(self) -> None:
        """Inputs are matched by name, so their order does not matter."""
        spaces = [DataSpace(5, "a", (20, 20)), DataSpace(2, "b", (20, 20))]
        service = _service_with(
            _describe_data(input_spaces=spaces),
            _describe_data(input_spaces=spaces[::-1]),
        )

        service._verify_model_matches_data()

    @pytest.mark.parametrize(
        ("overrides", "match"),
        [
            ({"n_history_steps": 2}, "n_history_steps is 3 in the model but 2"),
            ({"n_forecast_steps": 5}, "n_forecast_steps is 2 in the model but 5"),
            (
                {"input_spaces": [DataSpace(4, "input", (20, 20))]},
                r"input 'input' is DataSpace\(channels=5.* but DataSpace\(channels=4",
            ),
            (
                {
                    "input_spaces": [
                        DataSpace(5, "input", (20, 20)),
                        DataSpace(2, "extra", (20, 20)),
                    ]
                },
                "input 'extra' is missing in the model",
            ),
            (
                {"output_space": DataSpace(2, "output", (10, 10))},
                r"output is DataSpace\(channels=1.* but DataSpace\(channels=2",
            ),
        ],
        ids=["history", "forecast", "input-channels", "extra-input", "output"],
    )
    def test_raises_on_mismatch(self, overrides: dict[str, object], match: str) -> None:
        """Report how the data differs from the model."""
        service = _service_with(_describe_data(), _describe_data(**overrides))

        with pytest.raises(ValueError, match=match):
            service._verify_model_matches_data()
