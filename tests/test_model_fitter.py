import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest
from lightning.pytorch.callbacks import ModelCheckpoint
from omegaconf import DictConfig

from cryocast.callbacks import MediaLoggingCallback, PredictionWriter
from cryocast.model_service.checkpoints import CheckpointFile
from cryocast.model_service.model_fitter import ModelFitter

MODULE = "cryocast.model_service.model_fitter"


def _fitter(
    config: dict[str, Any] | None = None,
    *,
    data_module: Any = None,  # noqa: ANN401
    fully_deterministic: bool = False,
) -> ModelFitter:
    return ModelFitter(
        DictConfig(config or {"model": {"name": "test_model"}}),
        data_module or MagicMock(),
        fully_deterministic=fully_deterministic,
    )


def _patch_trainer_setup(
    mp: pytest.MonkeyPatch,
    fitter: ModelFitter,
    *,
    instantiate: Any,  # noqa: ANN401
    run_dir: Path,
    n_workers: int = 1,
    wandb_run: Any = None,  # noqa: ANN401
) -> None:
    """Patch everything that `build_trainer` reaches outside the fitter."""
    mp.setattr(f"{MODULE}.hydra.utils.instantiate", instantiate)
    mp.setattr(f"{MODULE}.torch.are_deterministic_algorithms_enabled", lambda: False)
    mp.setattr(f"{MODULE}.suggested_max_num_workers", lambda _n: n_workers)
    mp.setattr(fitter, "build_run_directory", lambda _trainer: run_dir)
    mp.setattr(f"{MODULE}.get_wandb_run", lambda _trainer: wandb_run)


def _patch_devices(mp: pytest.MonkeyPatch, *, available: bool) -> None:
    for backend in ("cuda", "mps", "xpu"):
        mp.setattr(f"{MODULE}.torch.{backend}.is_available", lambda: available)


class TestModelFitter:
    def test_build_run_directory_uses_wandb_sync_dir(self, tmp_path: Path) -> None:
        wandb_run = SimpleNamespace(
            _settings=SimpleNamespace(sync_dir=str(tmp_path / "wandb-run"))
        )

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(f"{MODULE}.get_wandb_run", lambda _trainer: wandb_run)
            result = _fitter().build_run_directory(MagicMock())

        assert result == tmp_path / "wandb-run"

    def test_build_run_directory_generates_local_path_without_wandb(
        self, tmp_path: Path
    ) -> None:
        fitter = _fitter(data_module=MagicMock(base_path=tmp_path))

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(f"{MODULE}.get_wandb_run", lambda _trainer: None)
            mp.setattr(f"{MODULE}.get_timestamp", lambda: "20260101-000000")
            mp.setattr(f"{MODULE}.generate_id", lambda: "abc123")
            result = fitter.build_run_directory(MagicMock())

        expected = tmp_path / "training" / "local" / "run-20260101-000000-abc123"
        assert result == expected

    @pytest.mark.parametrize(
        ("deterministic_enabled", "warn_only_enabled", "match"),
        [(False, True, "deterministic"), (True, False, "warn_only")],
        ids=["deterministic-mismatch", "warn-only-missing"],
    )
    def test_build_trainer_raises_on_deterministic_config_errors(
        self, *, deterministic_enabled: bool, warn_only_enabled: bool, match: str
    ) -> None:
        fitter = _fitter({"unrelated": True}, fully_deterministic=True)
        fake_trainer = MagicMock()

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(
                f"{MODULE}.hydra.utils.instantiate", lambda *_a, **_k: fake_trainer
            )
            mp.setattr(
                f"{MODULE}.torch.are_deterministic_algorithms_enabled",
                lambda: deterministic_enabled,
            )
            mp.setattr(
                f"{MODULE}.torch.is_deterministic_algorithms_warn_only_enabled",
                lambda: warn_only_enabled,
            )
            with pytest.raises(ValueError, match=match):
                fitter.build_trainer(
                    config=DictConfig({"trainer": {}}), project="train"
                )

    def test_build_trainer_warns_when_no_callbacks_or_loggers(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        fitter = _fitter()
        fake_trainer = MagicMock(callbacks=[], is_global_zero=True)

        with (
            pytest.MonkeyPatch.context() as mp,
            caplog.at_level(logging.WARNING, logger=MODULE),
        ):
            _patch_trainer_setup(
                mp,
                fitter,
                instantiate=lambda *_a, **_k: fake_trainer,
                run_dir=tmp_path / "run",
            )
            fitter.build_trainer(config=DictConfig({"trainer": {}}), project="train")

        assert "No callbacks have been set" in caplog.text
        assert "No loggers have been set" in caplog.text

    def test_build_trainer_configures_run_directory_and_callbacks(
        self, tmp_path: Path
    ) -> None:
        """Wire up workers, the run directory, and per-callback prefix/dirpath."""
        data_module = MagicMock()
        fitter = _fitter(data_module=data_module)

        plotting_callback = MagicMock(spec=MediaLoggingCallback)
        checkpoint_callback = MagicMock(spec=ModelCheckpoint)
        enabled_prediction_writer = PredictionWriter(enabled=True)
        disabled_prediction_writer = PredictionWriter(enabled=False)
        fake_trainer = MagicMock(num_devices=1, is_global_zero=True)
        fake_trainer.callbacks = [
            plotting_callback,
            checkpoint_callback,
            enabled_prediction_writer,
            disabled_prediction_writer,
        ]
        run_dir = tmp_path / "run"

        with pytest.MonkeyPatch.context() as mp:
            _patch_trainer_setup(
                mp,
                fitter,
                instantiate=lambda *_a, **_k: fake_trainer,
                run_dir=run_dir,
                n_workers=4,
            )
            result = fitter.build_trainer(
                config=DictConfig({"trainer": {}}),
                project="train",
                job_stage="processor",
            )

        data_module.assign_workers.assert_called_once_with(4)
        assert (run_dir / "files" / "model_config.yaml").exists()
        assert plotting_callback.prefix == "processor"
        assert checkpoint_callback.dirpath == str(run_dir / "checkpoints")
        assert (
            enabled_prediction_writer.output_path
            == run_dir / "files" / "predictions.nc"
        )
        assert enabled_prediction_writer.mask_dir == data_module.mask_directory
        assert disabled_prediction_writer.output_path is None
        assert disabled_prediction_writer.mask_dir is None
        assert result is fake_trainer

    def test_build_trainer_wires_wandb_logger_and_saves_config_to_wandb(
        self, tmp_path: Path
    ) -> None:
        """Instantiate a WandbLogger with job_type/project and push the config to W&B."""
        fitter = _fitter(
            {
                "model": {"name": "test_model"},
                "reporting": {
                    "loggers": {
                        "wandb": {"_target_": "lightning.pytorch.loggers.WandbLogger"},
                        "csv": {"_target_": "lightning.pytorch.loggers.CSVLogger"},
                    },
                },
            }
        )
        fake_trainer = MagicMock(callbacks=[], num_devices=1, is_global_zero=True)
        run_dir = tmp_path / "run"
        wandb_logger = MagicMock()
        csv_logger = MagicMock()
        wandb_run = MagicMock()

        def fake_instantiate(cfg: DictConfig, **_kwargs: object) -> MagicMock:
            target = cfg.get("_target_", "")
            if target.endswith("WandbLogger"):
                return wandb_logger
            if target.endswith("CSVLogger"):
                return csv_logger
            return fake_trainer

        with pytest.MonkeyPatch.context() as mp:
            mock_instantiate = MagicMock(side_effect=fake_instantiate)
            _patch_trainer_setup(
                mp,
                fitter,
                instantiate=mock_instantiate,
                run_dir=run_dir,
                wandb_run=wandb_run,
            )
            fitter.build_trainer(config=DictConfig({"trainer": {}}), project="train")

        wandb_call = next(
            call
            for call in mock_instantiate.call_args_list
            if call.args[0].get("_target_", "").endswith("WandbLogger")
        )
        assert wandb_call.kwargs == {
            "job_type": "single-stage",
            "project": "train",
            "_convert_": "all",
        }
        csv_call = next(
            call
            for call in mock_instantiate.call_args_list
            if call.args[0].get("_target_", "").endswith("CSVLogger")
        )
        assert csv_call.kwargs == {}

        model_config_path = run_dir / "files" / "model_config.yaml"
        wandb_run.save.assert_called_once_with(
            model_config_path, base_path=model_config_path.parent, policy="now"
        )
        defined_metrics = {c.args[0] for c in wandb_run.define_metric.call_args_list}
        assert defined_metrics == {"train_loss", "validation_loss", "test_loss"}

    @pytest.mark.parametrize(
        "include_loss", [True, False], ids=["with-loss", "no-loss"]
    )
    def test_fit_configures_model_and_runs_trainer_fit(
        self, tmp_path: Path, *, include_loss: bool
    ) -> None:
        """Apply the training config to the model and delegate to trainer.fit()."""
        data_module = MagicMock()
        fitter = _fitter(data_module=data_module)
        model = MagicMock()
        config_dict = {
            "optimizer": "optimizer_cfg",
            "scheduler": "scheduler_cfg",
            "lr_scheduler": "lr_scheduler_cfg",
        }
        if include_loss:
            config_dict["loss"] = "loss_cfg"
        config = DictConfig(config_dict)
        trainer = MagicMock(max_epochs=5, num_devices=1)
        path = tmp_path / "model.ckpt"
        path.write_text("checkpoint")
        checkpoint_file = CheckpointFile(path)

        with pytest.MonkeyPatch.context() as mp:
            mock_build_trainer = MagicMock(return_value=trainer)
            mp.setattr(fitter, "build_trainer", mock_build_trainer)
            _patch_devices(mp, available=False)
            result = fitter.fit(
                model,
                config=config,
                job_stage="processor",
                checkpoint_file=checkpoint_file,
            )

        assert model.optimizer_cfg == "optimizer_cfg"
        assert model.scheduler_cfg == "scheduler_cfg"
        assert model.lr_scheduler_cfg == "lr_scheduler_cfg"
        if include_loss:
            assert model.loss_cfg == "loss_cfg"
        mock_build_trainer.assert_called_once_with(
            config=config, job_stage="processor", project="train"
        )
        trainer.fit.assert_called_once_with(
            model=model,
            datamodule=data_module,
            ckpt_path=checkpoint_file.path,
            weights_only=True,
        )
        assert result is trainer

    def test_fit_clears_device_caches_when_available(self) -> None:
        """Release cached device memory on every backend that reports itself available."""
        fitter = _fitter()
        config = DictConfig({"optimizer": "o", "scheduler": "s", "lr_scheduler": "l"})
        trainer = MagicMock(max_epochs=1, num_devices=1)

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(fitter, "build_trainer", MagicMock(return_value=trainer))
            _patch_devices(mp, available=True)
            empty_caches = {}
            for backend in ("cuda", "mps", "xpu"):
                empty_caches[backend] = MagicMock()
                mp.setattr(
                    f"{MODULE}.torch.{backend}.empty_cache", empty_caches[backend]
                )
            fitter.fit(MagicMock(), config=config)

        for empty_cache in empty_caches.values():
            empty_cache.assert_called_once_with()
