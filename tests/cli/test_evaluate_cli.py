from pathlib import Path

import pytest
from omegaconf import DictConfig

from cryocast.cli.hydra import HydraInvocation
from cryocast.model_service import ModelService
from cryocast.model_service.checkpoints import CheckpointFile

from .conftest import CustomCliRunner


class FakeModelService:
    def __init__(self) -> None:
        """Initialise evaluation-call tracking."""
        self.evaluate_calls = 0

    def evaluate(self) -> None:
        self.evaluate_calls += 1


class TestEvaluateCLI:
    def test_hydra_metadata_is_passed_only_to_evaluate(
        self,
        tmp_path: Path,
        runner: CustomCliRunner,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Pass exactly the user's explicit Hydra override expressions internally."""
        service = FakeModelService()
        invocations: list[HydraInvocation | None] = []

        def fake_from_checkpoint(
            _config: DictConfig, _checkpoint_file: CheckpointFile
        ) -> FakeModelService:
            return service

        def record(
            _service: FakeModelService,
            _config: DictConfig,
            invocation: HydraInvocation | None,
        ) -> None:
            invocations.append(invocation)

        monkeypatch.setattr(ModelService, "from_checkpoint", fake_from_checkpoint)
        monkeypatch.setattr(
            "cryocast.cli.evaluate.apply_evaluation_model_overrides", record
        )
        (tmp_path / "model.ckpt").write_bytes(b"test checkpoint")
        result = runner.call(
            [
                "evaluate",
                "--config-name",
                "demo_north",
                "--checkpoint",
                str(tmp_path / "model.ckpt"),
                "++model.processor.ddim_steps=50",
                "++model.processor.eta=0.0",
            ]
        )

        assert result.exit_code == 0, result.output
        assert service.evaluate_calls == 1
        assert invocations == [
            HydraInvocation(
                config_name="demo_north",
                overrides=(
                    "++model.processor.ddim_steps=50",
                    "++model.processor.eta=0.0",
                ),
            )
        ]

    def test_help(self, runner: CustomCliRunner) -> None:
        runner.check_output(
            ["evaluate", "--help"],
            expected_patterns=[
                r"Usage: cryocast evaluate \[OPTIONS\] \[overrides\]...",
                r"Evaluate a pre-trained model",
                r"overrides\.\.\.\s+<list\[str\]>\s+One or more space-separated Hydra config overrides",
                r"--checkpoint\s+<str>\s+Path of a trained model checkpoint",
                r"--config-name\s+<str>\s+Name of a file to load from the config",
                r"--help\s+-h\s+<bool>\s+Show this message and exit.",
                r"--save-layer\s+<list\[str\]>\s+Dotted path of a model submodule to hook",
                r"--save-predictions\s+<bool>\s+Write predictions for the configured",
            ],
        )

    def test_evaluate_loads_resolved_checkpoint_and_runs(
        self,
        tmp_path: Path,
        runner: CustomCliRunner,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Compose the config, resolve the checkpoint path, and run evaluate()."""
        service = FakeModelService()
        captured: list[tuple[DictConfig, CheckpointFile]] = []

        def fake_from_checkpoint(
            config: DictConfig, checkpoint_file: CheckpointFile
        ) -> FakeModelService:
            captured.append((config, checkpoint_file))
            return service

        monkeypatch.setattr(ModelService, "from_checkpoint", fake_from_checkpoint)
        path = tmp_path / "model.ckpt"
        path.write_text("checkpoint")

        result = runner.call(
            [
                "evaluate",
                "--config-name",
                "sample",
                "--checkpoint",
                str(path),
            ]
        )

        assert result.exit_code == 0, result.output
        assert len(captured) == 1
        assert captured[0][1] == CheckpointFile(path.resolve())
        assert captured[0][0].model.name == "quick-test"
        assert (
            list(captured[0][0].evaluate.callbacks.activation_saver.layer_paths) == []
        )
        assert captured[0][0].evaluate.callbacks.prediction_writer.enabled is False
        assert service.evaluate_calls == 1

    def test_checkpoint_resolves_a_relative_path(
        self,
        tmp_path: Path,
        runner: CustomCliRunner,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A relative --checkpoint is resolved against the current directory."""
        service = FakeModelService()
        captured: list[tuple[DictConfig, CheckpointFile]] = []

        def fake_from_checkpoint(
            config: DictConfig, checkpoint_file: CheckpointFile
        ) -> FakeModelService:
            captured.append((config, checkpoint_file))
            return service

        monkeypatch.setattr(ModelService, "from_checkpoint", fake_from_checkpoint)
        monkeypatch.chdir(tmp_path)
        (tmp_path / "model.ckpt").write_text("checkpoint")

        result = runner.call(
            [
                "evaluate",
                "--config-name",
                "sample",
                "--checkpoint",
                "model.ckpt",
            ]
        )

        assert result.exit_code == 0, result.output
        assert captured[0][1] == CheckpointFile((tmp_path / "model.ckpt").resolve())

    def test_repeated_save_layer_flags_update_activation_saver_config(
        self,
        tmp_path: Path,
        runner: CustomCliRunner,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Repeat --save-layer to hook multiple submodules in one run."""
        (tmp_path / "model.ckpt").write_text("checkpoint")
        service = FakeModelService()
        captured: list[DictConfig] = []

        def fake_from_checkpoint(
            config: DictConfig, _checkpoint: Path
        ) -> FakeModelService:
            captured.append(config)
            return service

        monkeypatch.setattr(ModelService, "from_checkpoint", fake_from_checkpoint)

        result = runner.call(
            [
                "evaluate",
                "--config-name",
                "sample",
                "--checkpoint",
                str(tmp_path / "model.ckpt"),
                "--save-layer",
                "processor.conv1",
                "--save-layer",
                "decoder.model",
            ]
        )

        assert result.exit_code == 0, result.output
        assert len(captured) == 1
        assert list(captured[0].evaluate.callbacks.activation_saver.layer_paths) == [
            "processor.conv1",
            "decoder.model",
        ]
        assert service.evaluate_calls == 1

    def test_save_predictions_updates_prediction_writer_config(
        self,
        tmp_path: Path,
        runner: CustomCliRunner,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Forward --save-predictions to the prediction writer as an enabled flag."""
        (tmp_path / "model.ckpt").write_text("checkpoint")
        service = FakeModelService()
        captured: list[DictConfig] = []

        def fake_from_checkpoint(
            config: DictConfig, _checkpoint: Path
        ) -> FakeModelService:
            captured.append(config)
            return service

        monkeypatch.setattr(ModelService, "from_checkpoint", fake_from_checkpoint)

        result = runner.call(
            [
                "evaluate",
                "--config-name",
                "sample",
                "--checkpoint",
                str(tmp_path / "model.ckpt"),
                "--save-predictions",
            ]
        )

        assert result.exit_code == 0, result.output
        assert len(captured) == 1
        assert captured[0].evaluate.callbacks.prediction_writer.enabled is True
        assert service.evaluate_calls == 1
