"""Find and load model checkpoints and the configs they were trained with."""

import logging
import pickle
import re
import reprlib
from collections.abc import Mapping, MutableMapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from omegaconf import DictConfig, OmegaConf

from cryocast.exceptions import OutdatedCheckpointError
from cryocast.models.encoders import EncoderCollection

log = logging.getLogger(__name__)

# Model config keys that moved from 'model.decoder' to 'model.finaliser'
_FINALISER_KEYS = (
    "mask_type",
    "restrict_range",
    "restrict_range_max",
    "restrict_range_min",
    "skip_connection",
)
# Prefix of skip connection weights that moved from the decoder to the finaliser
_LEGACY_SKIP_CONNECTION_PREFIX = "decoder.skip_connection."


def _flatten(cfg: object, prefix: str) -> dict[str, Any]:
    """Flatten a config section to dotted keys, treating lists as single values."""
    if isinstance(cfg, DictConfig):
        cfg = OmegaConf.to_container(cfg, resolve=False)
    if not isinstance(cfg, Mapping):
        return {prefix: cfg}
    return {
        key: value
        for name, item in cfg.items()
        for key, value in _flatten(item, f"{prefix}.{name}").items()
    }


def _legacy_encoder_keys(ckpt_state: Mapping[str, Any]) -> dict[str, str]:
    """Map each encoder weight that is saved outside 'encoders' to its current key.

    The full model saved encoder weights at 'encoder_<name>.*' and the decoder stage
    saved them at '<dataset name>.*'. Both now save them at 'encoders.encoder_<name>.*'.
    """
    input_spaces = ckpt_state.get("hyper_parameters", {}).get("input_spaces") or []
    current = {}
    for space in input_spaces:
        if isinstance(space, Mapping) and "name" in space:
            module_name = EncoderCollection.module_name(space["name"])
            current[module_name] = current[space["name"]] = module_name
    moved = {}
    for key in ckpt_state.get("state_dict", {}):
        head, _, tail = key.partition(".")
        if head in current:
            moved[key] = f"encoders.{current[head]}.{tail}"
    return moved


def _legacy_finaliser_options(
    decoder: MutableMapping[str, Any], *, remove: bool = False
) -> dict[str, Any]:
    """Return the finaliser options that are set in decoder settings.

    Args:
        decoder: The decoder settings.
        remove: Whether to also remove these options from the decoder settings.

    """
    get = decoder.pop if remove else decoder.get
    return {key: get(key) for key in _FINALISER_KEYS if key in decoder}


def _legacy_skip_connection_keys(state_dict: Mapping[str, Any]) -> list[str]:
    """Return the skip connection weights that are saved in the decoder."""
    return [key for key in state_dict if key.startswith(_LEGACY_SKIP_CONNECTION_PREFIX)]


def _warn_replaced(
    config: DictConfig, combined: DictConfig, sections: Sequence[str]
) -> None:
    """Warn about each value in these config sections that the checkpoint replaces."""
    replaced: dict[str, tuple[Any, Any]] = {}
    for section in sections:
        used = _flatten(OmegaConf.select(combined, section, default={}), section)
        replaced |= {
            key: (value, used.get(key, "unset"))
            for key, value in _flatten(
                OmegaConf.select(config, section, default={}), section
            ).items()
            if value != used.get(key, "unset")
        }
    if replaced:
        log.warning("Overriding config file with values from the checkpoint:")
        for key, (configured, used) in replaced.items():
            log.warning(
                "  %s=%s (config has %s)",
                key,
                reprlib.repr(used),
                reprlib.repr(configured),
            )


@dataclass(frozen=True)
class CheckpointFile:
    """A checkpoint file that has been verified to exist, with an absolute path."""

    path: Path

    def __init__(self, path: str | Path) -> None:
        """Resolve the checkpoint path and check that the file exists.

        Raises:
            FileNotFoundError: If there is no file at the given path.

        """
        object.__setattr__(self, "path", Path(path).resolve())
        if not self.path.is_file():
            msg = f"Could not find checkpoint file {self.path}."
            raise FileNotFoundError(msg)

    @classmethod
    def find_last(cls, checkpoint_dir: Path) -> "CheckpointFile":
        """Find the checkpoint to resume training from in a directory of checkpoints.

        Args:
            checkpoint_dir: A directory that may contain checkpoints.

        Lightning saves ``last-v1.ckpt``, ``last-v2.ckpt`` and so on when ``last.ckpt``
        already exists, so the file with the highest version number is chosen.

        Returns:
            The ``last.ckpt`` or ``last-vN.ckpt`` file with the highest version number.

        Raises:
            FileNotFoundError: If the directory has no such file.

        """
        versions = {
            int(match[1] or 0): path
            for path in checkpoint_dir.glob("last*.ckpt")
            if (match := re.fullmatch(r"last(?:-v(\d+))?\.ckpt", path.name))
        }
        if not versions:
            msg = f"No resumable checkpoint (last*.ckpt) found in {checkpoint_dir}."
            raise FileNotFoundError(msg)
        path = versions[max(versions)]
        log.debug("Found checkpoint at %s.", path)
        return cls(path)

    @classmethod
    def find_stage(
        cls, checkpoint_dir: Path, stage_name: str
    ) -> "CheckpointFile | None":
        """Find the checkpoint of a training stage in a directory of checkpoints.

        Args:
            checkpoint_dir: A directory that may contain stage checkpoints.
            stage_name: Name of the training stage (e.g. "encoder-era5").

        Returns:
            The last ``<stage>.epoch=<epoch>-step=<step>.ckpt`` file in sorted order,
            or None if there is no such file.

        """
        matches = sorted(checkpoint_dir.glob(f"{stage_name}.epoch=*-step=*.ckpt"))
        return cls(matches[-1]) if matches else None

    @staticmethod
    def stage_path(checkpoint_dir: Path, stage_name: str, filename: str) -> Path:
        """Return the path of a stage checkpoint, which `find_stage` can find.

        Args:
            checkpoint_dir: The directory that holds the checkpoint.
            stage_name: Name of the training stage (e.g. "encoder-era5").
            filename: The Lightning checkpoint filename, which has the format
                ``epoch=<epoch>-step=<step>.ckpt``.

        """
        return checkpoint_dir / f"{stage_name}.{filename}"

    @property
    def config_path(self) -> Path:
        """The config saved alongside the checkpoint, in the files directory."""
        return self.path.parent.parent / "files" / "model_config.yaml"

    def load_dict(self) -> dict[str, Any]:
        """Load the checkpoint, refusing one that must be upgraded first.

        Raises:
            OutdatedCheckpointError: If the checkpoint contains objects other than plain
                Python types and tensors, keeps finaliser weights or options in the
                decoder, or keeps encoder weights outside 'encoders'.

        """
        try:
            # Memory-map the file, so that a caller that only checks the checkpoint
            # does not read every tensor from disk
            ckpt_state = torch.load(
                self.path, map_location="cpu", mmap=True, weights_only=True
            )
        except pickle.UnpicklingError as exc:
            msg = (
                f"Checkpoint {self.path} contains objects that cannot be loaded "
                "safely, probably because it was saved by an older version of this "
                "code. Upgrading it runs any code embedded in the file, so only do so "
                "if you trust its source, with 'cryocast checkpoint upgrade --trust "
                f"{self.path}'."
            )
            raise OutdatedCheckpointError(msg) from exc
        decoder = ckpt_state.get("hyper_parameters", {}).get("decoder") or {}
        if _legacy_finaliser_options(decoder) or _legacy_skip_connection_keys(
            ckpt_state.get("state_dict", {})
        ):
            msg = (
                f"Checkpoint {self.path} keeps finaliser weights or options in the "
                "decoder, because an older version of this code saved it. Upgrade it "
                f"with 'cryocast checkpoint upgrade {self.path}'."
            )
            raise OutdatedCheckpointError(msg)
        if _legacy_encoder_keys(ckpt_state):
            msg = (
                f"Checkpoint {self.path} keeps encoder weights outside 'encoders', "
                "because an older version of this code saved it. Upgrade it with "
                f"'cryocast checkpoint upgrade {self.path}'."
            )
            raise OutdatedCheckpointError(msg)
        return ckpt_state

    def merge_config(self, config: DictConfig) -> DictConfig:
        """Combine the current config with the config that the checkpoint was trained with.

        The current config takes precedence, except for the sections that describe the
        trained model. These come from the checkpoint as follows:

        - "model" and "window": each checkpoint value replaces the current value, but
          "window.batch_size" keeps the current value. If the current config names a
          different model, the full "model" section comes from the checkpoint.
        - "variables" and "data.allow_missing": the checkpoint section replaces the
          current section. If the checkpoint has no "data.allow_missing", it was
          trained with every input required, so "data.allow_missing.groups" is set
          to [] and the current "data.allow_missing.fill_value" stays.

        A warning lists each current value that the checkpoint replaces.

        Args:
            config: The current config.

        Returns:
            The combined config, or the current config (with a warning) if there is no
            saved checkpoint config.

        """
        if (ckpt_config := self._load_config()) is None:
            return config

        combined = DictConfig(OmegaConf.merge(ckpt_config, config))
        for key in ("model", "window"):
            combined[key] = OmegaConf.merge(
                combined.get(key, {}), ckpt_config.get(key, {})
            )
        # We must use the same variables that the checkpoint was trained with
        if "variables" in ckpt_config:
            combined["variables"] = ckpt_config["variables"]
        # Groups that allow missing days and their fill change what the model sees, so
        # these must also match training. Checkpoints saved before allow_missing existed
        # were trained with every input required, so they get no such groups. With no
        # groups the fill value has no effect, so the current value stays.
        if (
            ckpt_allow_missing := OmegaConf.select(ckpt_config, "data.allow_missing")
        ) is None:
            OmegaConf.update(combined, "data.allow_missing.groups", [], merge=False)
        else:
            OmegaConf.update(
                combined, "data.allow_missing", ckpt_allow_missing, merge=False
            )
        # Batch size does not affect the trained model, so this can be overridden
        if "batch_size" in config.get("window", {}):
            combined["window"]["batch_size"] = config["window"]["batch_size"]

        # A different model must not inherit any of the configured model's settings,
        # so use the checkpoint model config outright and summarise this in one line
        # rather than listing every difference
        sections = [
            "model",
            "variables",
            "window",
            "data.allow_missing",
        ]
        configured_model = OmegaConf.select(config, "model.name")
        checkpoint_model = OmegaConf.select(ckpt_config, "model.name")
        if configured_model and configured_model != checkpoint_model:
            combined["model"] = ckpt_config.get("model", {})
            log.warning(
                "Using the '%s' model from the checkpoint rather than the configured "
                "'%s' model.",
                checkpoint_model,
                configured_model,
            )
            sections.remove("model")

        _warn_replaced(config, combined, sections)
        return combined

    def _load_config(self) -> DictConfig | None:
        """Load the config saved alongside the checkpoint.

        Returns:
            The checkpoint config, or None (with a warning) if it could not be loaded.

        Raises:
            OutdatedCheckpointError: If the config uses the legacy 'predict' key or
                keeps finaliser options in the decoder.

        """
        try:
            ckpt_config = DictConfig(OmegaConf.load(self.config_path))
        except (NotADirectoryError, FileNotFoundError):
            log.warning(
                "Could not load the checkpoint configuration from %s, so the values "
                "from the provided config file will be used instead. This may cause "
                "problems if the values differ from those used during training.",
                self.config_path,
            )
            return None
        log.debug("Loaded checkpoint configuration from %s.", self.config_path)

        # Configs from before 'predict' was split into 'variables' and 'window' must
        # be upgraded, since the current defaults would otherwise be used.
        if "predict" in ckpt_config:
            msg = (
                f"Checkpoint configuration {self.config_path} uses the legacy "
                "'predict' key. Upgrade it with "
                f"'cryocast checkpoint upgrade {self.path}'."
            )
            raise OutdatedCheckpointError(msg)
        # A full model does not save its decoder in the checkpoint, so finaliser
        # options that an older version kept in the decoder are only in this config
        if _legacy_finaliser_options(
            OmegaConf.select(ckpt_config, "model.decoder") or {}
        ):
            msg = (
                f"Checkpoint configuration {self.config_path} keeps finaliser options "
                "in 'model.decoder', because an older version of this code saved it. "
                f"Upgrade it with 'cryocast checkpoint upgrade {self.path}'."
            )
            raise OutdatedCheckpointError(msg)
        return ckpt_config
