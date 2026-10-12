"""
Shared configuration / utility helpers for framework components.
"""

import os
from pathlib import Path
from types import SimpleNamespace
import json


from omegaconf import OmegaConf


from starVLA.training.trainer_utils import initialize_overwatch

# Initialize Overwatch =>> Wraps `logging.Logger`
overwatch = initialize_overwatch(__name__)




class NamespaceWithGet(SimpleNamespace):
    def get(self, key, default=None):
        """
        Return attribute value if present, else default (dict-like API).

        Args:
            key: Attribute name.
            default: Fallback if attribute missing.

        Returns:
            Any: Stored value or default.
        """
        return getattr(self, key, default)

    def items(self):
        """
        Iterate (key, value) pairs like dict.items().

        Returns:
            Generator[Tuple[str, Any], None, None]
        """
        return ((key, getattr(self, key)) for key in self.__dict__)

    def __iter__(self):
        """
        Return iterator over attribute keys (enables dict unpacking **obj).

        Returns:
            Iterator[str]
        """
        return iter(self.__dict__)

    def to_dict(self):
        """
        Recursively convert nested NamespaceWithGet objects into plain dicts.

        Returns:
            dict: Fully materialized dictionary structure.
        """
        return {key: value.to_dict() if isinstance(value, NamespaceWithGet) else value for key, value in self.items()}


def dict_to_namespace(d):
    """
    Create an OmegaConf config from a plain dictionary.

    Args:
        d: Input dictionary.

    Returns:
        OmegaConf: DictConfig instance.
    """
    return OmegaConf.create(d)


def read_mode_config(pretrained_checkpoint):
    """
    Load framework config and dataset normalization statistics for a saved checkpoint.

    Args:
        pretrained_checkpoint: Path to a .pt checkpoint file.

    Returns:
        tuple:
            vla_cfg (dict)
            norm_stats (dict)
    """
    if os.path.isfile(pretrained_checkpoint):
        overwatch.info(f"Loading from local checkpoint path `{(checkpoint_pt := Path(pretrained_checkpoint))}`")

        # [Validate] Checkpoint Path should look like `.../<RUN_ID>/checkpoints/<CHECKPOINT_PATH>.pt`
        assert checkpoint_pt.suffix == ".pt"
        run_dir = checkpoint_pt.parents[1]

        # `config.json` is the immutable full merged snapshot. Historical runs
        # may have had config.yaml overwritten by the access-tracker diagnostic,
        # so prefer JSON whenever it exists and retain YAML as a legacy fallback.
        config_json = run_dir / "config.json"
        config_yaml = run_dir / "config.yaml"
        dataset_statistics_json = run_dir / "dataset_statistics.json"
        assert config_json.exists() or config_yaml.exists(), (
            f"Missing both `config.json` and `config.yaml` for `{run_dir = }`"
        )
        assert dataset_statistics_json.exists(), f"Missing `dataset_statistics.json` for `{run_dir = }`"

        # Otherwise =>> try looking for a match on `model_id_or_path` on the HF Hub (`model_id_or_path`)
        # Load VLA Config (and corresponding base VLM `ModelConfig`) from `config.json`
        try:
            if config_json.exists():
                with open(config_json, "r", encoding="utf-8") as f:
                    global_cfg = json.load(f)
            else:
                ocfg = OmegaConf.load(str(config_yaml))
                global_cfg = OmegaConf.to_container(ocfg, resolve=True)
        except Exception as e:
            config_source = config_json if config_json.exists() else config_yaml
            overwatch.error(f"❌ Failed to load config `{config_source}`: {e}")
            raise

        # Load Dataset Statistics for Action Denormalization
        with open(dataset_statistics_json, "r") as f:
            norm_stats = json.load(f)
    else:
        overwatch.error(f"❌ Pretrained checkpoint `{pretrained_checkpoint}` does not exist.")
        raise FileNotFoundError(f"Pretrained checkpoint `{pretrained_checkpoint}` does not exist.")
    return global_cfg, norm_stats
