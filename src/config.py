"""Utilities for loading and validating the shared experiment YAML config."""

from pathlib import Path
from typing import Any

import yaml


DEFAULT_CONFIG_PATH = Path("configs/base.yaml")


def load_config(path: str | Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Load a YAML configuration file and validate required top-level sections."""
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    required_sections = [
        "experiment",
        "dataset",
        "reward",
        "lora",
        "eval",
        "sft",
        "grpo",
    ]
    missing = [s for s in required_sections if s not in cfg]
    if missing:
        raise ValueError(f"Missing required config sections: {missing}")

    return cfg


if __name__ == "__main__":
    config = load_config()
    print(f"Loaded experiment : {config['experiment']['name']}")
    print(f"Model             : {config['experiment']['model_name']}")
    print(f"Seed              : {config['experiment']['seed']}")
    print(
        f"Splits (SFT/RL/Val/ID/OOD): "
        f"{config['dataset']['n_train_sft']}/"
        f"{config['dataset']['n_train_rl']}/"
        f"{config['dataset']['n_val']}/"
        f"{config['dataset']['n_test_id']}/"
        f"{config['dataset']['n_test_ood']}"
    )
    print(
        f"GRPO group_size={config['grpo']['group_size']}, "
        f"kl_beta={config['grpo']['kl_beta']}, "
        f"max_steps={config['grpo']['max_steps']}"
    )