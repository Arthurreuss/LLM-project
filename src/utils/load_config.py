from typing import Any

import yaml


def load_config(path: str = "config.yaml") -> dict[str, Any]:
    """
    Load a YAML configuration file and return its contents as a dictionary.

    Args:
        path (str, optional):
            Path to the YAML configuration file.
            Defaults to "config.yaml".

    Returns:
        dict[str, Any]:
            Parsed configuration data as a Python dictionary.
    """
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)
