"""
Configuration utility for PopcornAI recommender system.
Handles loading and validation of YAML configuration files.
"""

import yaml
from pathlib import Path
from typing import Any, Dict


def load_config(config_path: Path) -> Dict[str, Any]:
    """
    Load configuration from a YAML file.

    Args:
        config_path: Path to the YAML configuration file

    Returns:
        Dictionary containing configuration parameters

    Raises:
        FileNotFoundError: If config file doesn't exist
        yaml.YAMLError: If config file is invalid YAML
    """
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    return config


def get_nested_config(config: Dict[str, Any], *keys: str, default: Any = None) -> Any:
    """
    Get a nested configuration value.

    Args:
        config: Configuration dictionary
        *keys: Nested keys to traverse
        default: Default value if key not found

    Returns:
        Configuration value or default

    Example:
        >>> config = {'data': {'chunk_size': 1000}}
        >>> get_nested_config(config, 'data', 'chunk_size')
        1000
    """
    current = config
    for key in keys:
        if isinstance(current, dict) and key in current:
            current = current[key]
        else:
            return default
    return current


def validate_config(config: Dict[str, Any], required_keys: list) -> None:
    """
    Validate that required configuration keys exist.

    Args:
        config: Configuration dictionary
        required_keys: List of required keys (can be nested using dot notation)

    Raises:
        ValueError: If any required key is missing

    Example:
        >>> validate_config(config, ['data.chunk_size', 'model.n_factors'])
    """
    missing_keys = []

    for key in required_keys:
        keys = key.split('.')
        value = get_nested_config(config, *keys)
        if value is None:
            missing_keys.append(key)

    if missing_keys:
        raise ValueError(f"Missing required configuration keys: {', '.join(missing_keys)}")
