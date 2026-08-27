import os
import yaml
from pathlib import Path
from typing import Dict, Any

def get_project_root() -> Path:
    """Returns the root directory of the project."""
    return Path(__file__).resolve().parent.parent.parent

def load_yaml_config(relative_path: str) -> Dict[str, Any]:
    """Loads a YAML configuration file relative to the project root."""
    root = get_project_root()
    config_path = root / relative_path
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def load_cities_config() -> Dict[str, Any]:
    return load_yaml_config("configs/cities.yaml")

def load_datasets_config() -> Dict[str, Any]:
    return load_yaml_config("configs/datasets.yaml")

def load_model_config() -> Dict[str, Any]:
    return load_yaml_config("configs/model.yaml")
