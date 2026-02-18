from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import yaml


Config = Dict[str, Any]


def load_config(config_path: str | Path) -> Config:
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"Expected mapping in config file: {path}")
    return config


def get_repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def resolve_path(root: Path, value: str | Path) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    return root / path


def prepare_paths(config: Config) -> Config:
    repo_root = get_repo_root()
    paths = config.get("paths", {})
    resolved_paths: Dict[str, Path] = {}
    for key, value in paths.items():
        resolved_paths[key] = resolve_path(repo_root, value)

    config["resolved_paths"] = resolved_paths

    for key in ("data_root", "artifacts_root", "manifests_dir", "checkpoints_dir", "exports_dir"):
        if key in resolved_paths:
            resolved_paths[key].mkdir(parents=True, exist_ok=True)

    return config
