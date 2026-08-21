"""
Central config loader. Reads config/config.yaml relative to project root,
or from LEGAL_RAG_CONFIG env var.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

_DEFAULT_CONFIG_PATH = Path(__file__).parent.parent / "config" / "config.yaml"


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge override into base."""
    result = dict(base)
    for k, v in override.items():
        if k in result and isinstance(result[k], dict) and isinstance(v, dict):
            result[k] = _deep_merge(result[k], v)
        else:
            result[k] = v
    return result


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    config_path = Path(os.environ.get("LEGAL_RAG_CONFIG", path or _DEFAULT_CONFIG_PATH))
    if not config_path.exists():
        raise FileNotFoundError(
            f"Config not found at {config_path}. "
            "Copy config/config.yaml and edit it, or set LEGAL_RAG_CONFIG."
        )
    with open(config_path) as f:
        return yaml.safe_load(f) or {}


def get_llm_config(cfg: dict) -> dict[str, Any]:
    backend = cfg["llm"]["backend"]
    return {"backend": backend, **cfg["llm"][backend]}


def palace_path(cfg: dict) -> Path:
    return Path(cfg["palace"]["path"]).expanduser()
