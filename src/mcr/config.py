"""Load config.yaml and resolve paths relative to the project folder."""

from __future__ import annotations

from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PATH_KEYS = ("raw_dir", "parquet_dir")


def load_config(path: str | Path | None = None) -> dict:
    path = Path(path) if path else PROJECT_ROOT / "config.yaml"
    with open(path) as f:
        cfg = yaml.safe_load(f)
    base = Path(path).resolve().parent
    for k in PATH_KEYS:
        p = Path(cfg[k]).expanduser()
        cfg[k] = p if p.is_absolute() else base / p
    return cfg
