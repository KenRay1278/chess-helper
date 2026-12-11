"""Project configuration (config.yaml at the repo root)."""
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]


def load_config(path: str | Path | None = None) -> dict:
    """Load config.yaml as a dict. Default path is found relative to the package, not the CWD."""
    path = Path(path) if path is not None else REPO_ROOT / "config.yaml"
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)
