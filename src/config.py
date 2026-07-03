from __future__ import annotations

from pathlib import Path
from typing import Any, Dict
import yaml


def load_config(config_path: str | Path) -> Dict[str, Any]:
    config_path = Path(config_path)
    with config_path.open('r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    cfg['_config_path'] = str(config_path.resolve())
    cfg['_project_root'] = str(config_path.parent.resolve())
    return cfg
