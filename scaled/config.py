"""Experiment configs: configs/<exp>.toml, with a [smoke] table that overrides keys for a fast end-to-end test."""
from __future__ import annotations

import tomllib

from .paths import CONFIGS


def load(exp: str, smoke: bool = False) -> dict:
    cfg = tomllib.loads((CONFIGS / f"{exp}.toml").read_text())
    smoke_over = cfg.pop("smoke", {})
    if smoke:
        cfg.update(smoke_over)
    return cfg
