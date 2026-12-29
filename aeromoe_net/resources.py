#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Resource resolution for bundled AeroMoE_Net .npz weights and scalers."""

from __future__ import annotations

from importlib import resources
import os
from pathlib import Path


def get_default_models_dir() -> str:
    """
    Resolve the directory containing AeroMoE_Net .npz model archives and scalers.

    Resolution priority:
      1. ``AEROMOE_MODELS_DIR`` environment variable (if set and existing).
      2. ``./Models`` relative to the current working directory (if existing).
      3. Bundled ``aeromoe_net.models_data`` package resources (works anywhere after pip install).
      4. Repository-root ``Models/`` or source directory fallback.
    """
    env_dir = os.environ.get("AEROMOE_MODELS_DIR")
    if env_dir and os.path.isdir(env_dir):
        return env_dir

    cwd_models = os.path.join(os.getcwd(), "Models")
    if os.path.isdir(cwd_models):
        return cwd_models

    try:
        pkg_models = resources.files("aeromoe_net").joinpath("models_data")
        pkg_path = Path(str(pkg_models))
        if pkg_path.is_dir() and (pkg_path / "AeroMoE_Net_unified_scalers.npz").is_file():
            return str(pkg_path)
    except Exception:
        pass

    repo_models = Path(__file__).resolve().parent.parent / "Models"
    if repo_models.is_dir():
        return str(repo_models)

    return str(Path(__file__).resolve().parent.parent)
