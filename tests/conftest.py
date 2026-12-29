#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
==============================================================================
FILE: tests/conftest.py
PROJECT: AeroMoE_Net Deep Aerodynamic Solver (Test Suite)
DEVELOPER: Gamil Abdullah Al-Sharif & Yahya Abdullah Al-Wazir
DEPARTMENT: Mechanical Engineering, Sana'a, Yemen
CONTACT: mely104haja@gmail.com
DESCRIPTION: Shared pytest fixtures and headless plotting configuration.
==============================================================================
"""

import os
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib
matplotlib.use("Agg")

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from AeroMoE_Net_infer_np import AeroMoE_NetPredictor
from AeroMoE_Net_super_engine_np import AeroMoE_NetSuperPredictorNP


@pytest.fixture(scope="session")
def project_root() -> Path:
    return PROJECT_ROOT


@pytest.fixture(scope="session")
def models_dir() -> Path:
    return PROJECT_ROOT / "Models"


@pytest.fixture(scope="session")
def pred_128_npz(models_dir: Path) -> AeroMoE_NetPredictor:
    return AeroMoE_NetPredictor(model_type="128", models_dir=str(models_dir))


@pytest.fixture(scope="session")
def pred_256_npz(models_dir: Path) -> AeroMoE_NetPredictor:
    return AeroMoE_NetPredictor(model_type="256", models_dir=str(models_dir))


@pytest.fixture(scope="session")
def pred_512_npz(models_dir: Path) -> AeroMoE_NetPredictor:
    return AeroMoE_NetPredictor(model_type="512", models_dir=str(models_dir))


@pytest.fixture(scope="session")
def pred_ensemble_npz(models_dir: Path) -> AeroMoE_NetPredictor:
    return AeroMoE_NetPredictor(model_type="ensemble", models_dir=str(models_dir))


@pytest.fixture(scope="session")
def super_pred_128_npz(models_dir: Path) -> AeroMoE_NetSuperPredictorNP:
    return AeroMoE_NetSuperPredictorNP(model_type="128", models_dir=str(models_dir))


@pytest.fixture(scope="session")
def super_pred_ensemble(models_dir: Path) -> AeroMoE_NetSuperPredictorNP:
    return AeroMoE_NetSuperPredictorNP(model_type="ensemble", models_dir=str(models_dir))
