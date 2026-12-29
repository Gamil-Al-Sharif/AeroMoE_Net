#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
==============================================================================
FILE: tests/test_models_and_scalers.py
PROJECT: AeroMoE_Net Deep Aerodynamic Solver (Test Suite)
DEVELOPER: Gamil Abdullah Al-Sharif & Yahya Abdullah Al-Wazir
DEPARTMENT: Mechanical Engineering, Sana'a, Yemen
CONTACT: mely104haja@gmail.com
DESCRIPTION: Integrity, schema, and weight tests for .npz models and scalers.
==============================================================================
"""

import hashlib
from pathlib import Path

import numpy as np
import pytest


EXPECTED_MODEL_DIMS = (128, 256, 512)
EXPECTED_NUM_EXPERTS = 4
EXPECTED_MOE_BLOCKS = 3
EXPECTED_CONV_CHANNELS = 32
EXPECTED_SEQ_LEN = 64
EXPECTED_INPUT_DIM = 55
EXPECTED_SCALAR_COUNT = 6


def _expected_weight_shapes(d_model: int) -> dict[str, tuple[int, ...]]:
    shapes: dict[str, tuple[int, ...]] = {
        "stem_0_weight": (d_model, EXPECTED_INPUT_DIM),
        "stem_0_bias": (d_model,),
        "trunk_norm_weight": (d_model,),
        "trunk_norm_bias": (d_model,),
        "scalar_head_0_weight": (d_model, d_model),
        "scalar_head_0_bias": (d_model,),
        "scalar_head_2_weight": (2 * EXPECTED_SCALAR_COUNT, d_model),
        "scalar_head_2_bias": (2 * EXPECTED_SCALAR_COUNT,),
        "spatial_global_base_weight": (EXPECTED_SCALAR_COUNT * EXPECTED_SEQ_LEN, d_model),
        "spatial_global_base_bias": (EXPECTED_SCALAR_COUNT * EXPECTED_SEQ_LEN,),
        "spatial_proj_bias": ((EXPECTED_CONV_CHANNELS - 2) * EXPECTED_SEQ_LEN,),
        "spatial_conv_2_weight": (EXPECTED_CONV_CHANNELS,),
        "spatial_conv_2_bias": (EXPECTED_CONV_CHANNELS,),
        "spatial_conv_4_weight": (EXPECTED_SCALAR_COUNT, EXPECTED_CONV_CHANNELS, 3),
        "spatial_conv_4_bias": (EXPECTED_SCALAR_COUNT,),
    }
    for b in range(EXPECTED_MOE_BLOCKS):
        p = f"moe_blocks_{b}"
        shapes.update({
            f"{p}_norm_weight": (d_model,),
            f"{p}_norm_bias": (d_model,),
            f"{p}_gate_0_weight": (64, EXPECTED_INPUT_DIM),
            f"{p}_gate_0_bias": (64,),
            f"{p}_gate_2_weight": (EXPECTED_NUM_EXPERTS, 64),
            f"{p}_gate_2_bias": (EXPECTED_NUM_EXPERTS,),
            f"{p}_fc1_weight": (EXPECTED_NUM_EXPERTS * d_model, d_model),
            f"{p}_fc1_bias": (EXPECTED_NUM_EXPERTS * d_model,),
            f"{p}_fc2_weight": (d_model, EXPECTED_NUM_EXPERTS * d_model),
            f"{p}_fc2_bias": (d_model,),
        })
    for c in range(2):
        p = f"spatial_conv_{c}"
        shapes.update({
            f"{p}_norm_weight": (EXPECTED_CONV_CHANNELS,),
            f"{p}_norm_bias": (EXPECTED_CONV_CHANNELS,),
            f"{p}_dw_conv_weight": (EXPECTED_CONV_CHANNELS, 1, 5),
            f"{p}_dw_conv_bias": (EXPECTED_CONV_CHANNELS,),
            f"{p}_pw_conv1_weight": (EXPECTED_CONV_CHANNELS, EXPECTED_CONV_CHANNELS, 1),
            f"{p}_pw_conv1_bias": (EXPECTED_CONV_CHANNELS,),
            f"{p}_pw_conv2_weight": (EXPECTED_CONV_CHANNELS, EXPECTED_CONV_CHANNELS, 1),
            f"{p}_pw_conv2_bias": (EXPECTED_CONV_CHANNELS,),
        })
    return shapes


def test_unified_scalers_exist_and_match(project_root: Path, models_dir: Path) -> None:
    root_scalers = project_root / "AeroMoE_Net_unified_scalers.npz"
    models_scalers = models_dir / "AeroMoE_Net_unified_scalers.npz"

    assert root_scalers.is_file()
    assert models_scalers.is_file()

    root_hash = hashlib.sha256(root_scalers.read_bytes()).hexdigest()
    models_hash = hashlib.sha256(models_scalers.read_bytes()).hexdigest()
    assert root_hash == models_hash

    expected_shapes = {
        "X_mean": (EXPECTED_INPUT_DIM,),
        "X_std": (EXPECTED_INPUT_DIM,),
        "Y_sca_mean": (EXPECTED_SCALAR_COUNT,),
        "Y_sca_std": (EXPECTED_SCALAR_COUNT,),
        "Y_arr_mean": (EXPECTED_SCALAR_COUNT * EXPECTED_SEQ_LEN,),
        "Y_arr_std": (EXPECTED_SCALAR_COUNT * EXPECTED_SEQ_LEN,),
    }
    with np.load(models_scalers) as sc:
        assert set(sc.files) == set(expected_shapes.keys())
        for key, shape in expected_shapes.items():
            arr = sc[key]
            assert arr.shape == shape
            assert arr.dtype == np.float32
            assert np.all(np.isfinite(arr))
            if key.endswith("_std"):
                assert np.all(arr > 0.0)


@pytest.mark.parametrize("d_model", EXPECTED_MODEL_DIMS)
def test_model_npz_archives_schema_and_weights(models_dir: Path, d_model: int) -> None:
    npz_path = models_dir / f"export_AeroMoE_Net_master_{d_model}.npz"
    assert npz_path.is_file()

    expected_shapes = _expected_weight_shapes(d_model)
    valid_spatial_proj_rows = {
        (EXPECTED_CONV_CHANNELS - 2) * EXPECTED_SEQ_LEN,
        (EXPECTED_CONV_CHANNELS - 4) * EXPECTED_SEQ_LEN,
    }

    with np.load(npz_path) as data:
        assert len(data.files) == 62
        assert "spatial_proj_weight" in data.files
        sp_w = data["spatial_proj_weight"]
        assert sp_w.ndim == 2
        assert sp_w.shape[0] in valid_spatial_proj_rows
        assert sp_w.shape[1] == d_model
        assert sp_w.dtype == np.float32
        assert np.all(np.isfinite(sp_w))

        assert set(data.files) - {"spatial_proj_weight"} == set(expected_shapes.keys())
        for key, shape in expected_shapes.items():
            if key == "spatial_proj_bias":
                assert data[key].shape == (sp_w.shape[0],)
            else:
                assert data[key].shape == shape
            assert data[key].dtype == np.float32
            assert np.all(np.isfinite(data[key]))
