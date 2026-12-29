#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
==============================================================================
FILE: tests/test_geometry_and_features.py
PROJECT: AeroMoE_Net Deep Aerodynamic Solver (Test Suite)
DEVELOPER: Gamil Abdullah Al-Sharif & Yahya Abdullah Al-Wazir
DEPARTMENT: Mechanical Engineering, Sana'a, Yemen
CONTACT: mely104haja@gmail.com
DESCRIPTION: Unit tests for CST fitting, coordinate sanitization, paneling,
             flap kinematics, DNA extraction, and 55-D physics features.
==============================================================================
"""

from pathlib import Path

import numpy as np
import pytest

import AeroMoE_Net_infer_np as infer_mod
import AeroMoE_Net_super_engine_np as super_mod


def test_grid_and_quadrature_constants() -> None:
    assert infer_mod.SEQ_LEN == 64
    assert infer_mod._XN_64.shape == (64,)
    assert infer_mod._XN_64[0] == pytest.approx(0.0, abs=1e-7)
    assert infer_mod._XN_64[-1] == pytest.approx(1.0, abs=1e-7)
    assert np.all(np.diff(infer_mod._XN_64) > 0.0)
    assert infer_mod._COSINE_GRID_NP.shape == (1, 2, 64)
    assert np.sum(infer_mod._TRAPZ_W) == pytest.approx(1.0, rel=1e-6)
    assert np.sum(infer_mod._QUAD_W) == pytest.approx(1.0, rel=1e-6)


def test_cst_engine_roundtrip_and_nonnegative_te_clamp() -> None:
    cst = infer_mod.CST_Engine(8, 8)
    coords = infer_mod.generate_naca_coords("2412")
    fit = cst.fit_airfoil(coords[0], coords[1])

    assert set(fit.keys()) == {
        "weights_lower",
        "weights_upper",
        "leading_edge_weight",
        "TE_thickness",
    }
    assert len(fit["weights_lower"]) == 8
    assert len(fit["weights_upper"]) == 8
    assert fit["TE_thickness"] >= 0.0

    cst_18 = np.array(
        fit["weights_lower"]
        + fit["weights_upper"]
        + [fit["leading_edge_weight"], fit["TE_thickness"]],
        dtype=np.float64,
    )
    recon = infer_mod.generate_cst_coords(cst_18)
    fit_2 = cst.fit_airfoil(recon[0], recon[1])
    np.testing.assert_allclose(fit_2["weights_upper"], fit["weights_upper"], atol=1e-3)
    np.testing.assert_allclose(fit_2["weights_lower"], fit["weights_lower"], atol=1e-3)

    # Airfoil with crossed trailing edge (raw least-squares TE < 0) triggers 16-column non-negative clamp
    x_s = np.linspace(0.0, 1.0, 41)
    y_up_cross = 0.05 * np.sqrt(x_s) * (1.0 - x_s) - 0.02 * x_s
    y_lo_cross = -0.05 * np.sqrt(x_s) * (1.0 - x_s) + 0.02 * x_s
    x_crossed = np.concatenate([x_s[::-1], x_s[1:]])
    y_crossed = np.concatenate([y_lo_cross[::-1], y_up_cross[1:]])
    fit_clamped = cst.fit_airfoil(x_crossed, y_crossed)
    assert fit_clamped["TE_thickness"] == 0.0


def test_cst_eval_matches_expected_endpoints() -> None:
    x = np.linspace(0.0, 1.0, 51)
    w = np.full(8, 0.2)
    y = infer_mod._cst_eval(w, x, n1=0.5, n2=1.0, dz=0.004, w_le=0.01)
    assert y[0] == pytest.approx(0.0, abs=1e-12)
    assert y[-1] == pytest.approx(0.004, abs=1e-12)


def test_sanitize_coords_normalization_transpose_dedup_and_te_gap() -> None:
    base = infer_mod.generate_naca_coords("0012")
    # Remove trailing-edge gap, transpose to (N, 2), scale by 10, shift by (5, -2), add duplicate point
    zero_gap = base.copy()
    zero_gap[1, 0] = 0.0
    zero_gap[1, -1] = 0.0
    scaled_n2 = np.column_stack([zero_gap[0] * 10.0 + 5.0, zero_gap[1] * 10.0 - 2.0])
    dup_n2 = np.vstack([scaled_n2[:10], scaled_n2[9:10], scaled_n2[10:]])

    clean = infer_mod.sanitize_coords(dup_n2)
    assert clean.shape[0] == 2
    assert clean.shape[1] < dup_n2.shape[0]
    assert clean[0].min() == pytest.approx(0.0, abs=1e-6)
    assert clean[0].max() == pytest.approx(1.0, abs=1e-6)
    assert clean[0, 0] == pytest.approx(clean[0, -1], abs=1e-12)
    # Trailing-edge gap must be >= min_gap (0.002)
    assert (clean[1, -1] - clean[1, 0]) >= 0.002 - 1e-6


@pytest.mark.parametrize(
    "digits,exp_tmax,exp_cmax_sign",
    [
        ("0012", 0.12, 0),
        ("2412", 0.12, 1),
        ("4415", 0.15, 1),
        ("23012", 0.12, 1),
    ],
)
def test_generate_naca_coords_and_analyze_geometry(digits: str, exp_tmax: float, exp_cmax_sign: int) -> None:
    coords = infer_mod.generate_naca_coords(digits)
    geo = infer_mod.analyze_xpoint_geometry(coords)

    assert coords.shape[0] == 2 and coords.shape[1] >= 990
    assert coords[0].min() == pytest.approx(0.0, abs=1e-6)
    assert coords[0, 0] == pytest.approx(1.0, abs=1e-6)
    assert np.all(np.isfinite(coords))
    assert geo["t_max"] == pytest.approx(exp_tmax, abs=0.003)
    assert 0.20 < geo["x_t_max"] < 0.40
    assert geo["le_radius"] > 0.0
    if exp_cmax_sign == 0:
        assert abs(geo["c_max"]) < 1e-6
    else:
        assert geo["c_max"] > 0.01


def test_analyze_geometry_zero_thickness_le_radius_fallback() -> None:
    x = np.linspace(0.0, 1.0, 50)
    flat = np.vstack([np.concatenate([x[::-1], x[1:]]), np.zeros(99)])
    geo = infer_mod.analyze_xpoint_geometry(flat)
    assert geo["le_radius"] == 0.0


@pytest.mark.parametrize("blend_zone", [0.02, 0.0])
@pytest.mark.parametrize("eta_deg", [0.0, 8.0, -8.0])
def test_apply_flap_deflection_kinematics(blend_zone: float, eta_deg: float) -> None:
    base = infer_mod.generate_naca_coords("2412")
    flapped, hinge = infer_mod.apply_flap_deflection(base, xh=0.75, eta_deg=eta_deg, blend_zone=blend_zone)

    assert hinge.shape == (2,)
    assert hinge[0] == pytest.approx(0.75)
    assert abs(hinge[1]) < 0.03

    if eta_deg == 0.0:
        np.testing.assert_allclose(flapped, base, atol=1e-12)
    else:
        # Nose (x < 0.5) remains strictly untouched
        fwd_mask = base[0] < 0.5
        if blend_zone > 0.0:
            np.testing.assert_allclose(flapped[:, fwd_mask], base[:, fwd_mask], atol=1e-12)
        # Positive deflection rotates trailing edge downward (lower z), negative rotates upward
        te_delta_z = flapped[1, -1] - base[1, -1]
        if eta_deg > 0:
            assert te_delta_z < -0.01
        else:
            assert te_delta_z > 0.01

    # Explicit hinge z coordinate override
    _, hinge_custom = infer_mod.apply_flap_deflection(base, xh=0.70, eta_deg=5.0, zh=0.01)
    assert hinge_custom[1] == pytest.approx(0.01)


def test_make_curvature_panels_node_count_and_clustering() -> None:
    coords = infer_mod.generate_naca_coords("2412")
    x_pan, s_tgt, xs_pan = infer_mod.make_curvature_panels(coords, npanel=160)

    assert x_pan.shape == (2, 161)
    assert s_tgt.shape == (161,)
    assert xs_pan.shape == (2, 161)
    assert np.all(np.diff(s_tgt) > 0.0)

    le_idx = int(np.argmin(x_pan[0]))
    ds_le = np.hypot(x_pan[0, le_idx + 1] - x_pan[0, le_idx], x_pan[1, le_idx + 1] - x_pan[1, le_idx])
    mid_idx = le_idx + 40
    ds_mid = np.hypot(x_pan[0, mid_idx + 1] - x_pan[0, mid_idx], x_pan[1, mid_idx + 1] - x_pan[1, mid_idx])
    assert ds_le < ds_mid


def test_extract_airfoil_dna_all_input_modes(tmp_path: Path) -> None:
    # 1. NACA code
    dna_naca = infer_mod.extract_airfoil_dna(naca="2412")
    assert dna_naca["name"] == "NACA 2412"
    assert dna_naca["cst_18"].shape == (18,)
    assert dna_naca["panel_x"].shape == (2, 161)
    assert dna_naca["has_flap"] is False

    # 2. CST-18 passthrough
    dna_cst = infer_mod.extract_airfoil_dna(cst_weights=dna_naca["cst_18"])
    assert dna_cst["name"] == "CST-18 Airfoil"
    np.testing.assert_allclose(dna_cst["cst_18"], dna_naca["cst_18"], atol=1e-6)

    # 3. Direct coords array
    coords = infer_mod.generate_naca_coords("0012")
    dna_coords = infer_mod.extract_airfoil_dna(coords=coords)
    assert dna_coords["name"] == "Custom Airfoil"
    assert dna_coords["geo"]["t_max"] == pytest.approx(0.12, abs=0.003)

    # 4. Selig-style .dat file with header, blank lines, and comment
    dat_file = tmp_path / "test_foil_2412.dat"
    raw = infer_mod.generate_naca_coords("2412")
    with open(dat_file, "w") as fh:
        fh.write("Test NACA 2412 Airfoil\n\n# Comment line\n")
        for x_val, y_val in raw.T:
            fh.write(f"  {x_val:.6f}   {y_val:.6f}\n")
    dna_file = infer_mod.extract_airfoil_dna(coord_file=str(dat_file))
    assert dna_file["name"] == "test_foil_2412"
    np.testing.assert_allclose(dna_file["cst_18"], dna_naca["cst_18"], atol=1e-2)
    assert dna_file["geo"]["t_max"] == pytest.approx(dna_naca["geo"]["t_max"], abs=1e-4)
    assert dna_file["geo"]["c_max"] == pytest.approx(dna_naca["geo"]["c_max"], abs=2e-4)

    # 5. Flap hinge location specified with 0 deg deflection populates xzhinge without activating flap
    dna_hinge_zero = infer_mod.extract_airfoil_dna(naca="2412", flap_hinge_x=0.75, flap_deflection_deg=0.0)
    assert dna_hinge_zero["has_flap"] is False
    assert dna_hinge_zero["xzhinge"] is not None
    assert dna_hinge_zero["xzhinge"][0] == pytest.approx(0.75)


def test_extract_airfoil_dna_nonzero_flap_produces_finite_geometry() -> None:
    dna = infer_mod.extract_airfoil_dna(naca="2412", flap_hinge_x=0.75, flap_deflection_deg=5.0)
    assert dna["has_flap"] is True
    assert np.isfinite(dna["geo"]["t_max"])
    assert np.isfinite(dna["geo"]["c_max"])


def test_build_55d_features_shape_clamping_and_kt_branch() -> None:
    dna = infer_mod.extract_airfoil_dna(naca="2412")
    n = 4
    cst = np.tile(dna["cst_18"], (n, 1))
    alpha = np.array([-4.0, 0.0, 4.0, 12.0], dtype=np.float32)
    re = np.array([1e2, 5e5, 1e6, 5e6], dtype=np.float32)  # 1e2 tests Re_safe >= 1e4 clamping
    mach = np.array([0.0, 0.15, 0.5, 1.05], dtype=np.float32)  # 1.05 tests KT_b clamping

    f_default = infer_mod.build_55d_features(
        cst, alpha, re, mach,
        np.full(n, 9.0), np.full(n, 1.0), np.full(n, 1.0),
        np.full(n, dna["geo"]["t_max"]), np.full(n, dna["geo"]["x_t_max"]),
        np.full(n, dna["geo"]["c_max"]), np.full(n, dna["geo"]["x_c_max"]),
        np.full(n, dna["geo"]["le_radius"]),
        kt_l_squared_denom=False,
    )
    f_sq = infer_mod.build_55d_features(
        cst, alpha, re, mach,
        np.full(n, 9.0), np.full(n, 1.0), np.full(n, 1.0),
        np.full(n, dna["geo"]["t_max"]), np.full(n, dna["geo"]["x_t_max"]),
        np.full(n, dna["geo"]["c_max"]), np.full(n, dna["geo"]["x_c_max"]),
        np.full(n, dna["geo"]["le_radius"]),
        kt_l_squared_denom=True,
    )

    assert f_default.shape == (n, 55)
    assert f_default.dtype == np.float32
    assert np.all(np.isfinite(f_default))
    # Only index 32 (KT_l) differs when Mach > 0
    diff_cols = np.where(np.max(np.abs(f_default - f_sq), axis=0) > 0)[0]
    assert diff_cols.tolist() == [32]
    # Re=1e2 clamped to 1e4 -> log10(Re_safe) == 4.0 at column 22
    assert f_default[0, 22] == pytest.approx(4.0, abs=1e-6)


def test_shared_geometry_and_feature_parity_between_infer_and_super() -> None:
    dna_i = infer_mod.extract_airfoil_dna(naca="4415")
    dna_s = super_mod.extract_airfoil_dna(naca="4415")

    np.testing.assert_allclose(dna_i["cst_18"], dna_s["cst_18"], atol=1e-7)
    np.testing.assert_allclose(dna_i["panel_x"], dna_s["panel_x"], atol=1e-7)
    for k in dna_i["geo"]:
        assert dna_i["geo"][k] == pytest.approx(dna_s["geo"][k], rel=1e-7)

    a = np.array([-2.0, 3.0, 8.0], dtype=np.float32)
    x_i = infer_mod.AeroMoE_NetPredictor._build_batch_55d(
        dna_i["cst_18"], a, 2e6, 0.25, 9.0, 0.8, 0.9, dna_i["geo"]
    )
    x_s = super_mod.AeroMoE_NetSuperPredictorNP._build_batch_55d(
        dna_s["cst_18"], a, 2e6, 0.25, 9.0, 0.8, 0.9, dna_s["geo"]
    )
    np.testing.assert_allclose(x_i, x_s, atol=1e-7)
