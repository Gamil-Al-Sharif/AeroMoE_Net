#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
==============================================================================
FILE: tests/test_super_engine_and_optimizer.py
PROJECT: AeroMoE_Net Deep Aerodynamic Solver (Test Suite)
DEVELOPER: Gamil Abdullah Al-Sharif & Yahya Abdullah Al-Wazir
DEPARTMENT: Mechanical Engineering, Sana'a, Yemen
CONTACT: mely104haja@gmail.com
DESCRIPTION: Tests for float64 super-predictor, three-regime symmetry,
             transonic buffet/tuck, and CST-18 shape optimizer.
==============================================================================
"""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import AeroMoE_Net_super_engine_np as super_mod


def test_unified_net_lazy_float64_caching_and_precision_parity(
    super_pred_128_npz: super_mod.AeroMoE_NetSuperPredictorNP,
) -> None:
    _, net, _ = super_pred_128_npz.models[0]
    dna = super_mod.extract_airfoil_dna(naca="2412")
    x_55 = super_pred_128_npz._build_batch_55d(
        dna["cst_18"], np.array([0.0, 4.0], dtype=np.float32), 2e6, 0.15, 9.0, 1.0, 1.0, dna["geo"]
    )
    x_norm = np.tanh(((x_55 - super_pred_128_npz.X_mean) / super_pred_128_npz.X_std) / 12.0) * 12.0

    sca_32, lv_32, arr_32, g_32 = net.forward(x_norm, use_float64=False)
    sca_64, lv_64, arr_64, g_64 = net.forward(x_norm.astype(np.float64), use_float64=True)

    assert net.w64 is not None
    assert sca_32.dtype == np.float32 and sca_64.dtype == np.float64
    np.testing.assert_allclose(sca_32, sca_64, atol=1e-5)
    np.testing.assert_allclose(lv_32, lv_64, atol=1e-5)
    np.testing.assert_allclose(arr_32, arr_64, atol=1e-4)
    np.testing.assert_allclose(g_32, g_64, atol=1e-6)


def test_super_predictor_errors_and_precomputed_dna(
    models_dir: Path, super_pred_128_npz: super_mod.AeroMoE_NetSuperPredictorNP
) -> None:
    with pytest.raises(ValueError, match="Unknown model_type"):
        super_mod.AeroMoE_NetSuperPredictorNP(model_type="999", models_dir=str(models_dir))

    with pytest.raises(FileNotFoundError):
        super_mod.AeroMoE_NetSuperPredictorNP(model_type="128", models_dir=str(models_dir / "missing"))

    assert super_mod.AeroMoE_NetSuperPredictorNP.solve is super_mod.AeroMoE_NetSuperPredictorNP.solve_super
    assert super_pred_128_npz.solve == super_pred_128_npz.solve_super

    dna = super_mod.extract_airfoil_dna(naca="2412")
    r_fresh = super_pred_128_npz.solve_super(alpha=[1.0, 5.0], naca="2412", Re=2e6, Mach=0.15)
    r_reuse = super_pred_128_npz.solve_super(alpha=[1.0, 5.0], dna=dna, Re=2e6, Mach=0.15)

    np.testing.assert_allclose(r_fresh["Cl"], r_reuse["Cl"], atol=1e-7)
    np.testing.assert_allclose(r_fresh["Cd"], r_reuse["Cd"], atol=1e-7)
    np.testing.assert_allclose(r_fresh["Cm"], r_reuse["Cm"], atol=1e-7)


def test_three_regime_camber_canonical_symmetry_involution(
    super_pred_128_npz: super_mod.AeroMoE_NetSuperPredictorNP,
) -> None:
    # Regime 1: |c_max| < 0.004 (NACA 0012 symmetric)
    r_0012 = super_pred_128_npz.solve_super(
        alpha=[-5.0, 0.0, 5.0], naca="0012", Re=3e6, Mach=0.15, enforce_symmetry=True
    )
    assert r_0012["Cl"][1] == pytest.approx(0.0, abs=1e-5)
    assert r_0012["Cm"][1] == pytest.approx(0.0, abs=1e-5)
    assert r_0012["Cl"][0] == pytest.approx(-r_0012["Cl"][2], abs=1e-5)
    assert r_0012["Cd"][0] == pytest.approx(r_0012["Cd"][2], rel=1e-5)

    # Regime 2 (c_max <= -0.004) vs Regime 3 (c_max >= 0.004):
    # Inverted NACA 4412 at -alpha must exactly mirror upright NACA 4412 at +alpha
    coords_up = super_mod.generate_naca_coords("4412")
    coords_inv = np.vstack([coords_up[0], -coords_up[1]])
    dna_inv = super_mod.extract_airfoil_dna(coords=coords_inv)
    assert dna_inv["geo"]["c_max"] <= -0.004

    r_up = super_pred_128_npz.solve_super(
        alpha=[2.0, 6.0], coords=coords_up, Re=3e6, Mach=0.15, xtr_up=0.7, xtr_lo=0.9, enforce_symmetry=True
    )
    r_inv = super_pred_128_npz.solve_super(
        alpha=[-2.0, -6.0], coords=coords_inv, Re=3e6, Mach=0.15, xtr_up=0.9, xtr_lo=0.7, enforce_symmetry=True
    )

    np.testing.assert_allclose(r_inv["Cl"], -r_up["Cl"], atol=1e-4)
    np.testing.assert_allclose(r_inv["Cd"], r_up["Cd"], rtol=1e-4)
    np.testing.assert_allclose(r_inv["Cm"], -r_up["Cm"], atol=1e-4)
    np.testing.assert_allclose(r_inv["Xtr_up"], r_up["Xtr_lo"], atol=1e-4)
    np.testing.assert_allclose(r_inv["Xtr_lo"], r_up["Xtr_up"], atol=1e-4)
    np.testing.assert_allclose(r_inv["ue_upper"], r_up["ue_lower"], rtol=1e-3)
    np.testing.assert_allclose(r_inv["H_upper"], r_up["H_lower"], rtol=1e-3)


def test_super_transonic_wave_drag_buffet_and_360_stall(
    super_pred_ensemble: super_mod.AeroMoE_NetSuperPredictorNP,
) -> None:
    # Transonic wave drag, buffet knock, Mach tuck, and confidence drop
    r_sub = super_pred_ensemble.solve_super(alpha=2.0, naca="2412", Re=6e6, Mach=0.20, include_transonic_wave_drag=True)
    r_nowave = super_pred_ensemble.solve_super(alpha=2.0, naca="2412", Re=6e6, Mach=0.88, include_transonic_wave_drag=False)
    r_trans = super_pred_ensemble.solve_super(alpha=2.0, naca="2412", Re=6e6, Mach=0.88, include_transonic_wave_drag=True)

    pg_ratio = np.sqrt(1.0 - 0.70 ** 2) / np.sqrt(1.0 - 0.88 ** 2)
    assert r_sub["cp_sonic"] is not None
    assert r_trans["Cd"][0] > r_nowave["Cd"][0]
    assert r_trans["Cl"][0] < r_nowave["Cl"][0] * pg_ratio  # buffet knock attenuates PG-scaled lift past Mach_dd + 0.04
    assert r_trans["Cm"][0] < r_nowave["Cm"][0] * pg_ratio  # Mach tuck shifts pitching moment negative
    assert r_trans["analysis_confidence"][0] < r_sub["analysis_confidence"][0]

    # Mach == 0 incompressible cp branch
    r_m0 = super_pred_ensemble.solve_super(alpha=2.0, naca="2412", Mach=0.0)
    assert r_m0["cp_sonic"] is None
    np.testing.assert_allclose(r_m0["cp_upper"], 1.0 - r_m0["ue_upper"] ** 2, rtol=1e-5)

    # 360-degree post-stall fusion
    r_360 = super_pred_ensemble.solve_super(
        alpha=[0.0, 45.0, 90.0, 180.0], naca="0012", Re=1e6, Mach=0.10, include_360_deg_effects=True
    )
    assert r_360["Cd"][2] > 1.5
    assert abs(r_360["Cl"][2]) < 0.05
    assert abs(r_360["Cl"][3]) < 0.05


def test_optimizer_batched_eval_64_and_finite_diff_gradient_stability(
    super_pred_128_npz: super_mod.AeroMoE_NetSuperPredictorNP,
) -> None:
    opt = super_mod.NumPyAeroMoE_NetOptimizer(super_pred_128_npz)
    dna = super_mod.extract_airfoil_dna(naca="2412")
    cst_0 = dna["cst_18"].astype(np.float64)

    cst_batch = np.tile(cst_0, (3, 1))
    cst_batch[1, :16] += 0.02
    cst_batch[2, :16] -= 0.02
    alphas_batch = np.tile(np.array([2.0, 5.0], dtype=np.float64), (3, 1))
    re_vec = np.array([1.2e6, 0.9e6], dtype=np.float64)

    out = opt._batched_eval_64(cst_batch, alphas_batch, re_vec, Mach_val=0.10)
    assert set(out.keys()) == {"Cl", "Cd", "Cm", "thick_prof", "y_up", "y_lo", "wiggliness", "ood_pen"}
    assert out["Cl"].shape == (3, 2)
    assert out["thick_prof"].shape == (3, 250)
    assert out["wiggliness"].shape == (3,)
    assert out["ood_pen"].shape == (3,)
    assert out["Cl"].dtype == np.float64
    assert np.all(np.isfinite(out["Cl"])) and np.all(np.isfinite(out["Cd"]))

    # Verify float64 central-difference gradients remain consistent between eps=1e-6 and eps=5e-7
    def loss_fn(th: np.ndarray) -> np.ndarray:
        c18 = np.hstack([th[:, :16], np.tile(cst_0[16:18], (len(th), 1))])
        ev = opt._batched_eval_64(c18, th[:, 16:], re_vec, Mach_val=0.10)
        return np.mean(ev["Cd"], axis=1) * 1e4 + 100.0 * np.sum((ev["Cl"] - 0.7) ** 2, axis=1)

    th0 = np.concatenate([cst_0[:16], np.array([3.0, 6.0], dtype=np.float64)])
    d_vars = len(th0)
    g1 = (loss_fn(np.vstack([th0 + np.eye(d_vars) * 1e-6])) - loss_fn(np.vstack([th0 - np.eye(d_vars) * 1e-6]))) / 2e-6
    g2 = (loss_fn(np.vstack([th0 + np.eye(d_vars) * 5e-7])) - loss_fn(np.vstack([th0 - np.eye(d_vars) * 5e-7]))) / 1e-6
    np.testing.assert_allclose(g1, g2, rtol=1e-5, atol=1e-6)


def test_optimizer_optimize_airfoil_respects_constraints(
    super_pred_128_npz: super_mod.AeroMoE_NetSuperPredictorNP,
) -> None:
    opt = super_mod.NumPyAeroMoE_NetOptimizer(super_pred_128_npz)
    res = opt.optimize_airfoil(
        init_naca="2412",
        target_cls=(0.6, 0.8, 1.0),
        cl_weights=(5.0, 7.0, 9.0),
        Re_base=1.0e6,
        Mach=0.10,
        cm_min=-0.133,
        main_spar_xc=0.33,
        main_spar_tc=0.120,
        rear_spar_xc=0.90,
        rear_spar_tc=0.014,
        steps=40,
        lr=0.0025,
    )

    expected_keys = {
        "cst_init", "cst_opt", "alphas_opt", "target_cls",
        "achieved_cls", "achieved_cds", "achieved_cms",
        "x_grid", "y_up_init", "y_lo_init", "y_up_opt", "y_lo_opt",
        "main_spar_tc", "rear_spar_tc", "elapsed_s",
    }
    assert set(res.keys()) == expected_keys
    assert res["cst_opt"].shape == (18,)
    assert res["alphas_opt"].shape == (3,)
    assert res["x_grid"].shape == (250,)
    assert res["elapsed_s"] > 0.0

    # Target Cls tracked closely and structural/moment bounds maintained
    np.testing.assert_allclose(res["achieved_cls"], res["target_cls"], atol=0.05)
    assert np.all(res["achieved_cds"] > 0.0)
    assert np.all(res["achieved_cms"] >= -0.140)
    assert res["main_spar_tc"] >= 0.118
    assert res["rear_spar_tc"] >= 0.013
    thickness = res["y_up_opt"] - res["y_lo_opt"]
    interior = (res["x_grid"] >= 0.02) & (res["x_grid"] <= 0.98)
    assert np.all(thickness > 0.0)
    assert np.all(thickness[interior] > 0.005)


def test_super_engine_main_script_runs(project_root: Path) -> None:
    proc = subprocess.run(
        [sys.executable, "-B", str(project_root / "AeroMoE_Net_super_engine_np.py")],
        cwd=str(project_root),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr
    assert "AEROMOE_NET PURE-NUMPY SUPER-ENGINE" in proc.stdout
    assert "NACA 2412 @ alpha=2.0 deg:" in proc.stdout
