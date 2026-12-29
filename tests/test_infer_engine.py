#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
==============================================================================
FILE: tests/test_infer_engine.py
PROJECT: AeroMoE_Net Deep Aerodynamic Solver (Test Suite)
DEVELOPER: Gamil Abdullah Al-Sharif & Yahya Abdullah Al-Wazir
DEPARTMENT: Mechanical Engineering, Sana'a, Yemen
CONTACT: mely104haja@gmail.com
DESCRIPTION: Tests for pure-NumPy inference engine, boundary-layer closures,
             symmetry, transonic/360 physics, exports, plots, and CLI.
==============================================================================
"""

import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import AeroMoE_Net_infer_np as infer_mod


def _make_synthetic_weights(d_model: int = 32, use_xtr_mask: bool = False) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(42)
    conv_ch = 32
    sp_ch = (conv_ch - 4) if use_xtr_mask else (conv_ch - 2)
    w: dict[str, np.ndarray] = {
        "stem_0_weight": rng.normal(0.0, 0.05, (d_model, 55)).astype(np.float32),
        "stem_0_bias": np.zeros(d_model, dtype=np.float32),
        "trunk_norm_weight": np.ones(d_model, dtype=np.float32),
        "trunk_norm_bias": np.zeros(d_model, dtype=np.float32),
        "scalar_head_0_weight": rng.normal(0.0, 0.05, (d_model, d_model)).astype(np.float32),
        "scalar_head_0_bias": np.zeros(d_model, dtype=np.float32),
        "scalar_head_2_weight": rng.normal(0.0, 0.05, (12, d_model)).astype(np.float32),
        "scalar_head_2_bias": np.zeros(12, dtype=np.float32),
        "spatial_global_base_weight": rng.normal(0.0, 0.05, (384, d_model)).astype(np.float32),
        "spatial_global_base_bias": np.zeros(384, dtype=np.float32),
        "spatial_proj_weight": rng.normal(0.0, 0.05, (sp_ch * 64, d_model)).astype(np.float32),
        "spatial_proj_bias": np.zeros(sp_ch * 64, dtype=np.float32),
        "spatial_conv_2_weight": np.ones(conv_ch, dtype=np.float32),
        "spatial_conv_2_bias": np.zeros(conv_ch, dtype=np.float32),
        "spatial_conv_4_weight": rng.normal(0.0, 0.05, (6, conv_ch, 3)).astype(np.float32),
        "spatial_conv_4_bias": np.zeros(6, dtype=np.float32),
    }
    for b in range(3):
        p = f"moe_blocks_{b}"
        w.update({
            f"{p}_norm_weight": np.ones(d_model, dtype=np.float32),
            f"{p}_norm_bias": np.zeros(d_model, dtype=np.float32),
            f"{p}_gate_0_weight": rng.normal(0.0, 0.05, (64, 55)).astype(np.float32),
            f"{p}_gate_0_bias": np.zeros(64, dtype=np.float32),
            f"{p}_gate_2_weight": rng.normal(0.0, 0.05, (4, 64)).astype(np.float32),
            f"{p}_gate_2_bias": np.zeros(4, dtype=np.float32),
            f"{p}_fc1_weight": rng.normal(0.0, 0.05, (4 * d_model, d_model)).astype(np.float32),
            f"{p}_fc1_bias": np.zeros(4 * d_model, dtype=np.float32),
            f"{p}_fc2_weight": rng.normal(0.0, 0.05, (d_model, 4 * d_model)).astype(np.float32),
            f"{p}_fc2_bias": np.zeros(d_model, dtype=np.float32),
        })
    for c in range(2):
        p = f"spatial_conv_{c}"
        w.update({
            f"{p}_norm_weight": np.ones(conv_ch, dtype=np.float32),
            f"{p}_norm_bias": np.zeros(conv_ch, dtype=np.float32),
            f"{p}_dw_conv_weight": rng.normal(0.0, 0.05, (conv_ch, 1, 5)).astype(np.float32),
            f"{p}_dw_conv_bias": np.zeros(conv_ch, dtype=np.float32),
            f"{p}_pw_conv1_weight": rng.normal(0.0, 0.05, (conv_ch, conv_ch, 1)).astype(np.float32),
            f"{p}_pw_conv1_bias": np.zeros(conv_ch, dtype=np.float32),
            f"{p}_pw_conv2_weight": rng.normal(0.0, 0.05, (conv_ch, conv_ch, 1)).astype(np.float32),
            f"{p}_pw_conv2_bias": np.zeros(conv_ch, dtype=np.float32),
        })
    return w


def test_math_primitives_and_norms() -> None:
    x = np.array([[-100.0, 0.0, 2.0, 100.0]], dtype=np.float32)
    s = infer_mod._silu(x)
    assert s[0, 0] == pytest.approx(0.0, abs=1e-6)
    assert s[0, 1] == pytest.approx(0.0, abs=1e-7)
    assert s[0, 2] == pytest.approx(2.0 / (1.0 + np.exp(-2.0)), rel=1e-6)
    assert np.all(np.isfinite(s))

    sig = infer_mod._sigmoid(x)
    assert np.all((sig > 0.0) & (sig < 1.0)) or (sig[0, 0] >= 0.0 and sig[0, -1] <= 1.0)
    assert sig[0, 1] == pytest.approx(0.5, abs=1e-7)

    sm = infer_mod._softmax(np.array([[1.0, 2.0, 3.0]], dtype=np.float32))
    sm_shifted = infer_mod._softmax(np.array([[1001.0, 1002.0, 1003.0]], dtype=np.float32))
    assert np.sum(sm) == pytest.approx(1.0, abs=1e-6)
    np.testing.assert_allclose(sm, sm_shifted, atol=1e-6)

    ln_in = np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float32)
    ln_out = infer_mod._layer_norm(ln_in, np.ones(4, dtype=np.float32), np.zeros(4, dtype=np.float32))
    assert np.mean(ln_out) == pytest.approx(0.0, abs=1e-6)
    assert np.var(ln_out) == pytest.approx(1.0, abs=1e-4)

    gn_in = np.arange(2 * 16 * 8, dtype=np.float32).reshape(2, 16, 8)
    gn_out = infer_mod._group_norm(gn_in, np.ones(16, dtype=np.float32), np.zeros(16, dtype=np.float32), num_groups=8)
    gn_grouped = gn_out.reshape(2, 8, 2, 8)
    np.testing.assert_allclose(np.mean(gn_grouped, axis=(2, 3)), 0.0, atol=1e-5)
    np.testing.assert_allclose(np.var(gn_grouped, axis=(2, 3)), 1.0, atol=1e-3)


@pytest.mark.parametrize("use_xtr_mask", [False, True])
def test_unified_net_np_c2_and_c4_autodetect(use_xtr_mask: bool) -> None:
    w = _make_synthetic_weights(d_model=32, use_xtr_mask=use_xtr_mask)
    net = infer_mod.UnifiedAeroMoE_NetNP(w, d_model=32)
    assert net.use_xtr_grid_mask is use_xtr_mask

    x = np.random.default_rng(7).normal(0.0, 1.0, (5, 55)).astype(np.float32)
    pred_sca, log_var_sca, pred_arr, gate_probs = net.forward(x)

    assert pred_sca.shape == (5, 6)
    assert log_var_sca.shape == (5, 6)
    assert pred_arr.shape == (5, 384)
    assert gate_probs.shape == (5, 3, 4)
    assert np.all(log_var_sca >= -6.0) and np.all(log_var_sca <= 3.0)
    np.testing.assert_allclose(np.sum(gate_probs, axis=-1), 1.0, atol=1e-6)


def test_skin_friction_and_flap_hinge_moment_helpers() -> None:
    xc = infer_mod._XN_64
    H = np.full((2, 64), 2.4, dtype=np.float32)
    H[1, :] = 6.2  # triggers Hk >= 5.5 branch in laminar Cf
    Re_th = np.full((2, 64), 400.0, dtype=np.float32)
    Ue = np.full((2, 64), 1.1, dtype=np.float32)
    Mach = np.array([0.0, 0.3], dtype=np.float32)
    xtr = np.array([0.3, 0.7], dtype=np.float32)

    cf = infer_mod.compute_local_cf_distribution(H, Re_th, Ue, Mach, xc, xtr)
    assert cf.shape == (2, 64)
    assert np.all(np.isfinite(cf))

    dna_no_hinge = infer_mod.extract_airfoil_dna(naca="2412")
    cp_u = np.full((2, 64), -0.6, dtype=np.float32)
    cp_l = np.full((2, 64), 0.3, dtype=np.float32)
    ch_zero = infer_mod.compute_flap_hinge_moment(dna_no_hinge["panel_x"], None, cp_u, cp_l)
    np.testing.assert_array_equal(ch_zero, np.zeros(2, dtype=np.float32))

    dna_hinge = infer_mod.extract_airfoil_dna(naca="2412", flap_hinge_x=0.75, flap_deflection_deg=0.0)
    ch_val = infer_mod.compute_flap_hinge_moment(dna_hinge["panel_x"], dna_hinge["xzhinge"], cp_u, cp_l)
    assert ch_val.shape == (2,)
    assert np.all(np.isfinite(ch_val))
    assert np.all(ch_val != 0.0)
    assert ch_val[0] == pytest.approx(ch_val[1], rel=1e-6)


def test_predictor_error_handling_and_model_resolution(models_dir: Path) -> None:
    with pytest.raises(ValueError, match="Unknown model_type"):
        infer_mod.AeroMoE_NetPredictor(model_type="999", models_dir=str(models_dir))

    with pytest.raises(FileNotFoundError):
        infer_mod.AeroMoE_NetPredictor(model_type="128", models_dir=str(models_dir / "nonexistent"))

    pred_128 = infer_mod.AeroMoE_NetPredictor(model_type="128", models_dir=str(models_dir))
    assert pred_128.models[0][0] == 128
    res = pred_128.solve(alpha=2.0, naca="2412")
    assert np.isfinite(res["Cl"][0])


def test_ensemble_exact_weighted_average(
    pred_128_npz: infer_mod.AeroMoE_NetPredictor,
    pred_256_npz: infer_mod.AeroMoE_NetPredictor,
    pred_512_npz: infer_mod.AeroMoE_NetPredictor,
    pred_ensemble_npz: infer_mod.AeroMoE_NetPredictor,
) -> None:
    dna = infer_mod.extract_airfoil_dna(naca="2412")
    x_55 = pred_ensemble_npz._build_batch_55d(
        dna["cst_18"], np.array([2.0, 6.0], dtype=np.float32), 2e6, 0.15, 9.0, 1.0, 1.0, dna["geo"]
    )
    sca_128, _, arr_128, g_128 = pred_128_npz.predict_raw_55d(x_55)
    sca_256, _, arr_256, g_256 = pred_256_npz.predict_raw_55d(x_55)
    sca_512, _, arr_512, g_512 = pred_512_npz.predict_raw_55d(x_55)
    sca_ens, std_ens, arr_ens, g_ens = pred_ensemble_npz.predict_raw_55d(x_55)

    np.testing.assert_allclose(sca_ens, 0.50 * sca_512 + 0.30 * sca_256 + 0.20 * sca_128, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(arr_ens, 0.50 * arr_512 + 0.30 * arr_256 + 0.20 * arr_128, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(g_ens, 0.50 * g_512 + 0.30 * g_256 + 0.20 * g_128, rtol=1e-5, atol=1e-5)
    assert np.all(std_ens > 0.0)


def test_solve_schema_symmetry_physics_and_identities(pred_128_npz: infer_mod.AeroMoE_NetPredictor) -> None:
    # 1. Symmetric NACA 0012 antisymmetry under enforce_symmetry=True
    res_sym = pred_128_npz.solve(
        alpha=[-6.0, 0.0, 6.0, 366.0],  # 366.0 wraps to 6.0
        Re=2.0e6,
        Mach=0.15,
        Ncrit=9.0,
        xtr_up=0.85,
        xtr_lo=0.85,
        naca="0012",
        enforce_symmetry=True,
    )
    expected_keys = {
        "airfoil_name", "model_type", "elapsed_ms", "Re", "Mach", "Ncrit",
        "xtr_trip_up", "xtr_trip_lo", "dna", "alpha", "analysis_confidence",
        "mach_crit", "mach_dd", "Cpmin_0", "Cpmin", "Cl", "Cl_std", "Cd", "Cd_counts",
        "Cd_std", "Cdf", "Cdp", "Cm", "Cm_std", "Ch", "L_D", "Y0_eff",
        "Xtr_up", "Xtr_up_std", "Xtr_lo", "Xtr_lo_std", "x_c",
        "ue_upper", "ue_lower", "cp_upper", "cp_lower", "cp_sonic",
        "theta_upper", "theta_lower", "dstar_upper", "dstar_lower",
        "H_upper", "H_lower", "Re_theta_upper", "Re_theta_lower",
        "cf_upper", "cf_lower", "gate_probs", "raw_pred_sca", "raw_pred_arr",
    }
    assert expected_keys.issubset(res_sym.keys())
    assert infer_mod.AeroMoE_NetPredictor.solve_super is infer_mod.AeroMoE_NetPredictor.solve
    assert pred_128_npz.solve_super == pred_128_npz.solve

    assert res_sym["Cl"][1] == pytest.approx(0.0, abs=1e-5)
    assert res_sym["Cm"][1] == pytest.approx(0.0, abs=1e-5)
    assert res_sym["Cl"][0] == pytest.approx(-res_sym["Cl"][2], abs=1e-5)
    assert res_sym["Cd"][0] == pytest.approx(res_sym["Cd"][2], rel=1e-5)
    assert res_sym["Cm"][0] == pytest.approx(-res_sym["Cm"][2], abs=1e-5)
    assert res_sym["Xtr_up"][0] == pytest.approx(res_sym["Xtr_lo"][2], abs=1e-5)
    # 366 deg wrapped to 6 deg
    assert res_sym["Cl"][3] == pytest.approx(res_sym["Cl"][2], abs=1e-6)
    assert res_sym["cp_sonic"] is not None

    # Physical identities across all points and 64 cosine nodes
    np.testing.assert_allclose(res_sym["Cdp"] + res_sym["Cdf"], res_sym["Cd"], rtol=1e-5)
    np.testing.assert_allclose(res_sym["Cd_counts"], res_sym["Cd"] * 1e4, rtol=1e-5)
    np.testing.assert_allclose(res_sym["dstar_upper"], res_sym["H_upper"] * res_sym["theta_upper"], rtol=1e-5)
    np.testing.assert_allclose(res_sym["dstar_lower"], res_sym["H_lower"] * res_sym["theta_lower"], rtol=1e-5)
    np.testing.assert_allclose(res_sym["L_D"], res_sym["Cl"] / np.maximum(res_sym["Cd"], 1e-6), rtol=1e-5)
    assert np.all((res_sym["analysis_confidence"] >= 0.0) & (res_sym["analysis_confidence"] <= 1.0))
    assert np.all(res_sym["Xtr_up"] <= 0.85 + 1e-6)
    assert np.all(res_sym["Xtr_lo"] <= 0.85 + 1e-6)

    # 2. Enforce symmetry off on NACA 0012
    res_nosym = pred_128_npz.solve(alpha=0.0, naca="0012", enforce_symmetry=False)
    assert np.isfinite(res_nosym["Cl"][0])

    # 3. Transonic wave drag & Mach > Mach_core (0.70) branch
    res_low_m = pred_128_npz.solve(alpha=2.0, naca="2412", Mach=0.0, include_transonic_wave_drag=True)
    res_nowave = pred_128_npz.solve(alpha=2.0, naca="2412", Mach=0.85, include_transonic_wave_drag=False)
    res_wave = pred_128_npz.solve(alpha=2.0, naca="2412", Mach=0.85, include_transonic_wave_drag=True)
    assert res_low_m["cp_sonic"] is None
    assert res_wave["cp_sonic"] is not None
    assert res_wave["Cd"][0] > res_nowave["Cd"][0]
    assert abs(res_wave["Cl"][0]) > abs(res_nowave["Cl"][0])

    # 4. 360-degree post-stall blending (alpha=90 and 180 deg)
    res_stall = pred_128_npz.solve(alpha=[0.0, 45.0, 90.0, 180.0], naca="0012", include_360_deg_effects=True)
    assert res_stall["Cd"][2] > 1.5
    assert abs(res_stall["Cl"][2]) < 0.05


def test_reporting_export_and_plotting(
    pred_128_npz: infer_mod.AeroMoE_NetPredictor, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    res_single = pred_128_npz.solve(alpha=4.0, naca="2412", Mach=0.20, flap_hinge_x=0.75, flap_deflection_deg=0.0)
    infer_mod.print_solution_report(res_single)
    out_single = capsys.readouterr().out
    assert "AEROMOE_NET DEEP AERODYNAMIC SOLVER" in out_single
    assert "Flap Hinge Moment" in out_single

    csv_single = tmp_path / "single.csv"
    infer_mod.export_solution(res_single, str(csv_single))
    rows_single = list(csv.reader(open(csv_single, newline="")))
    assert rows_single[0][0].startswith("# AeroMoE_Net Deep Solver Export")
    assert rows_single[1][0] == "x_c"
    assert len(rows_single) == 2 + 64

    png_single = tmp_path / "single.png"
    # Exercise flap visualization overlay branch with valid geometry
    res_single_flap_vis = dict(res_single)
    res_single_flap_vis["dna"] = dict(res_single["dna"], has_flap=True, flap_deflection_deg=0.0)
    infer_mod.plot_solution(res_single_flap_vis, idx=0, save_path=str(png_single), show=False)
    assert png_single.is_file() and png_single.stat().st_size > 10_000

    res_polar = pred_128_npz.solve(alpha=[-2.0, 0.0, 4.0, 8.0], naca="2412", flap_hinge_x=0.75, flap_deflection_deg=0.0)
    infer_mod.print_solution_report(res_polar)
    out_polar = capsys.readouterr().out
    assert "Ch_Flap" in out_polar

    csv_polar = tmp_path / "polar.csv"
    json_polar = tmp_path / "polar.json"
    infer_mod.export_solution(res_polar, str(csv_polar))
    infer_mod.export_solution(res_polar, str(json_polar))

    rows_polar = list(csv.reader(open(csv_polar, newline="")))
    assert rows_polar[1] == ["alpha", "Cl", "Cd", "Cd_counts", "Cdp", "Cdf", "Cm", "Ch", "L_D", "Xtr_up", "Xtr_lo"]
    assert len(rows_polar) == 2 + 4

    payload = json.loads(json_polar.read_text())
    assert payload["airfoil"] == "NACA 2412"
    assert len(payload["Cl"]) == 4

    png_polar = tmp_path / "polar.png"
    infer_mod.plot_solution(res_polar, idx=None, save_path=str(png_polar), show=False)
    assert png_polar.is_file() and png_polar.stat().st_size > 10_000


def test_infer_cli_entrypoint_end_to_end(project_root: Path, tmp_path: Path) -> None:
    export_file = tmp_path / "cli_out.csv"
    plot_file = tmp_path / "cli_plot.png"
    proc = subprocess.run(
        [
            sys.executable, "-B", str(project_root / "AeroMoE_Net_infer_np.py"),
            "-m", "128", "-n", "2412",
            "--aseq", "0", "4", "2",
            "--export", str(export_file),
            "--save-plot", str(plot_file),
            "--no-plot",
        ],
        cwd=str(project_root),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr
    assert "AEROMOE_NET DEEP AERODYNAMIC SOLVER" in proc.stdout
    assert export_file.is_file()
    assert plot_file.is_file()
