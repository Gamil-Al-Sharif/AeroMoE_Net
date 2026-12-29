#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
==============================================================================
FILE: tests/test_qa_beta_parameter_ranges.py
PROJECT: AeroMoE_Net Deep Aerodynamic Solver (Beta / QA Stress Suite)
DEVELOPER: Gamil Abdullah Al-Sharif & Yahya Abdullah Al-Wazir
DEPARTMENT: Mechanical Engineering, Sana'a, Yemen
CONTACT: mely104haja@gmail.com
DESCRIPTION: Exhaustive Beta-Testing & Quality Assurance (QA) suite covering
             full physical and boundary parameter ranges across geometry,
             Reynolds/Mach/Ncrit/transition/360-alpha sweeps, flap edge cases,
             model consistency, optimizer regimes, and file/CLI I/O.
==============================================================================
"""

import csv
import sys
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

import AeroMoE_Net_infer_np as infer_mod
import AeroMoE_Net_super_engine_np as super_mod
import compare_airfoils_xfoil as cmp_mod
from aeromoe_net.validation import AeroMoEValidationError


# ------------------------------------------------------------------------------
# 1. GEOMETRY & AIRFOIL PARAMETER RANGES
# ------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "naca_code,min_t,max_t",
    [
        ("0006", 0.057, 0.063),
        ("0009", 0.087, 0.093),
        ("0012", 0.117, 0.123),
        ("0018", 0.177, 0.183),
        ("0024", 0.237, 0.243),
        ("1408", 0.077, 0.083),
        ("2412", 0.117, 0.123),
        ("4412", 0.117, 0.123),
        ("6412", 0.117, 0.123),
        ("21012", 0.117, 0.123),
        ("22012", 0.117, 0.123),
        ("23012", 0.117, 0.123),
        ("24012", 0.117, 0.123),
        ("25012", 0.117, 0.123),
        ("0000", 0.001, 0.005),  # blunt TE enforcement creates >= 0.002 gap
    ],
)
def test_qa_naca_4_and_5_digit_family_matrix(
    pred_128_npz: infer_mod.AeroMoE_NetPredictor, naca_code: str, min_t: float, max_t: float
) -> None:
    res = pred_128_npz.solve(alpha=2.0, Re=2e6, Mach=0.15, naca=naca_code)
    t_max = res["dna"]["geo"]["t_max"]
    assert min_t <= t_max <= max_t
    assert np.isfinite(res["Cl"][0]) and np.isfinite(res["Cd"][0]) and np.isfinite(res["Cm"][0])
    assert res["Cd"][0] > 0.0


def test_qa_camber_lift_monotonicity_and_naca_validation_edge_cases(
    pred_128_npz: infer_mod.AeroMoE_NetPredictor,
) -> None:
    cl_zero_alpha = [pred_128_npz.solve(alpha=0.0, naca=c)["Cl"][0] for c in ("0012", "2412", "4412", "6412")]
    assert all(cl_zero_alpha[i] < cl_zero_alpha[i + 1] for i in range(len(cl_zero_alpha) - 1))

    # NACA 5-digit camber index 6 is outside standard 1..5 series -> clean validation error
    with pytest.raises(AeroMoEValidationError, match="camber position index"):
        infer_mod.generate_naca_coords("26012")


@pytest.mark.parametrize("npanel", [60, 120, 160, 240])
def test_qa_npanel_and_coordinate_orientation_invariance(npanel: int) -> None:
    cw = infer_mod.generate_naca_coords("2412")
    ccw = cw[:, ::-1]
    scaled_shifted = np.vstack([ccw[0] * 12.5 - 3.0, ccw[1] * 12.5 + 1.5])

    dna_cw = infer_mod.extract_airfoil_dna(coords=cw, npanel=npanel)
    dna_ccw = infer_mod.extract_airfoil_dna(coords=scaled_shifted, npanel=npanel)

    assert dna_cw["panel_x"].shape == (2, npanel + 1)
    assert dna_ccw["panel_x"].shape == (2, npanel + 1)
    np.testing.assert_allclose(dna_cw["cst_18"], dna_ccw["cst_18"], atol=1e-5)


# ------------------------------------------------------------------------------
# 2. REYNOLDS, MACH, NCRIT & TRANSITION PARAMETER RANGES
# ------------------------------------------------------------------------------
@pytest.mark.parametrize("re_val", [1e2, 1e3, 1e4, 5e4, 1e5, 5e5, 1e6, 3e6, 1e7, 5e7, 1e8])
def test_qa_reynolds_full_range_both_engines(
    pred_128_npz: infer_mod.AeroMoE_NetPredictor,
    super_pred_128_npz: super_mod.AeroMoE_NetSuperPredictorNP,
    re_val: float,
) -> None:
    r_i = pred_128_npz.solve(alpha=4.0, Re=re_val, Mach=0.15, naca="2412")
    r_s = super_pred_128_npz.solve_super(alpha=4.0, Re=re_val, Mach=0.15, naca="2412")

    for r in (r_i, r_s):
        assert np.isfinite(r["Cl"][0]) and np.isfinite(r["Cd"][0]) and np.isfinite(r["Cm"][0])
        assert r["Cd"][0] > 0.0
        assert np.all(np.isfinite(r["theta_upper"])) and np.all(np.isfinite(r["cf_upper"]))
        if re_val <= 1e2:
            assert r["analysis_confidence"][0] < 0.05
        elif re_val < 1e4:
            # Below training floor (log10(Re) < 4.0) confidence visibly degrades
            assert r["analysis_confidence"][0] < 0.85


def test_qa_reynolds_drag_trend_and_low_re_clamping(
    pred_128_npz: infer_mod.AeroMoE_NetPredictor,
) -> None:
    cd_5e4 = pred_128_npz.solve(alpha=4.0, Re=5e4, naca="2412")["Cd"][0]
    cd_1e6 = pred_128_npz.solve(alpha=4.0, Re=1e6, naca="2412")["Cd"][0]
    cd_1e7 = pred_128_npz.solve(alpha=4.0, Re=1e7, naca="2412")["Cd"][0]
    assert cd_5e4 > cd_1e6 > cd_1e7


@pytest.mark.parametrize("mach_val", [0.0, 0.05, 0.15, 0.30, 0.50, 0.65, 0.70, 0.75, 0.85, 0.99, 1.20])
def test_qa_mach_full_range_compressibility_and_transonic(
    pred_128_npz: infer_mod.AeroMoE_NetPredictor,
    super_pred_128_npz: super_mod.AeroMoE_NetSuperPredictorNP,
    mach_val: float,
) -> None:
    r_i = pred_128_npz.solve(alpha=2.0, Re=3e6, Mach=mach_val, naca="2412")
    r_s = super_pred_128_npz.solve_super(alpha=2.0, Re=3e6, Mach=mach_val, naca="2412")

    for r in (r_i, r_s):
        assert np.isfinite(r["Cl"][0]) and np.isfinite(r["Cd"][0]) and np.isfinite(r["Cm"][0])
        assert np.all(np.isfinite(r["cp_upper"])) and np.all(np.isfinite(r["cp_lower"]))
        if mach_val <= 0.05:
            assert r["cp_sonic"] is None
        elif mach_val < 1.0:
            assert r["cp_sonic"] is not None and r["cp_sonic"] < 0.0
        else:
            assert r["cp_sonic"] is not None and r["cp_sonic"] > 0.0

    if mach_val >= 0.85:
        assert r_s["analysis_confidence"][0] < 0.50


@pytest.mark.parametrize("ncrit", [0.0, 1.0, 4.0, 9.0, 12.0, 14.0])
@pytest.mark.parametrize("xtr_pair", [(0.0, 0.0), (0.05, 0.05), (0.1, 1.0), (1.0, 0.1), (0.5, 0.5), (1.0, 1.0)])
def test_qa_ncrit_and_forced_transition_matrix(
    pred_128_npz: infer_mod.AeroMoE_NetPredictor, ncrit: float, xtr_pair: tuple[float, float]
) -> None:
    xu, xl = xtr_pair
    r = pred_128_npz.solve(alpha=2.0, Re=3e6, Mach=0.15, Ncrit=ncrit, xtr_up=xu, xtr_lo=xl, naca="2412")
    assert 0.0 <= r["Xtr_up"][0] <= xu + 1e-6
    assert 0.0 <= r["Xtr_lo"][0] <= xl + 1e-6
    assert np.isfinite(r["Cd"][0]) and r["Cd"][0] > 0.0


def test_qa_early_transition_trip_increases_drag(pred_128_npz: infer_mod.AeroMoE_NetPredictor) -> None:
    cd_trip = pred_128_npz.solve(alpha=2.0, Re=3e6, xtr_up=0.05, xtr_lo=0.05, naca="2412")["Cd"][0]
    cd_free = pred_128_npz.solve(alpha=2.0, Re=3e6, xtr_up=1.0, xtr_lo=1.0, naca="2412")["Cd"][0]
    assert cd_trip > cd_free


# ------------------------------------------------------------------------------
# 3. 360-DEGREE ALPHA SWEEPS, WRAPPING & INPUT TYPES
# ------------------------------------------------------------------------------
def test_qa_full_360_sweep_wrapping_ordering_and_empty_alpha(
    pred_128_npz: infer_mod.AeroMoE_NetPredictor,
    super_pred_128_npz: super_mod.AeroMoE_NetSuperPredictorNP,
) -> None:
    alphas_361 = np.linspace(-180.0, 180.0, 361, dtype=np.float32)
    r_361 = super_pred_128_npz.solve_super(alpha=alphas_361, Re=2e6, Mach=0.15, naca="2412")
    assert r_361["Cl"].shape == (361,)
    assert np.all(np.isfinite(r_361["Cl"])) and np.all(np.isfinite(r_361["Cd"]))
    assert np.all(r_361["Cd"] > 0.0)

    # Wrapping and unsorted order preservation
    a_base = np.array([6.0, -4.0, 2.0, 0.0], dtype=np.float32)
    a_wrap = np.array([366.0, 356.0, -358.0, 720.0], dtype=np.float32)
    r_b = pred_128_npz.solve(alpha=a_base, naca="2412")
    r_w = pred_128_npz.solve(alpha=a_wrap, naca="2412")
    np.testing.assert_allclose(r_b["Cl"], r_w["Cl"], atol=1e-5)
    np.testing.assert_allclose(r_b["Cd"], r_w["Cd"], rtol=1e-5)

    # Scalar int vs list vs array consistency
    r_int = pred_128_npz.solve(alpha=4, naca="2412")
    r_lst = pred_128_npz.solve(alpha=[4.0], naca="2412")
    assert r_int["Cl"][0] == pytest.approx(r_lst["Cl"][0], abs=1e-7)

    # Empty alpha list returns empty finite arrays cleanly
    r_empty = pred_128_npz.solve(alpha=[], naca="2412")
    assert len(r_empty["Cl"]) == 0


# ------------------------------------------------------------------------------
# 4. FLAP KINEMATICS PARAMETER RANGE & KNOWN DEFECT REGRESSION
# ------------------------------------------------------------------------------
@pytest.mark.parametrize("xh", [0.50, 0.75, 0.90])
@pytest.mark.parametrize("eta_deg", [-25.0, -10.0, 0.0, 10.0, 25.0])
@pytest.mark.parametrize("blend_zone", [0.0, 0.01, 0.02, 0.05])
def test_qa_flap_kinematics_matrix(xh: float, eta_deg: float, blend_zone: float) -> None:
    coords = infer_mod.generate_naca_coords("2412")
    flapped, hinge = infer_mod.apply_flap_deflection(coords, xh=xh, eta_deg=eta_deg, blend_zone=blend_zone)
    assert flapped.shape[0] == 2 and flapped.shape[1] > 100
    assert np.all(np.isfinite(flapped)) and np.all(np.isfinite(hinge))


def test_qa_flap_solver_working_boundary_vs_known_mid_hinge_bug(
    pred_128_npz: infer_mod.AeroMoE_NetPredictor,
) -> None:
    r_clean = pred_128_npz.solve(alpha=2.0, naca="2412", flap_hinge_x=0.90, flap_deflection_deg=0.0)
    r_def = pred_128_npz.solve(alpha=2.0, naca="2412", flap_hinge_x=0.90, flap_deflection_deg=5.0)
    assert np.isfinite(r_def["Cl"][0]) and np.isfinite(r_def["Ch"][0])
    assert r_def["Cl"][0] > r_clean["Cl"][0]  # downward flap increases lift

    # hinge at trailing edge xh=1.0 gives zero hinge moment
    r_te = pred_128_npz.solve(alpha=2.0, naca="2412", flap_hinge_x=1.0, flap_deflection_deg=5.0)
    assert r_te["Ch"][0] == pytest.approx(0.0, abs=1e-7)


def test_qa_flap_mid_hinge_nonzero_deflection_finite(pred_128_npz: infer_mod.AeroMoE_NetPredictor) -> None:
    r = pred_128_npz.solve(alpha=2.0, naca="2412", flap_hinge_x=0.75, flap_deflection_deg=5.0)
    assert np.isfinite(r["Cl"][0]) and np.isfinite(r["Ch"][0])


# ------------------------------------------------------------------------------
# 5. ALL MODELS CONSISTENCY MATRIX
# ------------------------------------------------------------------------------
@pytest.mark.parametrize("model_arg", [128, 256, 512, "128", "256", "512", "ensemble", "ENSEMBLE"])
def test_qa_all_models_matrix(
    models_dir: Path, model_arg: int | str
) -> None:
    p = infer_mod.AeroMoE_NetPredictor(model_type=model_arg, models_dir=str(models_dir))
    sp = super_mod.AeroMoE_NetSuperPredictorNP(model_type=model_arg, models_dir=str(models_dir))

    r_i = p.solve(alpha=2.0, Re=3e6, Mach=0.15, naca="2412")
    r_s = sp.solve_super(alpha=2.0, Re=3e6, Mach=0.15, naca="2412")

    for r in (r_i, r_s):
        # Sanity bounds for NACA 2412 @ alpha=2 deg, Re=3e6, M=0.15
        assert 0.35 < r["Cl"][0] < 0.55
        assert 0.004 < r["Cd"][0] < 0.008
        assert -0.08 < r["Cm"][0] < -0.02
        assert r["analysis_confidence"][0] > 0.90


# ------------------------------------------------------------------------------
# 6. OPTIMIZER PARAMETER RANGES & FILE/CLI ROBUSTNESS
# ------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "init_naca,target_cls,cl_weights,mach",
    [
        ("0012", (0.5,), (1.0,), 0.0),
        ("4412", (0.7, 1.1), (1.0, 2.0), 0.25),
    ],
)
def test_qa_optimizer_parameter_matrix(
    super_pred_128_npz: super_mod.AeroMoE_NetSuperPredictorNP,
    init_naca: str,
    target_cls: tuple[float, ...],
    cl_weights: tuple[float, ...],
    mach: float,
) -> None:
    opt = super_mod.NumPyAeroMoE_NetOptimizer(super_pred_128_npz)
    res = opt.optimize_airfoil(
        init_naca=init_naca,
        target_cls=target_cls,
        cl_weights=cl_weights,
        Re_base=1.5e6,
        Mach=mach,
        steps=10,
    )
    assert len(res["achieved_cls"]) == len(target_cls)
    assert np.all(np.isfinite(res["achieved_cls"])) and np.all(np.isfinite(res["achieved_cds"]))
    assert np.all(res["achieved_cds"] > 0.0)


def test_qa_file_io_edge_cases_and_benchmark_filters(
    monkeypatch: pytest.MonkeyPatch,
    pred_128_npz: infer_mod.AeroMoE_NetPredictor,
    models_dir: Path,
    tmp_path: Path,
) -> None:
    # 1. Empty coord_file fails cleanly with structured validation error
    empty_dat = tmp_path / "empty.dat"
    empty_dat.write_text("Empty Airfoil\n# no points\n")
    with pytest.raises(AeroMoEValidationError, match="at least 4 points"):
        infer_mod.extract_airfoil_dna(coord_file=str(empty_dat))

    # 2. export_solution with non-.json extension defaults to CSV format
    res1 = pred_128_npz.solve(alpha=2.0, naca="2412")
    txt_export = tmp_path / "export.txt"
    infer_mod.export_solution(res1, str(txt_export))
    rows = list(csv.reader(open(txt_export, newline="")))
    assert len(rows) == 2 + 64

    # 3. Benchmark CLI with --airfoils-dir, --filter, --max-foils, --xtr, --ncrit, --mach, --re
    foils_dir = tmp_path / "foils_db"
    foils_dir.mkdir()
    coords = infer_mod.generate_naca_coords("2412")
    for name in ("skip_me.dat", "keep_2412.dat", "keep_other.dat"):
        with open(foils_dir / name, "w") as fh:
            fh.write(f"{name}\n")
            for xv, yv in coords.T:
                fh.write(f"{xv:.6f} {yv:.6f}\n")

    fake_exe = tmp_path / "xfoil.exe"
    fake_exe.write_text("stub")
    out_dir = tmp_path / "bench_filtered"

    def fake_popen(cmd, stdin=None, stdout=None, stderr=None, text=None, cwd=None, creationflags=None):
        m = MagicMock()
        m.communicate.return_value = (" a = 3.000 CL = 0.5500\n Cm = -0.0500 CD = 0.00530\n", "")
        return m

    monkeypatch.setattr(cmp_mod.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(
        sys, "argv",
        [
            "compare_airfoils_xfoil.py",
            "--airfoils-dir", str(foils_dir),
            "--filter", "keep",
            "--max-foils", "1",
            "--aseq", "3", "3", "1",
            "-m", "128",
            "--no-nf",
            "-r", "2.5e6",
            "--mach", "0.20",
            "--ncrit", "7.0",
            "--xtr", "0.4", "0.6",
            "--xfoil-exe", str(fake_exe),
            "--models-dir", str(models_dir),
            "--output-dir", str(out_dir),
        ],
    )
    cmp_mod.main()

    summary_rows = list(csv.reader(open(out_dir / "GLOBAL_SUMMARY.csv", newline="")))
    assert len(summary_rows) == 2  # header + exactly 1 filtered airfoil
    assert summary_rows[1][0] == "keep_2412"
