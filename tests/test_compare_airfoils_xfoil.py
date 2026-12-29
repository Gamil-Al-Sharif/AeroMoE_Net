#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
==============================================================================
FILE: tests/test_compare_airfoils_xfoil.py
PROJECT: AeroMoE_Net Deep Aerodynamic Solver (Test Suite)
DEVELOPER: Gamil Abdullah Al-Sharif & Yahya Abdullah Al-Wazir
DEPARTMENT: Mechanical Engineering, Sana'a, Yemen
CONTACT: mely104haja@gmail.com
DESCRIPTION: Tests for XFOIL 6.99 dump parser, NeuralFoil benchmark runner,
             comparison plots, CSV summaries, and CLI benchmark workflow.
==============================================================================
"""

import csv
import os
import shutil
import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

import AeroMoE_Net_infer_np as infer_mod
import compare_airfoils_xfoil as cmp_mod


def _write_synthetic_xfoil_dump(path: Path, n_side: int = 35) -> None:
    x_side = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, n_side)))
    y_up = 0.06 * np.sqrt(np.maximum(x_side, 0.0)) * (1.0 - x_side)
    y_lo = -0.04 * np.sqrt(np.maximum(x_side, 0.0)) * (1.0 - x_side)

    # XFOIL dump order: upper TE -> LE -> lower TE (skip duplicate LE point)
    x_all = np.concatenate([x_side[::-1], x_side[1:]])
    y_all = np.concatenate([y_up[::-1], y_lo[1:]])
    s_all = np.linspace(0.0, 2.0, len(x_all))

    ue_up = 1.0 + 0.35 * (1.0 - x_side)
    ue_lo = 0.95 - 0.1 * (1.0 - x_side)
    ue_all = np.concatenate([ue_up[::-1], ue_lo[1:]])

    th_up = 0.0002 + 0.003 * (x_side ** 1.2)
    th_lo = 0.0002 + 0.002 * (x_side ** 1.2)
    th_all = np.concatenate([th_up[::-1], th_lo[1:]])

    ds_up = 2.1 * th_up
    ds_lo = 1.9 * th_lo
    ds_all = np.concatenate([ds_up[::-1], ds_lo[1:]])

    with open(path, "w") as f:
        f.write("#     s          x          y          Ue        Dstar      Theta\n")
        for s, x, y, ue, ds, th in zip(s_all, x_all, y_all, ue_all, ds_all, th_all):
            f.write(f" {s:9.5f}  {x:9.5f}  {y:9.5f}  {ue:9.5f}  {ds:9.6f}  {th:9.6f}\n")


def test_safe_folder_name_and_discover_airfoil_files(tmp_path: Path) -> None:
    assert cmp_mod.safe_folder_name('NACA<0012>:test/1*?') == "NACA_0012_test_1_"
    assert cmp_mod.safe_folder_name("   ") == "Unknown_Airfoil"

    sub = tmp_path / "foils" / "nested"
    sub.mkdir(parents=True)
    for fname in ["a_naca0012.dat", "b_naca2412.txt", "c_ignore.csv", "d_clark_y.dat"]:
        (sub / fname).write_text("dummy\n")

    all_foils = cmp_mod.discover_airfoil_files(str(tmp_path / "foils"), max_foils=10)
    assert len(all_foils) == 3

    limited = cmp_mod.discover_airfoil_files(str(tmp_path / "foils"), max_foils=2)
    assert len(limited) == 2

    filtered = cmp_mod.discover_airfoil_files(str(tmp_path / "foils"), max_foils=0, name_filter="clark")
    assert len(filtered) == 1
    assert filtered[0].endswith("d_clark_y.dat")

    with pytest.raises(FileNotFoundError):
        cmp_mod.discover_airfoil_files(str(tmp_path / "does_not_exist"))


def test_parse_xfoil_dump_64_valid_and_invalid_inputs(tmp_path: Path) -> None:
    assert cmp_mod.parse_xfoil_dump_64(str(tmp_path / "missing.tmp")) is None

    short_file = tmp_path / "short.tmp"
    short_file.write_text("# header\n0.0 0.0 0.0 1.0 0.001 0.0005\n")
    assert cmp_mod.parse_xfoil_dump_64(str(short_file)) is None

    wake_only = tmp_path / "wake_only.tmp"
    wake_only.write_text("# header\n" + "\n".join(f"{i*0.1} {1.2+i*0.1} 0.0 1.0 0.001 0.0005" for i in range(15)))
    assert cmp_mod.parse_xfoil_dump_64(str(wake_only)) is None

    dump_file = tmp_path / "valid_dump.tmp"
    _write_synthetic_xfoil_dump(dump_file)

    bl_m0 = cmp_mod.parse_xfoil_dump_64(str(dump_file), Mach=0.0)
    bl_m3 = cmp_mod.parse_xfoil_dump_64(str(dump_file), Mach=0.35)
    assert bl_m0 is not None and bl_m3 is not None

    expected_keys = {
        "theta_upper", "dstar_upper", "H_upper", "ue_upper", "cp_upper",
        "theta_lower", "dstar_lower", "H_lower", "ue_lower", "cp_lower",
    }
    assert set(bl_m0.keys()) == expected_keys
    for val in bl_m0.values():
        assert val.shape == (64,)
        assert np.all(np.isfinite(val))

    np.testing.assert_allclose(bl_m0["H_upper"], bl_m0["dstar_upper"] / bl_m0["theta_upper"], rtol=1e-5)
    # Karman-Tsien compressibility reduces suction Cp peak magnitude (more negative) at Mach=0.35 vs Mach=0.0
    assert bl_m3["cp_upper"].min() < bl_m0["cp_upper"].min()


def test_run_neuralfoil_evaluation(monkeypatch: pytest.MonkeyPatch) -> None:
    if not cmp_mod.HAS_NEURALFOIL:
        pytest.skip("neuralfoil not installed")

    dna = infer_mod.extract_airfoil_dna(naca="2412")
    alphas = np.array([0.0, 4.0], dtype=np.float32)

    nf_m0 = cmp_mod.run_neuralfoil_evaluation(
        panel_x=dna["panel_x"], alphas=alphas, Re=2e6, Mach=0.0,
        Ncrit=9.0, xtr_up=1.0, xtr_lo=1.0, t_max=dna["geo"]["t_max"], model_size="small",
    )
    nf_m72 = cmp_mod.run_neuralfoil_evaluation(
        panel_x=dna["panel_x"], alphas=alphas, Re=2e6, Mach=0.72,
        Ncrit=9.0, xtr_up=1.0, xtr_lo=1.0, t_max=dna["geo"]["t_max"], model_size="small",
    )
    assert nf_m0 is not None and nf_m72 is not None
    assert nf_m0["Cl"].shape == (2,)
    assert nf_m72["Cl"][1] > nf_m0["Cl"][1]  # Prandtl-Glauert lift scaling
    assert nf_m72["Cd"][1] >= nf_m0["Cd"][1]

    monkeypatch.setattr(cmp_mod, "HAS_NEURALFOIL", False)
    assert cmp_mod.run_neuralfoil_evaluation(
        panel_x=dna["panel_x"], alphas=alphas, Re=2e6, Mach=0.0,
        Ncrit=9.0, xtr_up=1.0, xtr_lo=1.0, t_max=dna["geo"]["t_max"],
    ) is None


def test_run_xfoil_process_and_polar_mocked(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    # 1. Missing executable returns structured error string
    assert cmp_mod.run_xfoil_process(["QUIT"], str(tmp_path / "missing_xfoil.exe"), str(tmp_path)) == "XFOIL_ERROR: Executable not found!"

    fake_exe = tmp_path / "fake_xfoil.exe"
    fake_exe.write_text("stub")

    # 2. Mock timeout handling
    proc_timeout = MagicMock()
    proc_timeout.pid = 999999
    proc_timeout.communicate.side_effect = subprocess.TimeoutExpired(cmd="xfoil", timeout=1.0)
    monkeypatch.setattr(cmp_mod.subprocess, "Popen", lambda *a, **kw: proc_timeout)
    monkeypatch.setattr(cmp_mod.subprocess, "call", lambda *a, **kw: 0)
    assert cmp_mod.run_xfoil_process(["QUIT"], str(fake_exe), str(tmp_path), timeout=0.1) == "TIMEOUT"

    # 3. Mock realistic XFOIL stdout + DUMP file creation in temp cwd
    def fake_popen(cmd, stdin=None, stdout=None, stderr=None, text=None, cwd=None, creationflags=None):
        m = MagicMock()
        _write_synthetic_xfoil_dump(Path(cwd) / "d_2.000.tmp")
        _write_synthetic_xfoil_dump(Path(cwd) / "d_0.000.tmp")
        xfoil_stdout = "\n".join([
            " Side 1 forced/free transition at x/c =  0.4210",
            " Side 2 forced/free transition at x/c =  0.7120",
            " a =  2.000  CL =  0.4710",
            " Cm = -0.0520  CD =  0.00520",
            " a =  0.000  CL =  0.2450",
            " Cm = -0.0530  CD =  0.00550",
            " a = -4.000  CL = -0.2000",
            " Cm = -0.0510  CD =  0.00610",
            " Convergence failed",
        ])
        m.communicate.return_value = (xfoil_stdout, "")
        return m

    monkeypatch.setattr(cmp_mod.subprocess, "Popen", fake_popen)

    dna = infer_mod.extract_airfoil_dna(naca="2412")
    xfoil_map, elapsed_ms = cmp_mod.run_xfoil_polar_and_bl(
        panel_x=dna["panel_x"],
        alphas=np.array([-4.0, 0.0, 2.0], dtype=np.float32),
        Re=3e6, Mach=0.15, Ncrit=9.0, xtr_up=1.0, xtr_lo=1.0,
        xfoil_exe=str(fake_exe),
    )
    assert elapsed_ms >= 0.0
    assert set(xfoil_map.keys()) == {0.0, 2.0}  # -4.0 marked unconverged due to "Convergence failed"
    assert xfoil_map[2.0]["Cl"] == pytest.approx(0.4710)
    assert xfoil_map[2.0]["Cd"] == pytest.approx(0.00520)
    assert xfoil_map[2.0]["bl"] is not None


def test_process_single_airfoil_and_plotting_mocked(
    monkeypatch: pytest.MonkeyPatch, pred_128_npz: infer_mod.AeroMoE_NetPredictor, tmp_path: Path
) -> None:
    fake_exe = tmp_path / "fake_xfoil.exe"
    fake_exe.write_text("stub")

    def fake_popen(cmd, stdin=None, stdout=None, stderr=None, text=None, cwd=None, creationflags=None):
        m = MagicMock()
        _write_synthetic_xfoil_dump(Path(cwd) / "d_2.000.tmp")
        xfoil_stdout = "\n".join([
            " Side 1 transition at x/c =  0.4200",
            " Side 2 transition at x/c =  0.7100",
            " a =  0.000  CL =  0.2400",
            " Cm = -0.0530  CD =  0.00550",
            " a =  2.000  CL =  0.4700",
            " Cm = -0.0520  CD =  0.00515",
        ])
        m.communicate.return_value = (xfoil_stdout, "")
        return m

    monkeypatch.setattr(cmp_mod.subprocess, "Popen", fake_popen)

    out_root = tmp_path / "cmp_out"
    stats = cmp_mod.process_single_airfoil(
        source_item=("NACA_2412", None, "2412"),
        predictors={"128": pred_128_npz},
        primary_key="128",
        nf_model_size="small" if cmp_mod.HAS_NEURALFOIL else None,
        alphas=np.array([0.0, 2.0], dtype=np.float32),
        Re=3e6, Mach=0.15, Ncrit=9.0, xtr_up=1.0, xtr_lo=1.0,
        flap_xh=None, flap_def=0.0, xfoil_exe=str(fake_exe), output_root=str(out_root),
    )

    assert stats is not None
    assert stats["n_total"] == 2
    assert stats["n_xfoil_conv"] == 2

    foil_dir = out_root / "NACA_2412"
    assert (foil_dir / "NACA_2412_160panel.dat").is_file()
    assert (foil_dir / "1_polar_comparison.png").is_file()
    assert (foil_dir / "2_bl_comparison_alpha_+2.0deg.png").is_file()
    assert (foil_dir / "polar_comparison.csv").is_file()
    assert (foil_dir / "summary_metrics.txt").is_file()

    rows = list(csv.reader(open(foil_dir / "polar_comparison.csv", newline="")))
    assert "AeroMoE_Net_Cl" in rows[0]
    assert "AeroMoE_Net_Err_Cl" in rows[0]
    summary_txt = (foil_dir / "summary_metrics.txt").read_text()
    assert "AeroMoE_Net (128)" in summary_txt


def test_compare_cli_missing_xfoil_exits_and_mocked_main(
    monkeypatch: pytest.MonkeyPatch, models_dir: Path, tmp_path: Path
) -> None:
    # Missing xfoil.exe exits cleanly with code 1
    proc = subprocess.run(
        [
            sys.executable, "-B", str(Path(cmp_mod.__file__).resolve()),
            "--xfoil-exe", str(tmp_path / "missing.exe"),
            "--naca", "2412",
        ],
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert proc.returncode == 1
    assert "xfoil.exe not found" in proc.stdout

    # In-process main() test with mocked XFOIL and --compare-all
    fake_exe = tmp_path / "fake_xfoil.exe"
    fake_exe.write_text("stub")
    out_dir = tmp_path / "main_out"

    def fake_popen(cmd, stdin=None, stdout=None, stderr=None, text=None, cwd=None, creationflags=None):
        m = MagicMock()
        _write_synthetic_xfoil_dump(Path(cwd) / "d_2.000.tmp")
        m.communicate.return_value = (
            " Side 1 transition at x/c = 0.42\n Side 2 transition at x/c = 0.72\n"
            " a = 2.000 CL = 0.4700\n Cm = -0.0520 CD = 0.00515\n",
            "",
        )
        return m

    monkeypatch.setattr(cmp_mod.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(
        sys, "argv",
        [
            "compare_airfoils_xfoil.py",
            "--naca", "2412",
            "--aseq", "2", "2", "1",
            "--compare-all",
            "--no-nf",
            "--xfoil-exe", str(fake_exe),
            "--models-dir", str(models_dir),
            "--output-dir", str(out_dir),
        ],
    )
    cmp_mod.main()

    global_csv = out_dir / "GLOBAL_SUMMARY.csv"
    assert global_csv.is_file()
    rows = list(csv.reader(open(global_csv, newline="")))
    assert rows[0][3] == "AeroMoE_Net_Cl_MAE"
    assert rows[1][0] == "NACA_2412"


def test_live_xfoil_integration_if_available(project_root: Path, models_dir: Path, tmp_path: Path) -> None:
    xfoil_exe = cmp_mod.DEFAULT_XFOIL_EXE
    if not os.path.exists(xfoil_exe):
        xfoil_exe = shutil.which(xfoil_exe) or ""
    if not xfoil_exe or not os.path.exists(xfoil_exe):
        pytest.skip("XFOIL executable not available (set XFOIL_EXE or add xfoil to PATH)")

    out_dir = tmp_path / "live_xfoil"
    proc = subprocess.run(
        [
            sys.executable, "-B", str(project_root / "compare_airfoils_xfoil.py"),
            "--naca", "2412",
            "--aseq", "0", "2", "2",
            "-m", "128",
            "--no-nf",
            "--xfoil-exe", xfoil_exe,
            "--models-dir", str(models_dir),
            "--output-dir", str(out_dir),
        ],
        cwd=str(project_root),
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert proc.returncode == 0, proc.stderr
    assert "BENCHMARK: AEROMOE_NET vs. XFOIL 6.99" in proc.stdout
    assert (out_dir / "GLOBAL_SUMMARY.csv").is_file()
    assert (out_dir / "NACA_2412" / "1_polar_comparison.png").is_file()
    assert (out_dir / "NACA_2412" / "2_bl_comparison_alpha_+2.0deg.png").is_file()
