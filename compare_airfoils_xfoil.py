#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
==============================================================================
FILE: compare_airfoils_xfoil.py
PROJECT: AeroMoE_Net Deep Aerodynamic Solver
DEVELOPER: Gamil Abdullah Al-Sharif & Yahya Abdullah Al-Wazir
DEPARTMENT: Mechanical Engineering, Sana'a, Yemen
CONTACT: mely104haja@gmail.com
DESCRIPTION: Automated Benchmark & Visualization Pipeline:
               1. AeroMoE_Net Deep Solver (128 / 256 / 512 / Ensemble) [64 Cosine Nodes]
               2. NeuralFoil (optional benchmark from site-packages, disable via --no-nf)
               3. XFOIL 6.99 Ground Truth
             Saves polar plots, 64-node boundary-layer plots, CSV tables, and
             head-to-head MAE reports into Airfoil_Comparisons/<airfoil_name>/.
==============================================================================
"""

import os
import sys
import re
import csv
import time
import shutil
import tempfile
import platform
import argparse
import subprocess
import warnings
from typing import List, Dict, Optional, Tuple

import numpy as np
from scipy.interpolate import PchipInterpolator
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from tqdm import tqdm

from AeroMoE_Net_infer_np import (
    AeroMoE_NetPredictor,
    DEFAULT_MODELS_DIR,
    _XN_64,
)

# Optional NeuralFoil detection for side-by-side benchmarking
try:
    import neuralfoil as nf
    HAS_NEURALFOIL = True
except ImportError:
    nf = None
    HAS_NEURALFOIL = False

# ==============================================================================
# 1. DEFAULT PATHS & REGEX PATTERNS
# ==============================================================================
_REPO_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_AIRFOILS_DIR = os.environ.get("AEROMOE_AIRFOILS_DIR") or os.path.join(_REPO_DIR, "airfoils")
DEFAULT_XFOIL_EXE    = os.environ.get("XFOIL_EXE") or shutil.which("xfoil") or "xfoil.exe"
DEFAULT_OUTPUT_DIR   = os.environ.get("AEROMOE_OUTPUT_DIR") or os.path.join(_REPO_DIR, "Airfoil_Comparisons")

RE_TRANS_UP = re.compile(r"Side 1.*?transition at x/c =\s*([0-9.]+)")
RE_TRANS_LO = re.compile(r"Side 2.*?transition at x/c =\s*([0-9.]+)")
RE_CL_ALPHA = re.compile(r"a =\s*([-0-9.]+)\s+CL =\s*([-0-9.]+)")
RE_CM_CD    = re.compile(r"Cm =\s*([-0-9.]+)\s+CD =\s*([-0-9.]+)")


def safe_folder_name(name: str) -> str:
    cleaned = re.sub(r'[<>:"/\\|?*]+', "_", name.strip())
    return cleaned if cleaned else "Unknown_Airfoil"


def discover_airfoil_files(folder: str, max_foils: int = 10, name_filter: Optional[str] = None) -> List[str]:
    if not os.path.exists(folder):
        raise FileNotFoundError(f"Airfoils directory not found: '{folder}'")

    all_files = []
    for root, _, files in os.walk(folder):
        for f in sorted(files):
            if f.lower().endswith((".dat", ".txt")):
                if name_filter and (name_filter.lower() not in f.lower()):
                    continue
                all_files.append(os.path.join(root, f))

    if max_foils > 0:
        return all_files[:max_foils]
    return all_files


# ==============================================================================
# 2. NEURALFOIL SITE-PACKAGES RUNNER (FOR COMPETITOR BENCHMARKING)
# ==============================================================================
def run_neuralfoil_evaluation(
    panel_x: np.ndarray,
    alphas: np.ndarray,
    Re: float,
    Mach: float,
    Ncrit: float,
    xtr_up: float,
    xtr_lo: float,
    t_max: float,
    model_size: str = "xxxlarge",
) -> Optional[dict]:
    """
    Evaluates NeuralFoil from site-packages on the exact 161-node geometry.
    Converts AeroMoE_Net clockwise (2, N) coordinates to Selig counter-clockwise (N, 2)
    and extracts scalars + 32-node boundary-layer profiles.
    """
    if not HAS_NEURALFOIL:
        return None

    t0 = time.perf_counter()
    px_ccw = panel_x[:, ::-1] if np.mean(panel_x[1, : panel_x.shape[1] // 2]) < 0 else panel_x
    coords_selig = np.ascontiguousarray(px_ccw.T, dtype=np.float64)  # (N, 2)

    alpha_vec = np.atleast_1d(np.asarray(alphas, dtype=np.float64))
    nf_raw = nf.get_aero_from_coordinates(
        coordinates=coords_selig,
        alpha=alpha_vec,
        Re=float(Re),
        n_crit=float(Ncrit),
        xtr_upper=float(xtr_up),
        xtr_lower=float(xtr_lo),
        model_size=model_size,
    )

    cl_inc = np.asarray(nf_raw["CL"], dtype=np.float32)
    cd_inc = np.asarray(nf_raw["CD"], dtype=np.float32)
    cm_inc = np.asarray(nf_raw["CM"], dtype=np.float32)
    xtu    = np.clip(np.asarray(nf_raw["Top_Xtr"], dtype=np.float32), 0.0, 1.0)
    xtl    = np.clip(np.asarray(nf_raw["Bot_Xtr"], dtype=np.float32), 0.0, 1.0)
    conf   = np.asarray(nf_raw["analysis_confidence"], dtype=np.float32)

    x_nf = np.asarray(nf.bl_x_points, dtype=np.float32)
    n_bl = len(x_nf)

    th_u = np.stack([np.asarray(nf_raw[f"upper_bl_theta_{i}"], dtype=np.float32)   for i in range(n_bl)], axis=1)
    H_u  = np.stack([np.asarray(nf_raw[f"upper_bl_H_{i}"], dtype=np.float32)       for i in range(n_bl)], axis=1)
    ue_u = np.stack([np.asarray(nf_raw[f"upper_bl_ue/vinf_{i}"], dtype=np.float32) for i in range(n_bl)], axis=1)

    th_l = np.stack([np.asarray(nf_raw[f"lower_bl_theta_{i}"], dtype=np.float32)   for i in range(n_bl)], axis=1)
    H_l  = np.stack([np.asarray(nf_raw[f"lower_bl_H_{i}"], dtype=np.float32)       for i in range(n_bl)], axis=1)
    ue_l = np.stack([np.asarray(nf_raw[f"lower_bl_ue/vinf_{i}"], dtype=np.float32) for i in range(n_bl)], axis=1)

    ds_u = H_u * th_u
    ds_l = H_l * th_l

    m_val = float(Mach)
    if m_val > 0.0:
        beta = float(np.sqrt(max(1.0 - m_val ** 2, 0.04)))
        cl = cl_inc / beta
        cm = cm_inc / beta

        u_max = np.maximum(np.max(np.abs(ue_u), axis=1), np.max(np.abs(ue_l), axis=1))
        cp0_min = np.minimum(1.0 - u_max ** 2, -1e-4)
        mach_crit = (1.011571 - cp0_min + 0.658243 * ((-cp0_min) ** 0.672479)) ** (-0.550468)
        mach_dd   = mach_crit + (0.1 / 320.0) ** (1.0 / 3.0)
        cd_wave   = np.where(
            m_val < mach_crit,
            0.0,
            np.where(
                m_val < mach_dd,
                80.0 * ((m_val - mach_crit) ** 4),
                80.0 * ((0.1 / 320.0) ** (4.0 / 3.0)) + 0.8 * t_max * np.tanh((m_val - mach_dd) / 0.08),
            ),
        )
        cd = cd_inc + cd_wave.astype(np.float32)

        kt_lam = (m_val ** 2) / (2.0 * (1.0 + beta))
        cp_inc_u = 1.0 - ue_u ** 2
        cp_inc_l = 1.0 - ue_l ** 2
        cp_u = cp_inc_u / np.maximum(beta + kt_lam * cp_inc_u, 0.15)
        cp_l = cp_inc_l / np.maximum(beta + kt_lam * cp_inc_l, 0.15)
    else:
        cl, cd, cm = cl_inc, cd_inc, cm_inc
        cp_u = 1.0 - ue_u ** 2
        cp_l = 1.0 - ue_l ** 2

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "model_size": model_size,
        "elapsed_ms": elapsed_ms,
        "alpha": alpha_vec.astype(np.float32),
        "Cl": cl,
        "Cd": cd,
        "Cd_counts": cd * 1e4,
        "Cm": cm,
        "L_D": cl / np.maximum(cd, 1e-6),
        "Xtr_up": xtu,
        "Xtr_lo": xtl,
        "confidence": conf,
        "x_c": x_nf,
        "theta_upper": th_u,
        "dstar_upper": ds_u,
        "H_upper": H_u,
        "ue_upper": np.abs(ue_u),
        "cp_upper": cp_u,
        "theta_lower": th_l,
        "dstar_lower": ds_l,
        "H_lower": H_l,
        "ue_lower": np.abs(ue_l),
        "cp_lower": cp_l,
    }


# ==============================================================================
# 3. XFOIL SUBPROCESS RUNNER & 64-NODE DUMP PARSER
# ==============================================================================
def run_xfoil_process(cmds: List[str], xfoil_exe: str, cwd: str, timeout: float = 25.0) -> str:
    if not os.path.exists(xfoil_exe):
        return "XFOIL_ERROR: Executable not found!"
    proc = subprocess.Popen(
        [xfoil_exe],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        cwd=cwd,
        creationflags=subprocess.CREATE_NO_WINDOW if platform.system() == "Windows" else 0,
    )
    try:
        out, _ = proc.communicate(input="\n".join(cmds) + "\n", timeout=timeout)
        return out
    except subprocess.TimeoutExpired:
        if platform.system() == "Windows":
            subprocess.call(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        else:
            proc.kill()
        try:
            proc.wait(timeout=2)
        except Exception:
            pass
        return "TIMEOUT"
    except Exception as e:
        return f"XFOIL_ERROR: {str(e)}"


def parse_xfoil_dump_64(filepath: str, Mach: float = 0.0) -> Optional[dict]:
    if not os.path.exists(filepath):
        return None
    try:
        with open(filepath, "r") as f:
            lines = [ln for ln in f.readlines()[1:] if ln.strip() and not ln.strip().startswith("#")]
        if not lines:
            return None

        rows = []
        for ln in lines:
            parts = ln.split()
            if len(parts) >= 6:
                try:
                    rows.append([float(v) for v in parts[:6]])
                except ValueError:
                    pass
        if len(rows) < 10:
            return None

        data = np.array(rows, dtype=np.float64)
        data = data[data[:, 1] <= 1.00001]
        if len(data) < 8:
            return None

        x, y, Ue, Dstar, Theta = data[:, 1], data[:, 2], data[:, 3], data[:, 4], data[:, 5]
        le_idx = int(np.argmin(x))

        xa, ya = x[: le_idx + 1][::-1], y[: le_idx + 1][::-1]
        tha, dsa, uea = Theta[: le_idx + 1][::-1], Dstar[: le_idx + 1][::-1], Ue[: le_idx + 1][::-1]

        xb, yb = x[le_idx:], y[le_idx:]
        thb, dsb, ueb = Theta[le_idx:], Dstar[le_idx:], Ue[le_idx:]

        if np.mean(ya) >= np.mean(yb):
            x_up, th_up, ds_up, ue_up = xa, tha, dsa, uea
            x_lo, th_lo, ds_lo, ue_lo = xb, thb, dsb, ueb
        else:
            x_up, th_up, ds_up, ue_up = xb, thb, dsb, ueb
            x_lo, th_lo, ds_lo, ue_lo = xa, tha, dsa, uea

        def make_monotonic(xm, ym1, ym2, ym3):
            if len(xm) <= 1:
                return xm, ym1, ym2, ym3
            max_prev = np.maximum.accumulate(np.insert(xm[:-1], 0, -np.inf))
            keep = xm > (max_prev + 1e-6)
            return xm[keep], ym1[keep], ym2[keep], ym3[keep]

        x_up, th_up, ds_up, ue_up = make_monotonic(x_up, th_up, ds_up, ue_up)
        x_lo, th_lo, ds_lo, ue_lo = make_monotonic(x_lo, th_lo, ds_lo, ue_lo)
        if len(x_up) < 4 or len(x_lo) < 4:
            return None

        xn_up = np.clip(_XN_64, x_up.min(), x_up.max())
        xn_lo = np.clip(_XN_64, x_lo.min(), x_lo.max())

        th_u_64 = np.clip(PchipInterpolator(x_up, th_up, extrapolate=False)(xn_up), 1e-7, 0.8)
        ds_u_64 = np.clip(PchipInterpolator(x_up, ds_up, extrapolate=False)(xn_up), 1e-7, 1.5)
        H_u_64  = np.clip(ds_u_64 / np.maximum(th_u_64, 1e-8), 1.02, 250.0)
        ue_u_64 = np.abs(np.clip(PchipInterpolator(x_up, ue_up, extrapolate=False)(xn_up), -15.0, 15.0))

        th_l_64 = np.clip(PchipInterpolator(x_lo, th_lo, extrapolate=False)(xn_lo), 1e-7, 0.8)
        ds_l_64 = np.clip(PchipInterpolator(x_lo, ds_lo, extrapolate=False)(xn_lo), 1e-7, 1.5)
        H_l_64  = np.clip(ds_l_64 / np.maximum(th_l_64, 1e-8), 1.02, 250.0)
        ue_l_64 = np.abs(np.clip(PchipInterpolator(x_lo, ue_lo, extrapolate=False)(xn_lo), -15.0, 15.0))

        kt_beta = np.sqrt(max(1.0 - float(Mach) ** 2, 0.04))
        kt_lam  = (float(Mach) ** 2) / (2.0 * (1.0 + kt_beta))
        cp_inc_u = 1.0 - ue_u_64 ** 2
        cp_inc_l = 1.0 - ue_l_64 ** 2
        cp_u_64 = cp_inc_u / np.maximum(kt_beta + kt_lam * cp_inc_u, 0.15)
        cp_l_64 = cp_inc_l / np.maximum(kt_beta + kt_lam * cp_inc_l, 0.15)

        return {
            "theta_upper": th_u_64,
            "dstar_upper": ds_u_64,
            "H_upper": H_u_64,
            "ue_upper": ue_u_64,
            "cp_upper": cp_u_64,
            "theta_lower": th_l_64,
            "dstar_lower": ds_l_64,
            "H_lower": H_l_64,
            "ue_lower": ue_l_64,
            "cp_lower": cp_l_64,
        }
    except Exception:
        return None


def run_xfoil_polar_and_bl(
    panel_x: np.ndarray,
    alphas: np.ndarray,
    Re: float,
    Mach: float,
    Ncrit: float,
    xtr_up: float,
    xtr_lo: float,
    xfoil_exe: str,
    timeout: float = 25.0,
) -> Tuple[Dict[float, dict], float]:
    t0 = time.perf_counter()
    tmp_dir = tempfile.mkdtemp(prefix="xfoil_cmp_")
    foil_file = "af.tmp"
    results_by_alpha: Dict[float, dict] = {}

    try:
        px_ccw = panel_x[:, ::-1] if np.mean(panel_x[1, : panel_x.shape[1] // 2]) < 0 else panel_x
        with open(os.path.join(tmp_dir, foil_file), "w") as f:
            f.write("Comparison_Airfoil\n")
            for i in range(px_ccw.shape[1]):
                f.write(f"{px_ccw[0, i]:.6f} {px_ccw[1, i]:.6f}\n")

        alphas_rounded = [round(float(a), 3) for a in alphas]
        pos_alphas = sorted([a for a in alphas_rounded if a > 0.0])
        neg_alphas = sorted([a for a in alphas_rounded if a <= 0.0], reverse=True)

        cmds = [
            "PLOP", "G", "",
            f"LOAD {foil_file}",
            "PANE 160",
            "OPER",
            f"VISC {Re}",
            f"MACH {Mach}",
            "ITER 300",
            "VPAR",
            f"N {Ncrit}",
            f"XTR {xtr_up} {xtr_lo}",
            "",
        ]
        if pos_alphas:
            cmds.append("ALFA 0.0")
            for a in pos_alphas:
                cmds += [f"ALFA {a}", f"DUMP d_{a:.3f}.tmp"]
        if neg_alphas:
            cmds += ["INIT", "ALFA 0.0"]
            for a in neg_alphas:
                cmds += [f"ALFA {a}", f"DUMP d_{a:.3f}.tmp"]
        cmds.append("QUIT")

        out = run_xfoil_process(cmds, xfoil_exe=xfoil_exe, cwd=tmp_dir, timeout=timeout)
        if "XFOIL_ERROR" in out or "TIMEOUT" in out:
            return {}, (time.perf_counter() - t0) * 1000.0

        current_a, current_cl = None, None
        xtr_up_res, xtr_lo_res = float(xtr_up), float(xtr_lo)
        raw_alpha_map = {}
        last_added_a = None

        for line in out.splitlines():
            if "transition at x/c" in line:
                m = RE_TRANS_UP.search(line)
                if m:
                    xtr_up_res = float(m.group(1))
                m = RE_TRANS_LO.search(line)
                if m:
                    xtr_lo_res = float(m.group(1))
                continue
            if " a =" in line and "CL =" in line:
                m = RE_CL_ALPHA.search(line)
                if m:
                    current_a, current_cl = float(m.group(1)), float(m.group(2))
                continue
            if "Cm =" in line and "CD =" in line and current_a is not None:
                m = RE_CM_CD.search(line)
                if m:
                    if any(abs(a - current_a) < 1e-2 for a in alphas_rounded):
                        raw_alpha_map[current_a] = {
                            "Cl": current_cl,
                            "Cm": float(m.group(1)),
                            "Cd": float(m.group(2)),
                            "Xtr_up": xtr_up_res,
                            "Xtr_lo": xtr_lo_res,
                            "converged": True,
                        }
                        last_added_a = current_a
                    current_a = None
                continue
            if "Convergence failed" in line or "speed too large" in line or "Cannot calculate" in line:
                if last_added_a is not None and last_added_a in raw_alpha_map:
                    raw_alpha_map[last_added_a]["converged"] = False

        for a_req in alphas_rounded:
            closest_a = next((k for k in raw_alpha_map if abs(k - a_req) < 1e-2), None)
            if closest_a is None or not raw_alpha_map[closest_a].get("converged", False):
                continue
            d_info = raw_alpha_map[closest_a]
            if d_info["Cd"] <= 1e-5 or np.isnan(d_info["Cl"]) or np.isnan(d_info["Cd"]):
                continue

            dump_path = os.path.join(tmp_dir, f"d_{a_req:.3f}.tmp")
            bl_64 = parse_xfoil_dump_64(dump_path, Mach=Mach)
            d_info["bl"] = bl_64
            results_by_alpha[a_req] = d_info

    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return results_by_alpha, elapsed_ms


# ==============================================================================
# 4. PLOTTING FUNCTIONS (AeroMoE_Net vs. NeuralFoil vs. XFOIL 6.99)
# ==============================================================================
def save_polar_comparison_plot(
    model_res_dict: Dict[str, dict],
    primary_key: str,
    nf_res: Optional[dict],
    xfoil_map: Dict[float, dict],
    xfoil_ms: float,
    save_path: str,
) -> None:
    primary_res = model_res_dict[primary_key]
    m_alphas = primary_res["alpha"]
    xf_alphas = np.array(sorted(xfoil_map.keys()), dtype=np.float32)

    fig = plt.figure(figsize=(16, 10), dpi=130)
    gs = gridspec.GridSpec(2, 3, hspace=0.32, wspace=0.25)

    nf_time_str = f" | NeuralFoil ({nf_res['model_size']}): {nf_res['elapsed_ms']:.1f} ms" if nf_res is not None else ""
    fig.suptitle(
        f"AeroMoE_Net vs. XFOIL 6.99 — {primary_res['airfoil_name']}\n"
        f"$Re = {primary_res['Re']:.2e}$ | $Mach = {primary_res['Mach']:.3f}$ | $N_{{crit}} = {primary_res['Ncrit']:.1f}$ | "
        f"AeroMoE_Net ({primary_key}): {primary_res['elapsed_ms']:.1f} ms{nf_time_str} | XFOIL: {xfoil_ms:.0f} ms",
        fontsize=12, fontweight="bold", y=0.98,
    )

    style_map = {
        "128":      {"color": "#2ca02c", "ls": "--", "lw": 1.4, "label": "AeroMoE_Net d=128"},
        "256":      {"color": "#ff7f0e", "ls": "-.", "lw": 1.5, "label": "AeroMoE_Net d=256"},
        "512":      {"color": "#1f77b4", "ls": "-",  "lw": 1.9, "label": "AeroMoE_Net d=512"},
        "ENSEMBLE": {"color": "#d62728", "ls": "-",  "lw": 2.3, "label": "AeroMoE_Net ENSEMBLE"},
    }

    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[0, 2])
    ax4 = fig.add_subplot(gs[1, 0])
    ax5 = fig.add_subplot(gs[1, 1])
    ax6 = fig.add_subplot(gs[1, 2])

    for m_key, m_res in model_res_dict.items():
        st = style_map.get(m_key.upper(), {"color": "blue", "ls": "-", "lw": 2.0, "label": f"AeroMoE_Net {m_key}"})
        ax1.plot(m_alphas, m_res["Cl"], color=st["color"], ls=st["ls"], lw=st["lw"], label=st["label"])
        ax2.plot(m_alphas, m_res["Cd_counts"], color=st["color"], ls=st["ls"], lw=st["lw"], label=st["label"])
        ax3.plot(m_res["Cd_counts"], m_res["Cl"], color=st["color"], ls=st["ls"], lw=st["lw"], label=st["label"])
        ax4.plot(m_alphas, m_res["L_D"], color=st["color"], ls=st["ls"], lw=st["lw"], label=st["label"])
        ax5.plot(m_alphas, m_res["Cm"], color=st["color"], ls=st["ls"], lw=st["lw"], label=st["label"])
        ax6.plot(m_alphas, m_res["Xtr_up"], color=st["color"], ls=st["ls"], lw=st["lw"], label=f"AeroMoE_Net {m_key} $X_{{tr,u}}$")
        ax6.plot(m_alphas, m_res["Xtr_lo"], color=st["color"], ls=":", lw=st["lw"] * 0.85, label=f"AeroMoE_Net {m_key} $X_{{tr,l}}$")

    if nf_res is not None:
        nf_lbl = f"NeuralFoil ({nf_res['model_size']})"
        nf_c   = "#9467bd"
        ax1.plot(nf_res["alpha"], nf_res["Cl"], color=nf_c, ls="--", lw=2.1, label=nf_lbl)
        ax2.plot(nf_res["alpha"], nf_res["Cd_counts"], color=nf_c, ls="--", lw=2.1, label=nf_lbl)
        ax3.plot(nf_res["Cd_counts"], nf_res["Cl"], color=nf_c, ls="--", lw=2.1, label=nf_lbl)
        ax4.plot(nf_res["alpha"], nf_res["L_D"], color=nf_c, ls="--", lw=2.1, label=nf_lbl)
        ax5.plot(nf_res["alpha"], nf_res["Cm"], color=nf_c, ls="--", lw=2.1, label=nf_lbl)
        ax6.plot(nf_res["alpha"], nf_res["Xtr_up"], color=nf_c, ls="--", lw=1.9, label="NF $X_{tr,u}$")
        ax6.plot(nf_res["alpha"], nf_res["Xtr_lo"], color=nf_c, ls=":",  lw=1.9, label="NF $X_{tr,l}$")

    if len(xf_alphas) > 0:
        xf_cl     = [xfoil_map[a]["Cl"] for a in xf_alphas]
        xf_cd_cnt = [xfoil_map[a]["Cd"] * 1e4 for a in xf_alphas]
        xf_ld     = [xfoil_map[a]["Cl"] / max(xfoil_map[a]["Cd"], 1e-6) for a in xf_alphas]
        xf_cm     = [xfoil_map[a]["Cm"] for a in xf_alphas]
        xf_xtu    = [xfoil_map[a]["Xtr_up"] for a in xf_alphas]
        xf_xtl    = [xfoil_map[a]["Xtr_lo"] for a in xf_alphas]

        ax1.plot(xf_alphas, xf_cl, "ko", markersize=5, mfc="none", mew=1.5, label="XFOIL 6.99")
        ax2.plot(xf_alphas, xf_cd_cnt, "ko", markersize=5, mfc="none", mew=1.5, label="XFOIL 6.99")
        ax3.plot(xf_cd_cnt, xf_cl, "ko", markersize=5, mfc="none", mew=1.5, label="XFOIL 6.99")
        ax4.plot(xf_alphas, xf_ld, "ko", markersize=5, mfc="none", mew=1.5, label="XFOIL 6.99")
        ax5.plot(xf_alphas, xf_cm, "ko", markersize=5, mfc="none", mew=1.5, label="XFOIL 6.99")
        ax6.plot(xf_alphas, xf_xtu, "ko", markersize=4.5, mfc="none", label="XFOIL $X_{tr,u}$")
        ax6.plot(xf_alphas, xf_xtl, "ks", markersize=4.5, mfc="none", label="XFOIL $X_{tr,l}$")

    ax1.set_title("Lift Curve $C_l(\\alpha)$", fontweight="bold"); ax1.set_xlabel("$\\alpha$ (deg)"); ax1.set_ylabel("$C_l$"); ax1.grid(True, alpha=0.3); ax1.legend(loc="best", fontsize=7.8)
    ax2.set_title("Drag Curve $C_d(\\alpha)$ (Counts)", fontweight="bold"); ax2.set_xlabel("$\\alpha$ (deg)"); ax2.set_ylabel("$C_d$ (Counts)"); ax2.grid(True, alpha=0.3); ax2.legend(loc="best", fontsize=7.8)
    ax3.set_title("Drag Polar $C_l$ vs. $C_d$", fontweight="bold"); ax3.set_xlabel("$C_d$ (Counts)"); ax3.set_ylabel("$C_l$"); ax3.grid(True, alpha=0.3); ax3.legend(loc="best", fontsize=7.8)
    ax4.set_title("Aerodynamic Efficiency $L/D(\\alpha)$", fontweight="bold"); ax4.set_xlabel("$\\alpha$ (deg)"); ax4.set_ylabel("$L / D$"); ax4.grid(True, alpha=0.3); ax4.legend(loc="best", fontsize=7.8)
    ax5.set_title("Pitching Moment $C_{m,c/4}(\\alpha)$", fontweight="bold"); ax5.set_xlabel("$\\alpha$ (deg)"); ax5.set_ylabel("$C_m$"); ax5.grid(True, alpha=0.3); ax5.legend(loc="best", fontsize=7.8)
    ax6.set_ylim(-0.02, 1.05); ax6.set_title("Transition Locations $X_{tr}(\\alpha)$", fontweight="bold"); ax6.set_xlabel("$\\alpha$ (deg)"); ax6.set_ylabel("$x / c$"); ax6.grid(True, alpha=0.3); ax6.legend(loc="best", fontsize=7, ncol=2)

    plt.savefig(save_path, bbox_inches="tight", dpi=150)
    plt.close(fig)


def save_bl_comparison_plot(
    model_res: dict,
    nf_res: Optional[dict],
    idx_m: int,
    xf_entry: dict,
    alpha_val: float,
    save_path: str,
) -> None:
    xc = model_res["x_c"]
    bl_xf = xf_entry["bl"]
    dna = model_res["dna"]

    fig = plt.figure(figsize=(16, 10), dpi=130)
    gs = gridspec.GridSpec(3, 2, hspace=0.35, wspace=0.22)

    nf_hdr = (
        f" | NeuralFoil ($C_l={nf_res['Cl'][idx_m]:.4f}, C_d={nf_res['Cd'][idx_m]:.5f}$)"
        if nf_res is not None else ""
    )
    fig.suptitle(
        f"Boundary-Layer & $C_p$ Comparison — {model_res['airfoil_name']} @ $\\alpha = {alpha_val:.2f}^\\circ$\n"
        f"AeroMoE_Net ({model_res['model_type']}: $C_l={model_res['Cl'][idx_m]:.4f}, C_d={model_res['Cd'][idx_m]:.5f}$)"
        f"{nf_hdr} vs. XFOIL ($C_l={xf_entry['Cl']:.4f}, C_d={xf_entry['Cd']:.5f}$)",
        fontsize=12, fontweight="bold", y=0.98,
    )

    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(xc, model_res["cp_upper"][idx_m], "b-", lw=2.0, label="AeroMoE_Net Upper $C_p$")
    ax1.plot(xc, model_res["cp_lower"][idx_m], "r-", lw=2.0, label="AeroMoE_Net Lower $C_p$")
    if nf_res is not None:
        ax1.plot(nf_res["x_c"], nf_res["cp_upper"][idx_m], "c--", lw=1.7, label="NeuralFoil Upper $C_p$")
        ax1.plot(nf_res["x_c"], nf_res["cp_lower"][idx_m], "m--", lw=1.7, label="NeuralFoil Lower $C_p$")
    ax1.plot(xc, bl_xf["cp_upper"], "bo", markersize=3.5, mfc="none", label="XFOIL Upper $C_p$")
    ax1.plot(xc, bl_xf["cp_lower"], "rs", markersize=3.5, mfc="none", label="XFOIL Lower $C_p$")
    ax1.invert_yaxis()
    ax1.set_title("Surface Pressure Coefficient $C_p(x/c)$", fontweight="bold")
    ax1.set_xlabel("$x / c$"); ax1.set_ylabel("$C_p$")
    ax1.grid(True, alpha=0.3); ax1.legend(loc="best", fontsize=7.5, ncol=2)

    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(xc, np.abs(model_res["ue_upper"][idx_m]), "b-", lw=2.0, label="AeroMoE_Net Upper $|U_e|$")
    ax2.plot(xc, np.abs(model_res["ue_lower"][idx_m]), "r-", lw=2.0, label="AeroMoE_Net Lower $|U_e|$")
    if nf_res is not None:
        ax2.plot(nf_res["x_c"], nf_res["ue_upper"][idx_m], "c--", lw=1.7, label="NeuralFoil Upper $|U_e|$")
        ax2.plot(nf_res["x_c"], nf_res["ue_lower"][idx_m], "m--", lw=1.7, label="NeuralFoil Lower $|U_e|$")
    ax2.plot(xc, np.abs(bl_xf["ue_upper"]), "bo", markersize=3.5, mfc="none", label="XFOIL Upper $|U_e|$")
    ax2.plot(xc, np.abs(bl_xf["ue_lower"]), "rs", markersize=3.5, mfc="none", label="XFOIL Lower $|U_e|$")
    ax2.set_title("Boundary-Layer Edge Speed $|U_e / V_\\infty|(x/c)$", fontweight="bold")
    ax2.set_xlabel("$x / c$"); ax2.set_ylabel("$|U_e / V_\\infty|$")
    ax2.grid(True, alpha=0.3); ax2.legend(loc="best", fontsize=7.5, ncol=2)

    ax3 = fig.add_subplot(gs[1, 0])
    ax3.plot(xc, model_res["H_upper"][idx_m], "b-", lw=2.0, label="AeroMoE_Net Upper $H$")
    ax3.plot(xc, model_res["H_lower"][idx_m], "r-", lw=2.0, label="AeroMoE_Net Lower $H$")
    if nf_res is not None:
        ax3.plot(nf_res["x_c"], nf_res["H_upper"][idx_m], "c--", lw=1.7, label="NeuralFoil Upper $H$")
        ax3.plot(nf_res["x_c"], nf_res["H_lower"][idx_m], "m--", lw=1.7, label="NeuralFoil Lower $H$")
    ax3.plot(xc, bl_xf["H_upper"], "bo", markersize=3.5, mfc="none", label="XFOIL Upper $H$")
    ax3.plot(xc, bl_xf["H_lower"], "rs", markersize=3.5, mfc="none", label="XFOIL Lower $H$")
    ax3.axhline(3.5, color="crimson", ls="--", lw=1.1, label="Separation ($H=3.5$)")
    h_max_plot = min(max(float(bl_xf["H_upper"].max()), float(model_res["H_upper"][idx_m].max())) * 1.15, 12.0)
    ax3.set_ylim(1.0, max(h_max_plot, 4.0))
    ax3.set_title("Kinematic Shape Parameter $H(x/c) = \\delta^* / \\theta$", fontweight="bold")
    ax3.set_xlabel("$x / c$"); ax3.set_ylabel("$H$")
    ax3.grid(True, alpha=0.3); ax3.legend(loc="best", fontsize=7.5, ncol=2)

    ax4 = fig.add_subplot(gs[1, 1])
    ax4.plot(xc, model_res["theta_upper"][idx_m] * 100.0, "b-", lw=2.0, label="AeroMoE_Net Upper $\\theta$")
    ax4.plot(xc, model_res["theta_lower"][idx_m] * 100.0, "r-", lw=2.0, label="AeroMoE_Net Lower $\\theta$")
    if nf_res is not None:
        ax4.plot(nf_res["x_c"], nf_res["theta_upper"][idx_m] * 100.0, "c--", lw=1.7, label="NeuralFoil Upper $\\theta$")
        ax4.plot(nf_res["x_c"], nf_res["theta_lower"][idx_m] * 100.0, "m--", lw=1.7, label="NeuralFoil Lower $\\theta$")
    ax4.plot(xc, bl_xf["theta_upper"] * 100.0, "bo", markersize=3.5, mfc="none", label="XFOIL Upper $\\theta$")
    ax4.plot(xc, bl_xf["theta_lower"] * 100.0, "rs", markersize=3.5, mfc="none", label="XFOIL Lower $\\theta$")
    ax4.set_title("Momentum Thickness $\\theta(x/c)$ (% Chord)", fontweight="bold")
    ax4.set_xlabel("$x / c$"); ax4.set_ylabel("$\\theta$ (% c)")
    ax4.grid(True, alpha=0.3); ax4.legend(loc="best", fontsize=7.5, ncol=2)

    ax5 = fig.add_subplot(gs[2, 0])
    ax5.plot(xc, model_res["dstar_upper"][idx_m] * 100.0, "b-", lw=2.0, label="AeroMoE_Net Upper $\\delta^*$")
    ax5.plot(xc, model_res["dstar_lower"][idx_m] * 100.0, "r-", lw=2.0, label="AeroMoE_Net Lower $\\delta^*$")
    if nf_res is not None:
        ax5.plot(nf_res["x_c"], nf_res["dstar_upper"][idx_m] * 100.0, "c--", lw=1.7, label="NeuralFoil Upper $\\delta^*$")
        ax5.plot(nf_res["x_c"], nf_res["dstar_lower"][idx_m] * 100.0, "m--", lw=1.7, label="NeuralFoil Lower $\\delta^*$")
    ax5.plot(xc, bl_xf["dstar_upper"] * 100.0, "bo", markersize=3.5, mfc="none", label="XFOIL Upper $\\delta^*$")
    ax5.plot(xc, bl_xf["dstar_lower"] * 100.0, "rs", markersize=3.5, mfc="none", label="XFOIL Lower $\\delta^*$")
    ax5.set_title("Displacement Thickness $\\delta^*(x/c)$ (% Chord)", fontweight="bold")
    ax5.set_xlabel("$x / c$"); ax5.set_ylabel("$\\delta^*$ (% c)")
    ax5.grid(True, alpha=0.3); ax5.legend(loc="best", fontsize=7.5, ncol=2)

    ax6 = fig.add_subplot(gs[2, 1])
    px = dna["panel_x"]
    ax6.plot(px[0, :], px[1, :], "k-", lw=2.0, label="Airfoil")
    ax6.fill(px[0, :], px[1, :], color="lightgray", alpha=0.45)

    le_i = int(np.argmin(px[0, :]))
    xu_p, zu_p = px[0, le_i:], px[1, le_i:]
    xl_p, zl_p = px[0, : le_i + 1][::-1], px[1, : le_i + 1][::-1]
    scale_vis = 5.0
    ax6.plot(xu_p, zu_p + scale_vis * np.interp(xu_p, xc, model_res["dstar_upper"][idx_m]), "b-", lw=1.6, label="AeroMoE_Net $\\delta^* \\times 5$")
    ax6.plot(xl_p, zl_p - scale_vis * np.interp(xl_p, xc, model_res["dstar_lower"][idx_m]), "b-", lw=1.6)
    if nf_res is not None:
        ax6.plot(xu_p, zu_p + scale_vis * np.interp(xu_p, nf_res["x_c"], nf_res["dstar_upper"][idx_m]), "m:", lw=1.6, label="NeuralFoil $\\delta^* \\times 5$")
        ax6.plot(xl_p, zl_p - scale_vis * np.interp(xl_p, nf_res["x_c"], nf_res["dstar_lower"][idx_m]), "m:", lw=1.6)
    ax6.plot(xu_p, zu_p + scale_vis * np.interp(xu_p, xc, bl_xf["dstar_upper"]), "r--", lw=1.5, label="XFOIL $\\delta^* \\times 5$")
    ax6.plot(xl_p, zl_p - scale_vis * np.interp(xl_p, xc, bl_xf["dstar_lower"]), "r--", lw=1.5)
    ax6.set_aspect("equal", adjustable="datalim")
    ax6.set_title("Airfoil Profile & Displaced BL Envelope ($\\delta^* \\times 5$)", fontweight="bold")
    ax6.set_xlabel("$x / c$"); ax6.set_ylabel("$z / c$")
    ax6.grid(True, alpha=0.3); ax6.legend(loc="best", fontsize=8)

    plt.savefig(save_path, bbox_inches="tight", dpi=150)
    plt.close(fig)


# ==============================================================================
# 5. SINGLE-AIRFOIL BENCHMARK WORKFLOW
# ==============================================================================
def process_single_airfoil(
    source_item: Tuple[str, Optional[str], Optional[str]],
    predictors: Dict[str, AeroMoE_NetPredictor],
    primary_key: str,
    nf_model_size: Optional[str],
    alphas: np.ndarray,
    Re: float,
    Mach: float,
    Ncrit: float,
    xtr_up: float,
    xtr_lo: float,
    flap_xh: Optional[float],
    flap_def: float,
    xfoil_exe: str,
    output_root: str,
) -> Optional[dict]:
    label_name, coord_file, naca_code = source_item
    folder_name = safe_folder_name(label_name)
    foil_dir = os.path.join(output_root, folder_name)
    os.makedirs(foil_dir, exist_ok=True)

    # 1. Run AeroMoE_Net model(s)
    model_res_dict: Dict[str, dict] = {}
    for m_key, pred_obj in predictors.items():
        res_m = pred_obj.solve(
            alpha=alphas, Re=Re, Mach=Mach, Ncrit=Ncrit,
            xtr_up=xtr_up, xtr_lo=xtr_lo, coord_file=coord_file, naca=naca_code,
            flap_hinge_x=flap_xh, flap_deflection_deg=flap_def,
        )
        model_res_dict[m_key] = res_m

    model_res = model_res_dict[primary_key]
    panel_x   = model_res["dna"]["panel_x"]
    t_max     = model_res["dna"]["geo"]["t_max"]

    # 2. Run NeuralFoil competitor benchmark (if enabled and installed)
    nf_res = None
    if nf_model_size is not None and HAS_NEURALFOIL:
        nf_res = run_neuralfoil_evaluation(
            panel_x=panel_x,
            alphas=alphas,
            Re=Re,
            Mach=Mach,
            Ncrit=Ncrit,
            xtr_up=xtr_up,
            xtr_lo=xtr_lo,
            t_max=t_max,
            model_size=nf_model_size,
        )

    dat_out = os.path.join(foil_dir, f"{folder_name}_160panel.dat")
    with open(dat_out, "w") as f:
        f.write(f"{model_res['airfoil_name']}\n")
        for i in range(panel_x.shape[1]):
            f.write(f"{panel_x[0, i]:.6f} {panel_x[1, i]:.6f}\n")

    # 3. Run XFOIL 6.99 on the exact same 160-panel geometry
    xfoil_map, xfoil_ms = run_xfoil_polar_and_bl(
        panel_x=panel_x,
        alphas=alphas,
        Re=Re,
        Mach=Mach,
        Ncrit=Ncrit,
        xtr_up=xtr_up,
        xtr_lo=xtr_lo,
        xfoil_exe=xfoil_exe,
    )

    # 4. Save Polar Comparison Plot
    polar_plot_path = os.path.join(foil_dir, "1_polar_comparison.png")
    save_polar_comparison_plot(model_res_dict, primary_key, nf_res, xfoil_map, xfoil_ms, polar_plot_path)

    # 5. Save Polar Comparison CSV & Compute Head-to-Head Error Metrics
    polar_csv_path = os.path.join(foil_dir, "polar_comparison.csv")
    aeromoe_err_cl, aeromoe_err_cd, aeromoe_err_logcd, aeromoe_err_cm, aeromoe_err_xtu, aeromoe_err_xtl = [], [], [], [], [], []
    nf_err_cl, nf_err_cd, nf_err_logcd, nf_err_cm, nf_err_xtu, nf_err_xtl = [], [], [], [], [], []

    with open(polar_csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "alpha_deg", "XFOIL_conv",
            "AeroMoE_Net_Cl", "NeuralFoil_Cl", "XFOIL_Cl", "AeroMoE_Net_Err_Cl", "NF_Err_Cl",
            "AeroMoE_Net_Cd", "NeuralFoil_Cd", "XFOIL_Cd", "AeroMoE_Net_Err_Cd_Cnt", "NF_Err_Cd_Cnt",
            "AeroMoE_Net_Cm", "NeuralFoil_Cm", "XFOIL_Cm", "AeroMoE_Net_Err_Cm", "NF_Err_Cm",
            "AeroMoE_Net_Xtr_u", "NeuralFoil_Xtr_u", "XFOIL_Xtr_u",
            "AeroMoE_Net_Xtr_l", "NeuralFoil_Xtr_l", "XFOIL_Xtr_l",
        ])
        for idx, a_val in enumerate(model_res["alpha"]):
            a_key = round(float(a_val), 3)
            m_cl  = float(model_res["Cl"][idx])
            m_cd  = float(model_res["Cd"][idx])
            m_cm  = float(model_res["Cm"][idx])
            m_xtu = float(model_res["Xtr_up"][idx])
            m_xtl = float(model_res["Xtr_lo"][idx])

            n_cl  = float(nf_res["Cl"][idx])     if nf_res is not None else np.nan
            n_cd  = float(nf_res["Cd"][idx])     if nf_res is not None else np.nan
            n_cm  = float(nf_res["Cm"][idx])     if nf_res is not None else np.nan
            n_xtu = float(nf_res["Xtr_up"][idx]) if nf_res is not None else np.nan
            n_xtl = float(nf_res["Xtr_lo"][idx]) if nf_res is not None else np.nan

            if a_key in xfoil_map:
                xf = xfoil_map[a_key]
                x_cl, x_cd, x_cm = xf["Cl"], xf["Cd"], xf["Cm"]
                x_xtu, x_xtl = xf["Xtr_up"], xf["Xtr_lo"]

                aeromoe_err_cl.append(abs(m_cl - x_cl))
                aeromoe_err_cd.append(abs(m_cd - x_cd) * 1e4)
                aeromoe_err_logcd.append(abs(np.log10(max(m_cd, 1e-5)) - np.log10(max(x_cd, 1e-5))))
                aeromoe_err_cm.append(abs(m_cm - x_cm))
                aeromoe_err_xtu.append(abs(m_xtu - x_xtu))
                aeromoe_err_xtl.append(abs(m_xtl - x_xtl))

                if nf_res is not None:
                    nf_err_cl.append(abs(n_cl - x_cl))
                    nf_err_cd.append(abs(n_cd - x_cd) * 1e4)
                    nf_err_logcd.append(abs(np.log10(max(n_cd, 1e-5)) - np.log10(max(x_cd, 1e-5))))
                    nf_err_cm.append(abs(n_cm - x_cm))
                    nf_err_xtu.append(abs(n_xtu - x_xtu))
                    nf_err_xtl.append(abs(n_xtl - x_xtl))

                writer.writerow([
                    f"{a_key:.2f}", "True",
                    f"{m_cl:.5f}", f"{n_cl:.5f}", f"{x_cl:.5f}", f"{abs(m_cl-x_cl):.5f}", f"{abs(n_cl-x_cl):.5f}",
                    f"{m_cd:.6f}", f"{n_cd:.6f}", f"{x_cd:.6f}", f"{abs(m_cd-x_cd)*1e4:.2f}", f"{abs(n_cd-x_cd)*1e4:.2f}",
                    f"{m_cm:.5f}", f"{n_cm:.5f}", f"{x_cm:.5f}", f"{abs(m_cm-x_cm):.5f}", f"{abs(n_cm-x_cm):.5f}",
                    f"{m_xtu:.4f}", f"{n_xtu:.4f}", f"{x_xtu:.4f}",
                    f"{m_xtl:.4f}", f"{n_xtl:.4f}", f"{x_xtl:.4f}",
                ])
            else:
                writer.writerow([
                    f"{a_key:.2f}", "False",
                    f"{m_cl:.5f}", f"{n_cl:.5f}", "NaN", "NaN", "NaN",
                    f"{m_cd:.6f}", f"{n_cd:.6f}", "NaN", "NaN", "NaN",
                    f"{m_cm:.5f}", f"{n_cm:.5f}", "NaN", "NaN", "NaN",
                    f"{m_xtu:.4f}", f"{n_xtu:.4f}", "NaN",
                    f"{m_xtl:.4f}", f"{n_xtl:.4f}", "NaN",
                ])

    # 6. Save Boundary-Layer Comparison Plots
    bl_alphas_with_dump = [a for a, d in xfoil_map.items() if d.get("bl") is not None]
    if bl_alphas_with_dump:
        target_bl_alphas = []
        for pref_a in [2.0, 6.0, 10.0]:
            best_a = min(bl_alphas_with_dump, key=lambda x: abs(x - pref_a))
            if best_a not in target_bl_alphas:
                target_bl_alphas.append(best_a)

        for rank_i, a_sel in enumerate(target_bl_alphas, 2):
            idx_m = int(np.argmin(np.abs(model_res["alpha"] - a_sel)))
            xf_entry = xfoil_map[a_sel]
            bl_plot_path = os.path.join(foil_dir, f"{rank_i}_bl_comparison_alpha_{a_sel:+.1f}deg.png")
            save_bl_comparison_plot(model_res, nf_res, idx_m, xf_entry, a_sel, bl_plot_path)

    n_conv = len(aeromoe_err_cl)
    summary_stats = {
        "airfoil": folder_name,
        "n_total": len(alphas),
        "n_xfoil_conv": n_conv,
        "aeromoe_cl_mae": float(np.mean(aeromoe_err_cl)) if n_conv > 0 else np.nan,
        "nf_cl_mae": float(np.mean(nf_err_cl)) if (n_conv > 0 and nf_err_cl) else np.nan,
        "aeromoe_cd_cnt_mae": float(np.mean(aeromoe_err_cd)) if n_conv > 0 else np.nan,
        "nf_cd_cnt_mae": float(np.mean(nf_err_cd)) if (n_conv > 0 and nf_err_cd) else np.nan,
        "aeromoe_logcd_mae": float(np.mean(aeromoe_err_logcd)) if n_conv > 0 else np.nan,
        "nf_logcd_mae": float(np.mean(nf_err_logcd)) if (n_conv > 0 and nf_err_logcd) else np.nan,
        "aeromoe_cm_mae": float(np.mean(aeromoe_err_cm)) if n_conv > 0 else np.nan,
        "nf_cm_mae": float(np.mean(nf_err_cm)) if (n_conv > 0 and nf_err_cm) else np.nan,
        "aeromoe_xtu_mae": float(np.mean(aeromoe_err_xtu)) if n_conv > 0 else np.nan,
        "nf_xtu_mae": float(np.mean(nf_err_xtu)) if (n_conv > 0 and nf_err_xtu) else np.nan,
        "aeromoe_ms": model_res["elapsed_ms"],
        "nf_ms": nf_res["elapsed_ms"] if nf_res is not None else np.nan,
        "xfoil_ms": xfoil_ms,
    }

    nf_col_hdr = f"NeuralFoil ({nf_model_size})" if nf_model_size else "NeuralFoil (OFF)"
    txt_path = os.path.join(foil_dir, "summary_metrics.txt")
    with open(txt_path, "w") as f:
        f.write("=" * 88 + "\n")
        f.write(f" AIRFOIL BENCHMARK : {model_res['airfoil_name']} (vs. XFOIL 6.99 Ground Truth)\n")
        f.write("=" * 88 + "\n")
        f.write(f" Flow Conditions   : Re={Re:.2e}, Mach={Mach:.3f}, Ncrit={Ncrit:.1f}, Trip=({xtr_up:.2f}, {xtr_lo:.2f})\n")
        f.write(f" XFOIL Convergence : {n_conv} / {len(alphas)} angles converged ({xfoil_ms:.1f} ms)\n")
        f.write("-" * 88 + "\n")
        if n_conv > 0:
            f.write(f" {'Metric':<22} | {'AeroMoE_Net ('+primary_key+')':>24} | {nf_col_hdr:>24}\n")
            f.write("-" * 88 + "\n")
            f.write(f" {'Cl MAE':<22} | {summary_stats['aeromoe_cl_mae']:24.5f} | {summary_stats['nf_cl_mae']:24.5f}\n")
            f.write(f" {'Cd MAE (Counts)':<22} | {summary_stats['aeromoe_cd_cnt_mae']:24.2f} | {summary_stats['nf_cd_cnt_mae']:24.2f}\n")
            f.write(f" {'log10(Cd) MAE':<22} | {summary_stats['aeromoe_logcd_mae']:24.5f} | {summary_stats['nf_logcd_mae']:24.5f}\n")
            f.write(f" {'Cm MAE':<22} | {summary_stats['aeromoe_cm_mae']:24.5f} | {summary_stats['nf_cm_mae']:24.5f}\n")
            f.write(f" {'Xtr_up MAE (x/c)':<22} | {summary_stats['aeromoe_xtu_mae']:24.5f} | {summary_stats['nf_xtu_mae']:24.5f}\n")
            f.write(f" {'Runtime (ms)':<22} | {summary_stats['aeromoe_ms']:24.2f} | {summary_stats['nf_ms']:24.2f}\n")
        f.write("=" * 88 + "\n")

    return summary_stats


# ==============================================================================
# 6. MAIN CLI & GROUP EXECUTION LOOP
# ==============================================================================
def _safe_nanmean(values: List[float]) -> float:
    arr = np.asarray(values, dtype=np.float64)
    finite = arr[np.isfinite(arr)]
    return float(np.mean(finite)) if finite.size > 0 else float("nan")


def main():
    warnings.filterwarnings("ignore")
    parser = argparse.ArgumentParser(
        description="Benchmark AeroMoE_Net (128/256/512/Ensemble) vs. XFOIL 6.99 (and optional NeuralFoil)"
    )
    parser.add_argument("--airfoils-dir", type=str, default=DEFAULT_AIRFOILS_DIR)
    parser.add_argument("--naca", nargs="+", type=str, default=None,
                        help="List of NACA codes to benchmark (e.g. --naca 0012 2412 4412 5312).")
    parser.add_argument("--xfoil-exe", type=str, default=DEFAULT_XFOIL_EXE)
    parser.add_argument("--models-dir", type=str, default=DEFAULT_MODELS_DIR)
    parser.add_argument("--output-dir", type=str, default=DEFAULT_OUTPUT_DIR)

    parser.add_argument("--max-foils", type=int, default=10)
    parser.add_argument("--filter", type=str, default=None)
    parser.add_argument("-m", "--model", type=str, default="ensemble", choices=["128", "256", "512", "ensemble"])
    parser.add_argument("--compare-all", action="store_true",
                        help="Overlay all 4 AeroMoE_Net models (128, 256, 512, Ensemble) + XFOIL 6.99.")
    parser.add_argument("--nf-size", type=str, default="xxxlarge",
                        choices=["xxsmall", "xsmall", "small", "medium", "large", "xlarge", "xxlarge", "xxxlarge"],
                        help="NeuralFoil model_size for competitor curve (Default: xxxlarge).")
    parser.add_argument("--no-nf", action="store_true",
                        help="Disable NeuralFoil competitor evaluation (benchmark purely AeroMoE_Net vs. XFOIL 6.99).")

    parser.add_argument("--aseq", nargs=3, type=float, default=[-18.0, 18.0, 1.0], metavar=("START", "END", "STEP"))
    parser.add_argument("-r", "--re", type=float, default=3.0e6)
    parser.add_argument("--mach", type=float, default=0.15)
    parser.add_argument("--ncrit", type=float, default=9.0)
    parser.add_argument("--xtr", nargs=2, type=float, default=[1.0, 1.0], metavar=("UP", "LO"))
    parser.add_argument("--flap", nargs=2, type=float, default=None, metavar=("X_HINGE", "DEF_DEG"))

    args = parser.parse_args()

    resolved_xfoil = args.xfoil_exe if os.path.exists(args.xfoil_exe) else shutil.which(args.xfoil_exe)
    if not resolved_xfoil:
        print(f"[-] FATAL: xfoil.exe not found at '{args.xfoil_exe}'")
        sys.exit(1)
    args.xfoil_exe = resolved_xfoil

    os.makedirs(args.output_dir, exist_ok=True)

    work_items: List[Tuple[str, Optional[str], Optional[str]]] = []
    if args.naca:
        for nc in args.naca:
            work_items.append((f"NACA_{nc}", None, nc))
    else:
        foil_files = discover_airfoil_files(args.airfoils_dir, max_foils=args.max_foils, name_filter=args.filter)
        for fp in foil_files:
            work_items.append((os.path.splitext(os.path.basename(fp))[0], fp, None))

    predictors: Dict[str, AeroMoE_NetPredictor] = {}
    primary_key = args.model.upper()

    if args.compare_all:
        for mk in ["128", "256", "512", "ENSEMBLE"]:
            predictors[mk] = AeroMoE_NetPredictor(model_type=mk.lower(), models_dir=args.models_dir)
    else:
        predictors[primary_key] = AeroMoE_NetPredictor(model_type=args.model, models_dir=args.models_dir)

    nf_active_size = None if (args.no_nf or not HAS_NEURALFOIL) else args.nf_size

    s_a, e_a, st_a = args.aseq
    alphas   = np.arange(s_a, e_a + st_a * 0.001, st_a, dtype=np.float32)
    flap_xh  = args.flap[0] if args.flap is not None else None
    flap_def = args.flap[1] if args.flap is not None else 0.0

    print("=" * 98)
    print(" BENCHMARK: AEROMOE_NET vs. XFOIL 6.99")
    print("=" * 98)
    print(f"  AeroMoE_Net Models : {', '.join(predictors.keys())}")
    print(f"  NeuralFoil Curve   : {'ACTIVE (' + nf_active_size + ')' if nf_active_size else 'DISABLED'}")
    print(f"  Sweep Range        : alpha in [{s_a:.1f}, {e_a:.1f}] deg | Re = {args.re:.2e} | Mach = {args.mach:.3f}")
    print(f"  Output Root        : {args.output_dir}")
    print("=" * 98)

    all_summaries = []
    pbar = tqdm(work_items, desc="Benchmarking Airfoils", ncols=98)
    for item in pbar:
        pbar.set_postfix(Airfoil=item[0][:18])
        try:
            stats = process_single_airfoil(
                source_item=item,
                predictors=predictors,
                primary_key=primary_key,
                nf_model_size=nf_active_size,
                alphas=alphas,
                Re=args.re,
                Mach=args.mach,
                Ncrit=args.ncrit,
                xtr_up=args.xtr[0],
                xtr_lo=args.xtr[1],
                flap_xh=flap_xh,
                flap_def=flap_def,
                xfoil_exe=args.xfoil_exe,
                output_root=args.output_dir,
            )
            if stats is not None:
                all_summaries.append(stats)
        except Exception as e:
            print(f"\n[!] Skipped '{item[0]}' due to error: {e}")

    global_csv = os.path.join(args.output_dir, "GLOBAL_SUMMARY.csv")
    with open(global_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "Airfoil", "Total_Alphas", "XFOIL_Converged",
            "AeroMoE_Net_Cl_MAE", "NF_Cl_MAE",
            "AeroMoE_Net_Cd_Counts_MAE", "NF_Cd_Counts_MAE",
            "AeroMoE_Net_log10Cd_MAE", "NF_log10Cd_MAE",
            "AeroMoE_Net_Cm_MAE", "NF_Cm_MAE",
            "AeroMoE_Net_Xtr_up_MAE", "NF_Xtr_up_MAE",
            "AeroMoE_Net_ms", "NF_ms", "XFOIL_ms",
        ])
        for s in all_summaries:
            writer.writerow([
                s["airfoil"], s["n_total"], s["n_xfoil_conv"],
                f"{s['aeromoe_cl_mae']:.5f}", f"{s['nf_cl_mae']:.5f}",
                f"{s['aeromoe_cd_cnt_mae']:.2f}", f"{s['nf_cd_cnt_mae']:.2f}",
                f"{s['aeromoe_logcd_mae']:.5f}", f"{s['nf_logcd_mae']:.5f}",
                f"{s['aeromoe_cm_mae']:.5f}", f"{s['nf_cm_mae']:.5f}",
                f"{s['aeromoe_xtu_mae']:.5f}", f"{s['nf_xtu_mae']:.5f}",
                f"{s['aeromoe_ms']:.2f}", f"{s['nf_ms']:.2f}", f"{s['xfoil_ms']:.1f}",
            ])

    valid_s = [s for s in all_summaries if s["n_xfoil_conv"] > 0]
    nf_col_hdr = f"NeuralFoil ({nf_active_size})" if nf_active_size else "NeuralFoil (OFF)"
    print("\n" + "=" * 98)
    print(f" COMPARISON COMPLETE — {len(all_summaries)} AIRFOIL FOLDERS SAVED IN: {os.path.abspath(args.output_dir)}")
    print("-" * 98)
    if valid_s:
        print(f" {'Global Mean Metric (vs. XFOIL 6.99)':<36} | {'AeroMoE_Net ('+primary_key+')':>24} | {nf_col_hdr:>24}")
        print("-" * 98)
        print(f" {'Mean Cl MAE':<36} | {_safe_nanmean([s['aeromoe_cl_mae'] for s in valid_s]):24.4f} | {_safe_nanmean([s['nf_cl_mae'] for s in valid_s]):24.4f}")
        print(f" {'Mean Cd MAE (Drag Counts)':<36} | {_safe_nanmean([s['aeromoe_cd_cnt_mae'] for s in valid_s]):24.2f} | {_safe_nanmean([s['nf_cd_cnt_mae'] for s in valid_s]):24.2f}")
        print(f" {'Mean log10(Cd) MAE':<36} | {_safe_nanmean([s['aeromoe_logcd_mae'] for s in valid_s]):24.4f} | {_safe_nanmean([s['nf_logcd_mae'] for s in valid_s]):24.4f}")
        print(f" {'Mean Cm MAE':<36} | {_safe_nanmean([s['aeromoe_cm_mae'] for s in valid_s]):24.4f} | {_safe_nanmean([s['nf_cm_mae'] for s in valid_s]):24.4f}")
        print(f" {'Mean Xtr_up MAE (x/c)':<36} | {_safe_nanmean([s['aeromoe_xtu_mae'] for s in valid_s]):24.4f} | {_safe_nanmean([s['nf_xtu_mae'] for s in valid_s]):24.4f}")
        print(f" {'Mean Runtime per Polar (ms)':<36} | {_safe_nanmean([s['aeromoe_ms'] for s in valid_s]):24.2f} | {_safe_nanmean([s['nf_ms'] for s in valid_s]):24.2f}")
    print("=" * 98)


if __name__ == "__main__":
    main()
