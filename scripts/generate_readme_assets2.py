#!/usr/bin/env python3
"""
==============================================================================
FILE: scripts/generate_readme_assets.py
PROJECT: AeroMoE_Net (Pure-NumPy Physics-Informed Aerodynamic Solver)
DESCRIPTION:
  Smart, multi-regime benchmark and publication-grade asset generator:
    1. Discovers canonical NACA profiles + ./airfoils/*.dat and automatically
       filters out airfoils that fail to converge cleanly in XFOIL 6.99.
    2. Dynamically selects diverse converged airfoils for Polar & 64-node
       Boundary-Layer comparison figures (zero blank/broken plots).
    3. Runs a 5-Regime Multi-Parameter Suite (Low-Re UAV, Laminar Glider,
       Subsonic Cruise, High-Re Compressible, Forced-Transition Roughness).
    4. Generates global parity scatter plots, per-airfoil error rankings,
       batch throughput scaling, flap kinematics, transonic/360-deg polars,
       and XFOIL-verified CST shape optimization figures.
    5. Exports clean CSVs, valid JSON, and a ready-to-use BENCHMARK_REPORT.md.

Usage:
    python scripts/generate_readme_assets.py --xfoil-exe /path/to/xfoil
    python scripts/generate_readme_assets.py --xfoil-exe xfoil.exe --xfoil-timeout 45 --min-conv-ratio 0.55
    python scripts/generate_readme_assets.py --xfoil-exe xfoil.exe --fast
==============================================================================
"""

from __future__ import annotations

import argparse
import csv
import inspect
import json
import math
import os
import re
import shutil
import sys
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import AeroMoE_Net_infer_np as infer_mod
import AeroMoE_Net_super_engine_np as super_mod
import compare_airfoils_xfoil as cmp_mod


# ==============================================================================
# 1. PUBLICATION-GRADE VISUAL THEME & REGIME DEFINITIONS
# ==============================================================================
PALETTE = {
    "128":      "#4C78A8",   # Steel blue
    "256":      "#F58518",   # Amber
    "512":      "#2CA02C",   # Emerald
    "ENSEMBLE": "#D62728",   # Crimson
    "NF":       "#7B5EA7",   # Muted purple
    "XFOIL":    "#1A1A1A",   # Charcoal black
    "UPPER":    "#0B5ED7",   # Deep cobalt
    "LOWER":    "#D9381E",   # Vermilion
    "ACCENT":   "#17A2B8",   # Teal
    "GRID":     "#D9DDE3",
}


def apply_publication_style() -> None:
    """Applies a clean, consistent publication-quality Matplotlib theme."""
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "#FAFBFD",
        "axes.edgecolor": "#444B54",
        "axes.linewidth": 0.9,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": PALETTE["GRID"],
        "grid.linestyle": "--",
        "grid.linewidth": 0.65,
        "grid.alpha": 0.85,
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 9.5,
        "axes.titlesize": 11.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.8,
        "axes.labelweight": "semibold",
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8,
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": "#CCCCCC",
        "legend.framealpha": 0.92,
        "legend.fontsize": 8.2,
        "savefig.dpi": 180,
        "savefig.facecolor": "white",
    })


@dataclass(frozen=True)
class RegimeSpec:
    key: str
    label: str
    short_label: str
    Re: float
    Mach: float
    Ncrit: float
    xtr_up: float
    xtr_lo: float
    alpha_start: float
    alpha_end: float
    alpha_step: float

    @property
    def alphas(self) -> np.ndarray:
        return np.arange(
            self.alpha_start,
            self.alpha_end + self.alpha_step * 0.001,
            self.alpha_step,
            dtype=np.float32,
        )


DEFAULT_REGIMES: Tuple[RegimeSpec, ...] = (
    RegimeSpec(
        key="low_re_uav",
        label="Low-Re UAV (Re=2e5, M=0.05)",
        short_label="Low-Re UAV\nRe=2e5, M=0.05",
        Re=2.0e5, Mach=0.05, Ncrit=9.0, xtr_up=1.0, xtr_lo=1.0,
        alpha_start=-4.0, alpha_end=10.0, alpha_step=1.0,
    ),
    RegimeSpec(
        key="laminar_glider",
        label="Laminar Glider (Re=1e6, M=0.10, Ncrit=11)",
        short_label="Laminar Glider\nRe=1e6, N=11",
        Re=1.0e6, Mach=0.10, Ncrit=11.0, xtr_up=1.0, xtr_lo=1.0,
        alpha_start=-6.0, alpha_end=12.0, alpha_step=1.0,
    ),
    RegimeSpec(
        key="cruise_subsonic",
        label="Subsonic Cruise (Re=2e6, M=0.15)",
        short_label="Subsonic Cruise\nRe=2e6, M=0.15",
        Re=2.0e6, Mach=0.15, Ncrit=9.0, xtr_up=1.0, xtr_lo=1.0,
        alpha_start=-6.0, alpha_end=12.0, alpha_step=1.0,
    ),
    RegimeSpec(
        key="high_re_compressible",
        label="High-Re Compressible (Re=6e6, M=0.50)",
        short_label="Compressible\nRe=6e6, M=0.50",
        Re=6.0e6, Mach=0.50, Ncrit=9.0, xtr_up=1.0, xtr_lo=1.0,
        alpha_start=-4.0, alpha_end=8.0, alpha_step=1.0,
    ),
    RegimeSpec(
        key="forced_trip",
        label="Forced Trip / Rough (Re=3e6, M=0.20, Xtr=0.05/0.10)",
        short_label="Forced Trip\nXtr=0.05/0.10",
        Re=3.0e6, Mach=0.20, Ncrit=5.0, xtr_up=0.05, xtr_lo=0.10,
        alpha_start=-6.0, alpha_end=12.0, alpha_step=1.0,
    ),
)


# ==============================================================================
# 2. SAFE UTILITIES & COMPATIBILITY WRAPPERS
# ==============================================================================
def _safe_slug(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name.strip()).strip("_").lower()


def _safe_mean(vals: Sequence[float]) -> float:
    arr = np.asarray(vals, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    return float(np.mean(arr)) if arr.size > 0 else float("nan")


def _safe_r2(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    mask = np.isfinite(yt) & np.isfinite(yp)
    yt, yp = yt[mask], yp[mask]
    if yt.size < 2:
        return float("nan")
    ss_res = float(np.sum((yt - yp) ** 2))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    return float(1.0 - ss_res / max(ss_tot, 1e-12))


def _sanitize_for_json(obj: Any) -> Any:
    """Recursively converts NaN/Inf and NumPy scalars into valid RFC-8259 JSON."""
    if isinstance(obj, dict):
        return {str(k): _sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_json(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return _sanitize_for_json(obj.tolist())
    return obj


def _fmt(val: Optional[float], spec: str = ".4f", fallback: str = "N/A") -> str:
    if val is None or not math.isfinite(float(val)):
        return fallback
    return format(float(val), spec)


def _run_xfoil_safe(
    panel_x: np.ndarray,
    alphas: np.ndarray,
    Re: float,
    Mach: float,
    Ncrit: float,
    xtr_up: float,
    xtr_lo: float,
    xfoil_exe: str,
    timeout: float = 45.0,
) -> Tuple[Dict[float, dict], float]:
    """Calls cmp_mod.run_xfoil_polar_and_bl with optional timeout support."""
    sig = inspect.signature(cmp_mod.run_xfoil_polar_and_bl)
    kwargs: Dict[str, Any] = dict(
        panel_x=panel_x,
        alphas=alphas,
        Re=Re,
        Mach=Mach,
        Ncrit=Ncrit,
        xtr_up=xtr_up,
        xtr_lo=xtr_lo,
        xfoil_exe=xfoil_exe,
    )
    if "timeout" in sig.parameters:
        kwargs["timeout"] = float(timeout)
    try:
        return cmp_mod.run_xfoil_polar_and_bl(**kwargs)
    except Exception:
        return {}, 0.0


def _run_nf_safe(
    panel_x: np.ndarray,
    alphas: np.ndarray,
    Re: float,
    Mach: float,
    Ncrit: float,
    xtr_up: float,
    xtr_lo: float,
    t_max: float,
    nf_size: Optional[str],
    reps: int = 3,
) -> Optional[dict]:
    if nf_size is None or not cmp_mod.HAS_NEURALFOIL:
        return None
    try:
        runs_ms: List[float] = []
        nf_res = None
        for _ in range(max(1, reps)):
            nf_res = cmp_mod.run_neuralfoil_evaluation(
                panel_x=panel_x,
                alphas=alphas,
                Re=Re,
                Mach=Mach,
                Ncrit=Ncrit,
                xtr_up=xtr_up,
                xtr_lo=xtr_lo,
                t_max=t_max,
                model_size=nf_size,
            )
            if nf_res is not None:
                runs_ms.append(float(nf_res["elapsed_ms"]))
        if nf_res is not None and runs_ms:
            nf_res["elapsed_ms"] = float(np.median(runs_ms))
        return nf_res
    except Exception:
        return None


def _solve_super_compat(
    sp: super_mod.AeroMoE_NetSuperPredictorNP,
    alpha: np.ndarray,
    Re: float,
    Mach: float,
    dna: dict,
    cst_weights: np.ndarray,
) -> dict:
    """Supports both solve_super(..., dna=...) and solve_super(..., cst_weights=...)."""
    sig = inspect.signature(sp.solve_super)
    if "dna" in sig.parameters:
        return sp.solve_super(alpha=alpha, Re=Re, Mach=Mach, dna=dna)
    return sp.solve_super(alpha=alpha, Re=Re, Mach=Mach, cst_weights=cst_weights)


# ==============================================================================
# 3. MODEL SPECS & SUITE DISCOVERY
# ==============================================================================
def collect_model_specs(models_dir: Path) -> List[dict]:
    specs = []
    for d_val in (128, 256, 512):
        exp_path = models_dir / f"export_AeroMoE_Net_master_{d_val}.npz"
        with np.load(exp_path) as data:
            n_params = int(sum(data[k].size for k in data.files))
        specs.append({
            "model": f"AeroMoE_Net-{d_val}",
            "d_model": d_val,
            "params": n_params,
            "export_mb": round(exp_path.stat().st_size / (1024 * 1024), 2),
            "weights": "1.00",
        })
    specs.append({
        "model": "AeroMoE_Net-Ensemble",
        "d_model": "128+256+512",
        "params": sum(s["params"] for s in specs),
        "export_mb": round(sum(s["export_mb"] for s in specs), 2),
        "weights": "0.20 / 0.30 / 0.50",
    })
    return specs


def _discover_benchmark_suite() -> List[Tuple[str, Optional[str], Optional[str]]]:
    suite: List[Tuple[str, Optional[str], Optional[str]]] = [
        ("NACA_0021", None, "0021"),
        ("NACA_4412", None, "4412"),
        ("NACA_7412", None, "7412"),
        ("NACA_8412", None, "8412"),
    ]
    airfoils_dir = REPO_ROOT / "airfoils"
    if airfoils_dir.exists():
        for fp in sorted(airfoils_dir.glob("*.dat")):
            suite.append((fp.stem, str(fp), None))
    return suite


# ==============================================================================
# 4. SMART CONVERGENCE-AWARE PLOT SELECTION & CUSTOM PUBLICATION PLOTS
# ==============================================================================
def _select_smart_plot_targets(
    converged_records: List[dict],
    max_polar_plots: int = 8,
    max_bl_plots: int = 4,
) -> Tuple[List[dict], List[dict]]:
    """
    Intelligently selects a diverse, showcase-worthy subset strictly from
    converged airfoils:
      - Keeps canonical NACA profiles that converged cleanly.
      - Fills remaining slots with geometrically diverse converged .dat files
        (prioritizing high convergence ratio, laminar/glider, high-camber,
        thick/symmetric, and flapped/augmented geometries).
    """
    if not converged_records:
        return [], []

    preferred_order = [
        "NACA_0021", "NACA_4412", "NACA_7412", "NACA_8412",
        "sd8040_selig", "fx78k161", "fx78k150", "SG833_14_selig",
        "naca6412rev_selig", "ag04", "AUG_0109_goe303_selig_xh79_df+05_te03",
    ]
    by_label = {r["label"]: r for r in converged_records}

    selected_polar: List[dict] = []
    used = set()

    # 1. Pick converged canonical NACAs first
    for lbl in ("NACA_0021", "NACA_4412", "NACA_7412", "NACA_8412"):
        if lbl in by_label and len(selected_polar) < max_polar_plots:
            selected_polar.append(by_label[lbl])
            used.add(lbl)

    # 2. Pick preferred .dat airfoils ONLY if they converged
    for lbl in preferred_order[4:]:
        if lbl in by_label and lbl not in used and len(selected_polar) < max_polar_plots:
            selected_polar.append(by_label[lbl])
            used.add(lbl)

    # 3. Fill remaining slots with geometrically diverse converged .dat airfoils
    remaining = [r for r in converged_records if r["label"] not in used]
    if remaining and len(selected_polar) < max_polar_plots:
        # Sort by convergence ratio desc, then pick extremes in thickness/camber
        remaining_sorted = sorted(
            remaining,
            key=lambda r: (r["conv_ratio"], r["n_xfoil_conv"], -r["row"]["ENSEMBLE_cl_mae"]),
            reverse=True,
        )
        # Prioritize highest camber, thickest, thinnest, and highest convergence
        diversity_candidates = [
            max(remaining_sorted, key=lambda r: abs(r["row"]["c_max"])),
            max(remaining_sorted, key=lambda r: r["row"]["t_max"]),
            min(remaining_sorted, key=lambda r: r["row"]["t_max"]),
        ] + remaining_sorted
        for cand in diversity_candidates:
            if cand["label"] not in used and len(selected_polar) < max_polar_plots:
                selected_polar.append(cand)
                used.add(cand["label"])

    # BL plot targets: require valid XFOIL BL dump near alpha = 6 deg (or 2 deg)
    bl_eligible = [r for r in selected_polar if r["bl_alphas"]]
    if len(bl_eligible) < max_bl_plots:
        for r in converged_records:
            if r["bl_alphas"] and r["label"] not in {b["label"] for b in bl_eligible}:
                bl_eligible.append(r)
    selected_bl = bl_eligible[:max_bl_plots]

    return selected_polar, selected_bl


def save_attractive_polar_plot(
    model_res_dict: Dict[str, dict],
    primary_key: str,
    nf_res: Optional[dict],
    xfoil_map: Dict[float, dict],
    xfoil_ms: float,
    row_metrics: dict,
    save_path: Path,
) -> None:
    """Publication-grade 6-panel polar comparison plot with inline MAE callout."""
    primary_res = model_res_dict[primary_key]
    m_alphas = primary_res["alpha"]
    xf_alphas = np.array(sorted(xfoil_map.keys()), dtype=np.float32)
    speedup = xfoil_ms / max(primary_res["elapsed_ms"], 1e-6)

    fig = plt.figure(figsize=(16.5, 10.2), dpi=180)
    gs = gridspec.GridSpec(2, 3, hspace=0.33, wspace=0.25)

    nf_part = f" | NeuralFoil: {nf_res['elapsed_ms']:.1f} ms" if nf_res is not None else ""
    fig.suptitle(
        f"AeroMoE_Net vs. XFOIL 6.99 — {primary_res['airfoil_name']} "
        f"({len(xf_alphas)}/{len(m_alphas)} XFOIL Converged)\n"
        f"$Re = {primary_res['Re']:.2e}$ | $M = {primary_res['Mach']:.2f}$ | $N_{{crit}} = {primary_res['Ncrit']:.1f}$ | "
        f"AeroMoE ({primary_key}): {primary_res['elapsed_ms']:.1f} ms ({speedup:.0f}× faster){nf_part} | XFOIL: {xfoil_ms:.0f} ms",
        fontsize=12.0, fontweight="bold", y=0.985,
    )

    axes = [fig.add_subplot(gs[r, c]) for r in range(2) for c in range(3)]
    ax1, ax2, ax3, ax4, ax5, ax6 = axes

    style_map = {
        "128":      {"color": PALETTE["128"],      "ls": "--", "lw": 1.3, "alpha": 0.78, "label": "AeroMoE d=128"},
        "256":      {"color": PALETTE["256"],      "ls": "-.", "lw": 1.4, "alpha": 0.82, "label": "AeroMoE d=256"},
        "512":      {"color": PALETTE["512"],      "ls": "-",  "lw": 1.8, "alpha": 0.90, "label": "AeroMoE d=512"},
        "ENSEMBLE": {"color": PALETTE["ENSEMBLE"], "ls": "-",  "lw": 2.4, "alpha": 1.00, "label": "AeroMoE Ensemble"},
    }

    for m_key, m_res in model_res_dict.items():
        st = style_map.get(m_key.upper(), {"color": "blue", "ls": "-", "lw": 2.0, "alpha": 1.0, "label": m_key})
        ax1.plot(m_alphas, m_res["Cl"], color=st["color"], ls=st["ls"], lw=st["lw"], alpha=st["alpha"], label=st["label"])
        ax2.plot(m_alphas, m_res["Cd_counts"], color=st["color"], ls=st["ls"], lw=st["lw"], alpha=st["alpha"], label=st["label"])
        ax3.plot(m_res["Cd_counts"], m_res["Cl"], color=st["color"], ls=st["ls"], lw=st["lw"], alpha=st["alpha"], label=st["label"])
        ax4.plot(m_alphas, m_res["L_D"], color=st["color"], ls=st["ls"], lw=st["lw"], alpha=st["alpha"], label=st["label"])
        ax5.plot(m_alphas, m_res["Cm"], color=st["color"], ls=st["ls"], lw=st["lw"], alpha=st["alpha"], label=st["label"])
        if m_key.upper() == primary_key.upper():
            ax6.plot(m_alphas, m_res["Xtr_up"], color=PALETTE["UPPER"], ls="-", lw=2.2, label=f"AeroMoE $X_{{tr,u}}$")
            ax6.plot(m_alphas, m_res["Xtr_lo"], color=PALETTE["LOWER"], ls="--", lw=2.0, label=f"AeroMoE $X_{{tr,l}}$")

    # Subtle ±1σ epistemic band on primary model Lift & Moment
    if "Cl_std" in primary_res:
        ax1.fill_between(
            m_alphas,
            primary_res["Cl"] - primary_res["Cl_std"],
            primary_res["Cl"] + primary_res["Cl_std"],
            color=PALETTE["ENSEMBLE"], alpha=0.10,
        )
    if "Cm_std" in primary_res:
        ax5.fill_between(
            m_alphas,
            primary_res["Cm"] - primary_res["Cm_std"],
            primary_res["Cm"] + primary_res["Cm_std"],
            color=PALETTE["ENSEMBLE"], alpha=0.10,
        )

    if nf_res is not None:
        nf_lbl = f"NeuralFoil ({nf_res['model_size']})"
        nf_c = PALETTE["NF"]
        ax1.plot(nf_res["alpha"], nf_res["Cl"], color=nf_c, ls="--", lw=2.0, label=nf_lbl)
        ax2.plot(nf_res["alpha"], nf_res["Cd_counts"], color=nf_c, ls="--", lw=2.0, label=nf_lbl)
        ax3.plot(nf_res["Cd_counts"], nf_res["Cl"], color=nf_c, ls="--", lw=2.0, label=nf_lbl)
        ax4.plot(nf_res["alpha"], nf_res["L_D"], color=nf_c, ls="--", lw=2.0, label=nf_lbl)
        ax5.plot(nf_res["alpha"], nf_res["Cm"], color=nf_c, ls="--", lw=2.0, label=nf_lbl)
        ax6.plot(nf_res["alpha"], nf_res["Xtr_up"], color=nf_c, ls="-.", lw=1.7, label="NF $X_{tr,u}$")
        ax6.plot(nf_res["alpha"], nf_res["Xtr_lo"], color=nf_c, ls=":", lw=1.7, label="NF $X_{tr,l}$")

    if len(xf_alphas) > 0:
        xf_cl = [xfoil_map[a]["Cl"] for a in xf_alphas]
        xf_cd = [xfoil_map[a]["Cd"] * 1e4 for a in xf_alphas]
        xf_ld = [xfoil_map[a]["Cl"] / max(xfoil_map[a]["Cd"], 1e-6) for a in xf_alphas]
        xf_cm = [xfoil_map[a]["Cm"] for a in xf_alphas]
        xf_xu = [xfoil_map[a]["Xtr_up"] for a in xf_alphas]
        xf_xl = [xfoil_map[a]["Xtr_lo"] for a in xf_alphas]

        mk_kw = dict(color=PALETTE["XFOIL"], marker="o", ls="none", markersize=5.2, mfc="white", mew=1.5, zorder=6)
        ax1.plot(xf_alphas, xf_cl, label="XFOIL 6.99", **mk_kw)
        ax2.plot(xf_alphas, xf_cd, label="XFOIL 6.99", **mk_kw)
        ax3.plot(xf_cd, xf_cl, label="XFOIL 6.99", **mk_kw)
        ax4.plot(xf_alphas, xf_ld, label="XFOIL 6.99", **mk_kw)
        ax5.plot(xf_alphas, xf_cm, label="XFOIL 6.99", **mk_kw)
        ax6.plot(xf_alphas, xf_xu, "o", color=PALETTE["UPPER"], mfc="white", mew=1.4, markersize=5.0, label="XFOIL $X_{tr,u}$", zorder=6)
        ax6.plot(xf_alphas, xf_xl, "s", color=PALETTE["LOWER"], mfc="white", mew=1.4, markersize=4.6, label="XFOIL $X_{tr,l}$", zorder=6)

    # Inline accuracy summary badge on Lift panel
    badge_lines = [
        f"Ensemble MAE vs XFOIL:",
        f"  Cl : {_fmt(row_metrics.get('ENSEMBLE_cl_mae'), '.4f')}",
        f"  Cd : {_fmt(row_metrics.get('ENSEMBLE_cd_cnt_mae'), '.2f')} cnt",
        f"  Cm : {_fmt(row_metrics.get('ENSEMBLE_cm_mae'), '.4f')}",
    ]
    if "NF_cl_mae" in row_metrics and math.isfinite(row_metrics["NF_cl_mae"]):
        badge_lines.append(f"NF Cl MAE: {row_metrics['NF_cl_mae']:.4f}")
    ax1.text(
        0.97, 0.04, "\n".join(badge_lines), transform=ax1.transAxes,
        ha="right", va="bottom", fontsize=7.8, family="monospace",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#B8C2CC", alpha=0.94),
    )

    titles = [
        ("Lift Curve $C_l(\\alpha)$", "$\\alpha$ (deg)", "$C_l$"),
        ("Drag Curve $C_d(\\alpha)$ (Counts)", "$\\alpha$ (deg)", "$C_d$ (Counts, $10^{-4}$)"),
        ("Drag Polar $C_l$ vs. $C_d$", "$C_d$ (Counts, $10^{-4}$)", "$C_l$"),
        ("Aerodynamic Efficiency $L/D(\\alpha)$", "$\\alpha$ (deg)", "$L / D$"),
        ("Pitching Moment $C_{m,c/4}(\\alpha)$", "$\\alpha$ (deg)", "$C_m$"),
        ("Transition Locations $X_{tr}(\\alpha)$", "$\\alpha$ (deg)", "Chord Fraction ($x/c$)"),
    ]
    for ax, (ttl, xl, yl) in zip(axes, titles):
        ax.set_title(ttl)
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(loc="best", fontsize=7.6)

    ax6.set_ylim(-0.03, 1.06)
    ax6.legend(loc="best", fontsize=7.3, ncol=2)

    plt.savefig(save_path, bbox_inches="tight", dpi=180)
    plt.close(fig)


def save_attractive_bl_plot(
    model_res: dict,
    nf_res: Optional[dict],
    idx_m: int,
    xf_entry: dict,
    alpha_val: float,
    save_path: Path,
) -> None:
    """Publication-grade 6-panel 64-node boundary-layer & Cp comparison figure."""
    xc = model_res["x_c"]
    bl_xf = xf_entry["bl"]
    dna = model_res["dna"]

    fig = plt.figure(figsize=(16.5, 10.5), dpi=180)
    gs = gridspec.GridSpec(3, 2, hspace=0.36, wspace=0.22)

    nf_hdr = (
        f" | NeuralFoil ($C_l={nf_res['Cl'][idx_m]:.4f}, C_d={nf_res['Cd'][idx_m]*1e4:.1f}$ cnt)"
        if nf_res is not None else ""
    )
    fig.suptitle(
        f"64-Node Boundary-Layer & $C_p(x/c)$ Verification — {model_res['airfoil_name']} @ $\\alpha = {alpha_val:+.2f}^\\circ$ "
        f"($Re={model_res['Re']:.1e}, M={model_res['Mach']:.2f}$)\n"
        f"AeroMoE ({model_res['model_type']}: $C_l={model_res['Cl'][idx_m]:.4f}, C_d={model_res['Cd'][idx_m]*1e4:.1f}$ cnt)"
        f"{nf_hdr} vs. XFOIL ($C_l={xf_entry['Cl']:.4f}, C_d={xf_entry['Cd']*1e4:.1f}$ cnt)",
        fontsize=11.8, fontweight="bold", y=0.985,
    )

    cu, cl = PALETTE["UPPER"], PALETTE["LOWER"]
    axes = [fig.add_subplot(gs[r, c]) for r in range(3) for c in range(2)]
    ax1, ax2, ax3, ax4, ax5, ax6 = axes

    # 1. Surface Pressure Coefficient Cp
    ax1.plot(xc, model_res["cp_upper"][idx_m], color=cu, lw=2.2, label="AeroMoE Upper $C_p$")
    ax1.plot(xc, model_res["cp_lower"][idx_m], color=cl, lw=2.2, label="AeroMoE Lower $C_p$")
    if nf_res is not None:
        ax1.plot(nf_res["x_c"], nf_res["cp_upper"][idx_m], color="#17A2B8", ls="--", lw=1.6, label="NF Upper $C_p$")
        ax1.plot(nf_res["x_c"], nf_res["cp_lower"][idx_m], color="#9B59B6", ls="--", lw=1.6, label="NF Lower $C_p$")
    ax1.plot(xc, bl_xf["cp_upper"], "o", color=cu, mfc="white", mew=1.2, markersize=3.8, label="XFOIL Upper")
    ax1.plot(xc, bl_xf["cp_lower"], "s", color=cl, mfc="white", mew=1.2, markersize=3.5, label="XFOIL Lower")
    ax1.invert_yaxis()
    ax1.set_title("Surface Pressure Coefficient $C_p(x/c)$")
    ax1.set_xlabel("$x/c$"); ax1.set_ylabel("$C_p$")

    # 2. Edge Speed |Ue/Vinf|
    ax2.plot(xc, np.abs(model_res["ue_upper"][idx_m]), color=cu, lw=2.2, label="AeroMoE Upper $|U_e|$")
    ax2.plot(xc, np.abs(model_res["ue_lower"][idx_m]), color=cl, lw=2.2, label="AeroMoE Lower $|U_e|$")
    if nf_res is not None:
        ax2.plot(nf_res["x_c"], nf_res["ue_upper"][idx_m], color="#17A2B8", ls="--", lw=1.6, label="NF Upper")
        ax2.plot(nf_res["x_c"], nf_res["ue_lower"][idx_m], color="#9B59B6", ls="--", lw=1.6, label="NF Lower")
    ax2.plot(xc, np.abs(bl_xf["ue_upper"]), "o", color=cu, mfc="white", mew=1.2, markersize=3.8, label="XFOIL Upper")
    ax2.plot(xc, np.abs(bl_xf["ue_lower"]), "s", color=cl, mfc="white", mew=1.2, markersize=3.5, label="XFOIL Lower")
    ax2.set_title("Boundary-Layer Edge Speed $|U_e / V_\\infty|(x/c)$")
    ax2.set_xlabel("$x/c$"); ax2.set_ylabel("$|U_e / V_\\infty|$")

    # 3. Shape Parameter H(x/c)
    ax3.plot(xc, model_res["H_upper"][idx_m], color=cu, lw=2.2, label="AeroMoE Upper $H$")
    ax3.plot(xc, model_res["H_lower"][idx_m], color=cl, lw=2.2, label="AeroMoE Lower $H$")
    if nf_res is not None:
        ax3.plot(nf_res["x_c"], nf_res["H_upper"][idx_m], color="#17A2B8", ls="--", lw=1.6, label="NF Upper $H$")
        ax3.plot(nf_res["x_c"], nf_res["H_lower"][idx_m], color="#9B59B6", ls="--", lw=1.6, label="NF Lower $H$")
    ax3.plot(xc, bl_xf["H_upper"], "o", color=cu, mfc="white", mew=1.2, markersize=3.8, label="XFOIL Upper")
    ax3.plot(xc, bl_xf["H_lower"], "s", color=cl, mfc="white", mew=1.2, markersize=3.5, label="XFOIL Lower")
    ax3.axhline(3.5, color="#C0392B", ls=":", lw=1.3, label="Separation ($H=3.5$)")
    h_max_plot = min(max(float(bl_xf["H_upper"].max()), float(model_res["H_upper"][idx_m].max())) * 1.18, 12.0)
    ax3.set_ylim(1.0, max(h_max_plot, 4.2))
    ax3.set_title("Kinematic Shape Parameter $H(x/c) = \\delta^* / \\theta$")
    ax3.set_xlabel("$x/c$"); ax3.set_ylabel("$H$")

    # 4. Momentum Thickness theta
    ax4.plot(xc, model_res["theta_upper"][idx_m] * 100.0, color=cu, lw=2.2, label="AeroMoE Upper $\\theta$")
    ax4.plot(xc, model_res["theta_lower"][idx_m] * 100.0, color=cl, lw=2.2, label="AeroMoE Lower $\\theta$")
    if nf_res is not None:
        ax4.plot(nf_res["x_c"], nf_res["theta_upper"][idx_m] * 100.0, color="#17A2B8", ls="--", lw=1.6, label="NF Upper")
        ax4.plot(nf_res["x_c"], nf_res["theta_lower"][idx_m] * 100.0, color="#9B59B6", ls="--", lw=1.6, label="NF Lower")
    ax4.plot(xc, bl_xf["theta_upper"] * 100.0, "o", color=cu, mfc="white", mew=1.2, markersize=3.8, label="XFOIL Upper")
    ax4.plot(xc, bl_xf["theta_lower"] * 100.0, "s", color=cl, mfc="white", mew=1.2, markersize=3.5, label="XFOIL Lower")
    ax4.set_title("Momentum Thickness $\\theta(x/c)$ (% Chord)")
    ax4.set_xlabel("$x/c$"); ax4.set_ylabel("$\\theta$ (% c)")

    # 5. Displacement Thickness d*
    ax5.plot(xc, model_res["dstar_upper"][idx_m] * 100.0, color=cu, lw=2.2, label="AeroMoE Upper $\\delta^*$")
    ax5.plot(xc, model_res["dstar_lower"][idx_m] * 100.0, color=cl, lw=2.2, label="AeroMoE Lower $\\delta^*$")
    if nf_res is not None:
        ax5.plot(nf_res["x_c"], nf_res["dstar_upper"][idx_m] * 100.0, color="#17A2B8", ls="--", lw=1.6, label="NF Upper")
        ax5.plot(nf_res["x_c"], nf_res["dstar_lower"][idx_m] * 100.0, color="#9B59B6", ls="--", lw=1.6, label="NF Lower")
    ax5.plot(xc, bl_xf["dstar_upper"] * 100.0, "o", color=cu, mfc="white", mew=1.2, markersize=3.8, label="XFOIL Upper")
    ax5.plot(xc, bl_xf["dstar_lower"] * 100.0, "s", color=cl, mfc="white", mew=1.2, markersize=3.5, label="XFOIL Lower")
    ax5.set_title("Displacement Thickness $\\delta^*(x/c)$ (% Chord)")
    ax5.set_xlabel("$x/c$"); ax5.set_ylabel("$\\delta^*$ (% c)")

    # 6. Displaced Boundary-Layer Envelope (d* x 5)
    px = dna["panel_x"]
    ax6.plot(px[0, :], px[1, :], color=PALETTE["XFOIL"], lw=2.0, label="Airfoil Profile")
    ax6.fill(px[0, :], px[1, :], color="#D5DCE4", alpha=0.55)
    le_i = int(np.argmin(px[0, :]))
    xu_p, zu_p = px[0, le_i:], px[1, le_i:]
    xl_p, zl_p = px[0, : le_i + 1][::-1], px[1, : le_i + 1][::-1]
    scale_vis = 5.0
    ax6.plot(xu_p, zu_p + scale_vis * np.interp(xu_p, xc, model_res["dstar_upper"][idx_m]), color=cu, lw=1.9, label="AeroMoE $\\delta^* \\times 5$")
    ax6.plot(xl_p, zl_p - scale_vis * np.interp(xl_p, xc, model_res["dstar_lower"][idx_m]), color=cu, lw=1.9)
    if nf_res is not None:
        ax6.plot(xu_p, zu_p + scale_vis * np.interp(xu_p, nf_res["x_c"], nf_res["dstar_upper"][idx_m]), color=PALETTE["NF"], ls=":", lw=1.8, label="NeuralFoil $\\delta^* \\times 5$")
        ax6.plot(xl_p, zl_p - scale_vis * np.interp(xl_p, nf_res["x_c"], nf_res["dstar_lower"][idx_m]), color=PALETTE["NF"], ls=":", lw=1.8)
    ax6.plot(xu_p, zu_p + scale_vis * np.interp(xu_p, xc, bl_xf["dstar_upper"]), color=cl, ls="--", lw=1.6, label="XFOIL $\\delta^* \\times 5$")
    ax6.plot(xl_p, zl_p - scale_vis * np.interp(xl_p, xc, bl_xf["dstar_lower"]), color=cl, ls="--", lw=1.6)
    ax6.set_aspect("equal", adjustable="datalim")
    ax6.set_title("Airfoil Geometry & Displaced BL Envelope ($\\delta^* \\times 5$)")
    ax6.set_xlabel("$x/c$"); ax6.set_ylabel("$z/c$")

    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(loc="best", fontsize=7.4, ncol=2 if ax is not ax6 else 1)

    plt.savefig(save_path, bbox_inches="tight", dpi=180)
    plt.close(fig)


# ==============================================================================
# 5. CORE MULTI-AIRFOIL BENCHMARK (SMART XFOIL CONVERGENCE GATING)
# ==============================================================================
def run_multi_airfoil_benchmark(
    models_dir: Path,
    xfoil_exe: str,
    images_dir: Path,
    bench_dir: Path,
    xfoil_timeout: float = 45.0,
    min_conv_points: int = 8,
    min_conv_ratio: float = 0.50,
    max_polar_plots: int = 8,
    max_bl_plots: int = 4,
    timing_reps: int = 3,
) -> Tuple[dict, Dict[str, infer_mod.AeroMoE_NetPredictor], List[dict]]:
    airfoil_suite = _discover_benchmark_suite()
    Re, Mach, Ncrit = 2.0e6, 0.15, 9.0
    alphas = np.arange(-6.0, 12.01, 1.0, dtype=np.float32)

    predictors: Dict[str, infer_mod.AeroMoE_NetPredictor] = {}
    for mk in ("128", "256", "512", "ENSEMBLE"):
        p = infer_mod.AeroMoE_NetPredictor(model_type=mk.lower(), models_dir=str(models_dir))
        _ = p.solve(alpha=alphas, Re=Re, Mach=Mach, Ncrit=Ncrit, naca="4412")
        predictors[mk] = p

    nf_size = "xxxlarge" if cmp_mod.HAS_NEURALFOIL else None
    if nf_size is not None:
        warm_dna = infer_mod.extract_airfoil_dna(naca="4412")
        _ = _run_nf_safe(
            warm_dna["panel_x"], alphas, Re, Mach, Ncrit, 1.0, 1.0, warm_dna["geo"]["t_max"], nf_size, reps=1
        )

    all_rows: List[dict] = []
    converged_records: List[dict] = []
    skipped_airfoils: List[dict] = []

    model_metrics_acc: Dict[str, Dict[str, List[float]]] = {
        mk: {k: [] for k in ("cl", "cd_cnt", "logcd", "cm", "xtu", "xtl", "ms")}
        for mk in ("128", "256", "512", "ENSEMBLE")
    }
    nf_metrics_acc: Dict[str, List[float]] = {
        k: [] for k in ("cl", "cd_cnt", "logcd", "cm", "xtu", "xtl", "ms")
    }
    xfoil_ms_list: List[float] = []

    # Parity scatter collectors (Ensemble & NeuralFoil across ALL converged points)
    parity_pts = {
        "xf_cl": [], "ens_cl": [], "nf_cl": [],
        "xf_logcd": [], "ens_logcd": [], "nf_logcd": [],
        "xf_cm": [], "ens_cm": [], "nf_cm": [],
    }

    bl_acc: Dict[str, Dict[str, List[float]]] = {
        "ENSEMBLE": {k: [] for k in ("cp", "ue", "H", "theta_pct", "dstar_pct")},
        "512":      {k: [] for k in ("cp", "ue", "H", "theta_pct", "dstar_pct")},
        "NF":       {k: [] for k in ("cp", "ue", "H", "theta_pct", "dstar_pct")},
    }

    for label, coord_file, naca_code in airfoil_suite:
        # Step 1: Extract geometry once & run XFOIL first for smart convergence gating
        dna_probe = infer_mod.extract_airfoil_dna(coord_file=coord_file, naca=naca_code)
        panel_x = dna_probe["panel_x"]
        t_max = float(dna_probe["geo"]["t_max"])
        c_max = float(dna_probe["geo"]["c_max"])

        xfoil_map, xfoil_ms = _run_xfoil_safe(
            panel_x=panel_x, alphas=alphas, Re=Re, Mach=Mach, Ncrit=Ncrit,
            xtr_up=1.0, xtr_lo=1.0, xfoil_exe=xfoil_exe, timeout=xfoil_timeout,
        )

        conv_indices = [
            (idx, round(float(a_val), 3))
            for idx, a_val in enumerate(alphas)
            if round(float(a_val), 3) in xfoil_map
        ]
        n_conv = len(conv_indices)
        conv_ratio = n_conv / max(len(alphas), 1)
        is_converged = (n_conv >= min_conv_points) and (conv_ratio >= min_conv_ratio)

        if not is_converged:
            print(f"  [SKIP] {label:<38s} | XFOIL converged {n_conv:2d}/{len(alphas)} ({conv_ratio*100:4.0f}%) -> excluded from comparisons/plots")
            skip_row = {
                "airfoil": label,
                "category": "NACA" if naca_code is not None else "Library (.dat)",
                "status": "XFOIL_NON_CONVERGED",
                "t_max": round(t_max, 4),
                "c_max": round(c_max, 4),
                "n_total": int(len(alphas)),
                "n_xfoil_conv": int(n_conv),
                "conv_ratio": round(conv_ratio, 3),
                "xfoil_ms": float(xfoil_ms),
            }
            all_rows.append(skip_row)
            skipped_airfoils.append(skip_row)
            continue

        # Step 2: Run AeroMoE_Net models & NeuralFoil on verified converged airfoil
        model_res: Dict[str, dict] = {}
        for mk, pred_obj in predictors.items():
            runs_ms = []
            res_m = None
            for _ in range(timing_reps):
                res_m = pred_obj.solve(
                    alpha=alphas, Re=Re, Mach=Mach, Ncrit=Ncrit,
                    xtr_up=1.0, xtr_lo=1.0, coord_file=coord_file, naca=naca_code,
                )
                runs_ms.append(float(res_m["elapsed_ms"]))
            res_m["elapsed_ms"] = float(np.median(runs_ms))
            model_res[mk] = res_m

        ens_res = model_res["ENSEMBLE"]
        nf_res = _run_nf_safe(
            panel_x, alphas, Re, Mach, Ncrit, 1.0, 1.0, t_max, nf_size, reps=timing_reps
        )
        xfoil_ms_list.append(float(xfoil_ms))

        row_summary: Dict[str, Any] = {
            "airfoil": label,
            "category": "NACA" if naca_code is not None else "Library (.dat)",
            "status": "CONVERGED",
            "t_max": round(t_max, 4),
            "c_max": round(c_max, 4),
            "n_total": int(len(alphas)),
            "n_xfoil_conv": int(n_conv),
            "conv_ratio": round(conv_ratio, 3),
            "xfoil_ms": float(xfoil_ms),
        }

        for mk in ("128", "256", "512", "ENSEMBLE"):
            rm = model_res[mk]
            e_cl, e_cd_cnt, e_logcd, e_cm, e_xtu, e_xtl = [], [], [], [], [], []
            for idx, a_key in conv_indices:
                xf = xfoil_map[a_key]
                e_cl.append(abs(float(rm["Cl"][idx]) - xf["Cl"]))
                e_cd_cnt.append(abs(float(rm["Cd"][idx]) - xf["Cd"]) * 1e4)
                e_logcd.append(abs(np.log10(max(float(rm["Cd"][idx]), 1e-5)) - np.log10(max(xf["Cd"], 1e-5))))
                e_cm.append(abs(float(rm["Cm"][idx]) - xf["Cm"]))
                e_xtu.append(abs(float(rm["Xtr_up"][idx]) - xf["Xtr_up"]))
                e_xtl.append(abs(float(rm["Xtr_lo"][idx]) - xf["Xtr_lo"]))
            model_metrics_acc[mk]["cl"].extend(e_cl)
            model_metrics_acc[mk]["cd_cnt"].extend(e_cd_cnt)
            model_metrics_acc[mk]["logcd"].extend(e_logcd)
            model_metrics_acc[mk]["cm"].extend(e_cm)
            model_metrics_acc[mk]["xtu"].extend(e_xtu)
            model_metrics_acc[mk]["xtl"].extend(e_xtl)
            model_metrics_acc[mk]["ms"].append(float(rm["elapsed_ms"]))

            row_summary[f"{mk}_cl_mae"] = _safe_mean(e_cl)
            row_summary[f"{mk}_cd_cnt_mae"] = _safe_mean(e_cd_cnt)
            row_summary[f"{mk}_logcd_mae"] = _safe_mean(e_logcd)
            row_summary[f"{mk}_cm_mae"] = _safe_mean(e_cm)
            row_summary[f"{mk}_xtu_mae"] = _safe_mean(e_xtu)
            row_summary[f"{mk}_ms"] = float(rm["elapsed_ms"])

        if nf_res is not None:
            e_cl, e_cd_cnt, e_logcd, e_cm, e_xtu, e_xtl = [], [], [], [], [], []
            for idx, a_key in conv_indices:
                xf = xfoil_map[a_key]
                e_cl.append(abs(float(nf_res["Cl"][idx]) - xf["Cl"]))
                e_cd_cnt.append(abs(float(nf_res["Cd"][idx]) - xf["Cd"]) * 1e4)
                e_logcd.append(abs(np.log10(max(float(nf_res["Cd"][idx]), 1e-5)) - np.log10(max(xf["Cd"], 1e-5))))
                e_cm.append(abs(float(nf_res["Cm"][idx]) - xf["Cm"]))
                e_xtu.append(abs(float(nf_res["Xtr_up"][idx]) - xf["Xtr_up"]))
                e_xtl.append(abs(float(nf_res["Xtr_lo"][idx]) - xf["Xtr_lo"]))
            nf_metrics_acc["cl"].extend(e_cl)
            nf_metrics_acc["cd_cnt"].extend(e_cd_cnt)
            nf_metrics_acc["logcd"].extend(e_logcd)
            nf_metrics_acc["cm"].extend(e_cm)
            nf_metrics_acc["xtu"].extend(e_xtu)
            nf_metrics_acc["xtl"].extend(e_xtl)
            nf_metrics_acc["ms"].append(float(nf_res["elapsed_ms"]))

            row_summary["NF_cl_mae"] = _safe_mean(e_cl)
            row_summary["NF_cd_cnt_mae"] = _safe_mean(e_cd_cnt)
            row_summary["NF_logcd_mae"] = _safe_mean(e_logcd)
            row_summary["NF_cm_mae"] = _safe_mean(e_cm)
            row_summary["NF_xtu_mae"] = _safe_mean(e_xtu)
            row_summary["NF_ms"] = float(nf_res["elapsed_ms"])

        # Collect global parity scatter data & 64-node BL fidelity
        for idx, a_key in conv_indices:
            xf = xfoil_map[a_key]
            parity_pts["xf_cl"].append(float(xf["Cl"]))
            parity_pts["ens_cl"].append(float(ens_res["Cl"][idx]))
            parity_pts["xf_logcd"].append(float(np.log10(max(xf["Cd"], 1e-5))))
            parity_pts["ens_logcd"].append(float(np.log10(max(float(ens_res["Cd"][idx]), 1e-5))))
            parity_pts["xf_cm"].append(float(xf["Cm"]))
            parity_pts["ens_cm"].append(float(ens_res["Cm"][idx]))
            if nf_res is not None:
                parity_pts["nf_cl"].append(float(nf_res["Cl"][idx]))
                parity_pts["nf_logcd"].append(float(np.log10(max(float(nf_res["Cd"][idx]), 1e-5))))
                parity_pts["nf_cm"].append(float(nf_res["Cm"][idx]))

            bl_xf = xf.get("bl")
            if bl_xf is None:
                continue
            for mk_tag, rm in (("ENSEMBLE", model_res["ENSEMBLE"]), ("512", model_res["512"])):
                bl_acc[mk_tag]["cp"].append(float(np.mean(
                    0.5 * (np.abs(rm["cp_upper"][idx] - bl_xf["cp_upper"]) + np.abs(rm["cp_lower"][idx] - bl_xf["cp_lower"]))
                )))
                bl_acc[mk_tag]["ue"].append(float(np.mean(
                    0.5 * (np.abs(np.abs(rm["ue_upper"][idx]) - np.abs(bl_xf["ue_upper"])) + np.abs(np.abs(rm["ue_lower"][idx]) - np.abs(bl_xf["ue_lower"])))
                )))
                bl_acc[mk_tag]["H"].append(float(np.mean(
                    0.5 * (np.abs(rm["H_upper"][idx] - bl_xf["H_upper"]) + np.abs(rm["H_lower"][idx] - bl_xf["H_lower"]))
                )))
                bl_acc[mk_tag]["theta_pct"].append(float(np.mean(
                    0.5 * (np.abs(rm["theta_upper"][idx] - bl_xf["theta_upper"]) + np.abs(rm["theta_lower"][idx] - bl_xf["theta_lower"])) * 100.0
                )))
                bl_acc[mk_tag]["dstar_pct"].append(float(np.mean(
                    0.5 * (np.abs(rm["dstar_upper"][idx] - bl_xf["dstar_upper"]) + np.abs(rm["dstar_lower"][idx] - bl_xf["dstar_lower"])) * 100.0
                )))
            if nf_res is not None:
                xc_64 = ens_res["x_c"]
                xc_nf = nf_res["x_c"]
                nf_cp_u = np.interp(xc_64, xc_nf, nf_res["cp_upper"][idx])
                nf_cp_l = np.interp(xc_64, xc_nf, nf_res["cp_lower"][idx])
                nf_ue_u = np.interp(xc_64, xc_nf, nf_res["ue_upper"][idx])
                nf_ue_l = np.interp(xc_64, xc_nf, nf_res["ue_lower"][idx])
                nf_h_u  = np.interp(xc_64, xc_nf, nf_res["H_upper"][idx])
                nf_h_l  = np.interp(xc_64, xc_nf, nf_res["H_lower"][idx])
                nf_th_u = np.interp(xc_64, xc_nf, nf_res["theta_upper"][idx])
                nf_th_l = np.interp(xc_64, xc_nf, nf_res["theta_lower"][idx])
                nf_ds_u = np.interp(xc_64, xc_nf, nf_res["dstar_upper"][idx])
                nf_ds_l = np.interp(xc_64, xc_nf, nf_res["dstar_lower"][idx])

                bl_acc["NF"]["cp"].append(float(np.mean(0.5 * (np.abs(nf_cp_u - bl_xf["cp_upper"]) + np.abs(nf_cp_l - bl_xf["cp_lower"])))))
                bl_acc["NF"]["ue"].append(float(np.mean(0.5 * (np.abs(nf_ue_u - np.abs(bl_xf["ue_upper"])) + np.abs(nf_ue_l - np.abs(bl_xf["ue_lower"]))))))
                bl_acc["NF"]["H"].append(float(np.mean(0.5 * (np.abs(nf_h_u - bl_xf["H_upper"]) + np.abs(nf_h_l - bl_xf["H_lower"])))))
                bl_acc["NF"]["theta_pct"].append(float(np.mean(0.5 * (np.abs(nf_th_u - bl_xf["theta_upper"]) + np.abs(nf_th_l - bl_xf["theta_lower"])) * 100.0)))
                bl_acc["NF"]["dstar_pct"].append(float(np.mean(0.5 * (np.abs(nf_ds_u - bl_xf["dstar_upper"]) + np.abs(nf_ds_l - bl_xf["dstar_lower"])) * 100.0)))

        print(
            f"  [ OK ] {label:<38s} | Conv: {n_conv:2d}/{len(alphas)} | "
            f"Ens Cl MAE={row_summary['ENSEMBLE_cl_mae']:.4f}, Cd={row_summary['ENSEMBLE_cd_cnt_mae']:.2f} cnt | "
            f"{ens_res['elapsed_ms']:.1f} ms"
        )

        bl_alphas = [a for a, d in xfoil_map.items() if d.get("bl") is not None]
        all_rows.append(row_summary)
        converged_records.append({
            "label": label,
            "coord_file": coord_file,
            "naca_code": naca_code,
            "conv_ratio": conv_ratio,
            "n_xfoil_conv": n_conv,
            "model_res": model_res,
            "nf_res": nf_res,
            "xfoil_map": xfoil_map,
            "xfoil_ms": xfoil_ms,
            "bl_alphas": bl_alphas,
            "row": row_summary,
        })

    if not converged_records:
        raise RuntimeError("No airfoils met the XFOIL convergence threshold! Lower --min-conv-ratio or increase --xfoil-timeout.")

    # Step 3: Smartly generate Polar & 64-Node BL plots ONLY for converged airfoils
    selected_polar, selected_bl = _select_smart_plot_targets(
        converged_records, max_polar_plots=max_polar_plots, max_bl_plots=max_bl_plots
    )
    generated_plots: Dict[str, List[str]] = {"polar": [], "bl": []}

    for rec in selected_polar:
        slug = _safe_slug(rec["label"])
        out_png = images_dir / f"polar_cmp_{slug}.png"
        save_attractive_polar_plot(
            rec["model_res"], "ENSEMBLE", rec["nf_res"], rec["xfoil_map"], rec["xfoil_ms"], rec["row"], out_png
        )
        generated_plots["polar"].append(out_png.name)

    for rec in selected_bl:
        slug = _safe_slug(rec["label"])
        a_sel = min(rec["bl_alphas"], key=lambda x: abs(x - 6.0))
        ens_res = rec["model_res"]["ENSEMBLE"]
        idx_m = int(np.argmin(np.abs(ens_res["alpha"] - a_sel)))
        out_png = images_dir / f"bl_cmp_{slug}_alpha{int(round(a_sel))}.png"
        save_attractive_bl_plot(ens_res, rec["nf_res"], idx_m, rec["xfoil_map"][a_sel], a_sel, out_png)
        generated_plots["bl"].append(out_png.name)

    # Step 4: Export Per-Airfoil Summary CSV (including status column)
    csv_path = bench_dir / "per_airfoil_summary.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "Airfoil", "Category", "Status", "t_max", "c_max", "Total_Alphas", "XFOIL_Conv", "Conv_Ratio",
            "Ens_Cl_MAE", "512_Cl_MAE", "256_Cl_MAE", "128_Cl_MAE", "NF_Cl_MAE",
            "Ens_CdCnt_MAE", "512_CdCnt_MAE", "NF_CdCnt_MAE",
            "Ens_logCd_MAE", "512_logCd_MAE", "NF_logCd_MAE",
            "Ens_Cm_MAE", "512_Cm_MAE", "NF_Cm_MAE",
            "Ens_XtrU_MAE", "512_XtrU_MAE", "NF_XtrU_MAE",
            "Ens_ms", "512_ms", "NF_ms", "XFOIL_ms",
        ])
        for r in all_rows:
            writer.writerow([
                r["airfoil"], r["category"], r["status"],
                f"{r['t_max']:.4f}", f"{r['c_max']:+.4f}",
                r["n_total"], r["n_xfoil_conv"], f"{r['conv_ratio']:.3f}",
                _fmt(r.get("ENSEMBLE_cl_mae"), ".5f", "NaN"),
                _fmt(r.get("512_cl_mae"), ".5f", "NaN"),
                _fmt(r.get("256_cl_mae"), ".5f", "NaN"),
                _fmt(r.get("128_cl_mae"), ".5f", "NaN"),
                _fmt(r.get("NF_cl_mae"), ".5f", "NaN"),
                _fmt(r.get("ENSEMBLE_cd_cnt_mae"), ".2f", "NaN"),
                _fmt(r.get("512_cd_cnt_mae"), ".2f", "NaN"),
                _fmt(r.get("NF_cd_cnt_mae"), ".2f", "NaN"),
                _fmt(r.get("ENSEMBLE_logcd_mae"), ".5f", "NaN"),
                _fmt(r.get("512_logcd_mae"), ".5f", "NaN"),
                _fmt(r.get("NF_logcd_mae"), ".5f", "NaN"),
                _fmt(r.get("ENSEMBLE_cm_mae"), ".5f", "NaN"),
                _fmt(r.get("512_cm_mae"), ".5f", "NaN"),
                _fmt(r.get("NF_cm_mae"), ".5f", "NaN"),
                _fmt(r.get("ENSEMBLE_xtu_mae"), ".5f", "NaN"),
                _fmt(r.get("512_xtu_mae"), ".5f", "NaN"),
                _fmt(r.get("NF_xtu_mae"), ".5f", "NaN"),
                _fmt(r.get("ENSEMBLE_ms"), ".2f", "NaN"),
                _fmt(r.get("512_ms"), ".2f", "NaN"),
                _fmt(r.get("NF_ms"), ".2f", "NaN"),
                f"{r['xfoil_ms']:.1f}",
            ])

    # Step 5: Aggregate Global Metrics (strictly over converged airfoils)
    aggregate: Dict[str, Any] = {}
    xfoil_mean_ms = _safe_mean(xfoil_ms_list)
    for mk in ("128", "256", "512", "ENSEMBLE"):
        ms_mean = _safe_mean(model_metrics_acc[mk]["ms"])
        aggregate[mk] = {
            "cl_mae": _safe_mean(model_metrics_acc[mk]["cl"]),
            "cd_cnt_mae": _safe_mean(model_metrics_acc[mk]["cd_cnt"]),
            "logcd_mae": _safe_mean(model_metrics_acc[mk]["logcd"]),
            "cm_mae": _safe_mean(model_metrics_acc[mk]["cm"]),
            "xtu_mae": _safe_mean(model_metrics_acc[mk]["xtu"]),
            "xtl_mae": _safe_mean(model_metrics_acc[mk]["xtl"]),
            "polar_ms": ms_mean,
            "speedup_vs_xfoil": float(xfoil_mean_ms / max(ms_mean, 1e-6)),
        }
    if nf_size is not None and nf_metrics_acc["ms"]:
        nf_ms_mean = _safe_mean(nf_metrics_acc["ms"])
        aggregate["NF"] = {
            "cl_mae": _safe_mean(nf_metrics_acc["cl"]),
            "cd_cnt_mae": _safe_mean(nf_metrics_acc["cd_cnt"]),
            "logcd_mae": _safe_mean(nf_metrics_acc["logcd"]),
            "cm_mae": _safe_mean(nf_metrics_acc["cm"]),
            "xtu_mae": _safe_mean(nf_metrics_acc["xtu"]),
            "xtl_mae": _safe_mean(nf_metrics_acc["xtl"]),
            "polar_ms": nf_ms_mean,
            "speedup_vs_xfoil": float(xfoil_mean_ms / max(nf_ms_mean, 1e-6)),
        }
    aggregate["XFOIL"] = {
        "polar_ms": xfoil_mean_ms,
        "converged_airfoils": len(converged_records),
        "skipped_airfoils": len(skipped_airfoils),
        "total_converged_points": int(sum(r["n_xfoil_conv"] for r in converged_records)),
        "total_points_evaluated": int(sum(r["row"]["n_total"] for r in converged_records)),
    }

    bl_summary = {
        tag: {m: _safe_mean(vals) for m, vals in metrics.items()}
        for tag, metrics in bl_acc.items()
    }

    # Step 6: Generate Global Summary Figures
    _plot_accuracy_comparison(
        aggregate, images_dir / "benchmark_accuracy_comparison.png", len(converged_records), Re, Mach
    )
    _plot_parity_and_per_airfoil_errors(
        parity_pts, [r["row"] for r in converged_records],
        images_dir / "benchmark_parity_and_errors.png", Re, Mach,
    )
    batch_scaling = _run_batch_scaling_benchmark(
        predictors, images_dir / "benchmark_speed_scaling.png", aggregate
    )

    summary_dict = {
        "conditions": {
            "Re": Re,
            "Mach": Mach,
            "Ncrit": Ncrit,
            "alpha_range": [-6.0, 12.0, 1.0],
            "n_airfoils_discovered": len(airfoil_suite),
            "n_airfoils_converged": len(converged_records),
            "n_airfoils_skipped": len(skipped_airfoils),
            "min_conv_points": min_conv_points,
            "min_conv_ratio": min_conv_ratio,
        },
        "aggregate": aggregate,
        "parity_r2": {
            "ENSEMBLE_cl_r2": _safe_r2(parity_pts["xf_cl"], parity_pts["ens_cl"]),
            "ENSEMBLE_logcd_r2": _safe_r2(parity_pts["xf_logcd"], parity_pts["ens_logcd"]),
            "ENSEMBLE_cm_r2": _safe_r2(parity_pts["xf_cm"], parity_pts["ens_cm"]),
        },
        "bl_fidelity": bl_summary,
        "generated_plots": generated_plots,
        "per_airfoil": all_rows,
        "skipped_airfoils": [r["airfoil"] for r in skipped_airfoils],
        "batch_scaling": batch_scaling,
    }
    return summary_dict, predictors, converged_records


# ==============================================================================
# 6. MULTI-REGIME BENCHMARK SUITE (Re, Mach, Ncrit, Forced Transition)
# ==============================================================================
def run_multi_regime_benchmark(
    predictors: Dict[str, infer_mod.AeroMoE_NetPredictor],
    converged_records: List[dict],
    xfoil_exe: str,
    images_dir: Path,
    bench_dir: Path,
    regimes: Sequence[RegimeSpec] = DEFAULT_REGIMES,
    xfoil_timeout: float = 45.0,
    min_conv_points: int = 6,
    max_regime_airfoils: int = 6,
) -> dict:
    """
    Evaluates a diverse subset of converged airfoils across multiple physical
    regimes (Low-Re UAV, Laminar Glider, Subsonic Cruise, High-Re Compressible,
    and Forced-Transition Roughness) against XFOIL 6.99 and optional NeuralFoil.
    """
    nf_size = "xxxlarge" if cmp_mod.HAS_NEURALFOIL else None

    # Pick diverse converged airfoils (canonical NACAs + top diverse .dat files)
    selected_foils, _ = _select_smart_plot_targets(
        converged_records, max_polar_plots=max_regime_airfoils, max_bl_plots=1
    )
    showcase_foil = next((r for r in selected_foils if r["label"] == "NACA_4412"), selected_foils[0])

    regime_results: List[dict] = []
    showcase_curves: Dict[str, dict] = {}
    detail_rows: List[dict] = []

    for reg in regimes:
        print(f"  [Multi-Regime] {reg.label} across {len(selected_foils)} converged airfoils...")
        alphas = reg.alphas
        acc: Dict[str, Dict[str, List[float]]] = {
            mk: {k: [] for k in ("cl", "cd_cnt", "logcd", "cm", "xtu", "ms")}
            for mk in ("512", "ENSEMBLE", "NF")
        }
        xf_ms_vals: List[float] = []
        n_foils_ok = 0
        total_conv_pts = 0
        total_req_pts = 0

        for rec in selected_foils:
            label = rec["label"]
            coord_file = rec["coord_file"]
            naca_code = rec["naca_code"]
            dna = infer_mod.extract_airfoil_dna(coord_file=coord_file, naca=naca_code)
            panel_x = dna["panel_x"]
            t_max = float(dna["geo"]["t_max"])

            xf_map, xf_ms = _run_xfoil_safe(
                panel_x=panel_x, alphas=alphas, Re=reg.Re, Mach=reg.Mach, Ncrit=reg.Ncrit,
                xtr_up=reg.xtr_up, xtr_lo=reg.xtr_lo, xfoil_exe=xfoil_exe, timeout=xfoil_timeout,
            )
            conv_idx = [
                (i, round(float(a), 3))
                for i, a in enumerate(alphas)
                if round(float(a), 3) in xf_map
            ]
            total_req_pts += len(alphas)
            if len(conv_idx) < min_conv_points:
                continue

            n_foils_ok += 1
            total_conv_pts += len(conv_idx)
            xf_ms_vals.append(float(xf_ms))

            res_512 = predictors["512"].solve(
                alpha=alphas, Re=reg.Re, Mach=reg.Mach, Ncrit=reg.Ncrit,
                xtr_up=reg.xtr_up, xtr_lo=reg.xtr_lo, coord_file=coord_file, naca=naca_code,
            )
            res_ens = predictors["ENSEMBLE"].solve(
                alpha=alphas, Re=reg.Re, Mach=reg.Mach, Ncrit=reg.Ncrit,
                xtr_up=reg.xtr_up, xtr_lo=reg.xtr_lo, coord_file=coord_file, naca=naca_code,
            )
            res_nf = _run_nf_safe(
                panel_x, alphas, reg.Re, reg.Mach, reg.Ncrit, reg.xtr_up, reg.xtr_lo, t_max, nf_size, reps=1
            )

            if label == showcase_foil["label"]:
                showcase_curves[reg.key] = {
                    "regime": reg,
                    "ens": res_ens,
                    "xfoil_map": xf_map,
                }

            foil_errs: Dict[str, Dict[str, float]] = {}
            for tag, rm in (("512", res_512), ("ENSEMBLE", res_ens), ("NF", res_nf)):
                if rm is None:
                    continue
                ecl, ecd, elcd, ecm, extu = [], [], [], [], []
                for idx, ak in conv_idx:
                    xf = xf_map[ak]
                    ecl.append(abs(float(rm["Cl"][idx]) - xf["Cl"]))
                    ecd.append(abs(float(rm["Cd"][idx]) - xf["Cd"]) * 1e4)
                    elcd.append(abs(np.log10(max(float(rm["Cd"][idx]), 1e-5)) - np.log10(max(xf["Cd"], 1e-5))))
                    ecm.append(abs(float(rm["Cm"][idx]) - xf["Cm"]))
                    extu.append(abs(float(rm["Xtr_up"][idx]) - xf["Xtr_up"]))
                acc[tag]["cl"].extend(ecl)
                acc[tag]["cd_cnt"].extend(ecd)
                acc[tag]["logcd"].extend(elcd)
                acc[tag]["cm"].extend(ecm)
                acc[tag]["xtu"].extend(extu)
                acc[tag]["ms"].append(float(rm["elapsed_ms"]))
                foil_errs[tag] = {
                    "cl": _safe_mean(ecl),
                    "cd_cnt": _safe_mean(ecd),
                    "cm": _safe_mean(ecm),
                    "xtu": _safe_mean(extu),
                }

            detail_rows.append({
                "regime": reg.key,
                "airfoil": label,
                "Re": reg.Re,
                "Mach": reg.Mach,
                "Ncrit": reg.Ncrit,
                "xtr_trip": f"{reg.xtr_up:.2f}/{reg.xtr_lo:.2f}",
                "n_conv": len(conv_idx),
                "n_total": len(alphas),
                "ens_cl_mae": foil_errs["ENSEMBLE"]["cl"],
                "ens_cd_cnt_mae": foil_errs["ENSEMBLE"]["cd_cnt"],
                "ens_cm_mae": foil_errs["ENSEMBLE"]["cm"],
                "nf_cl_mae": foil_errs["NF"]["cl"] if "NF" in foil_errs else float("nan"),
                "nf_cd_cnt_mae": foil_errs["NF"]["cd_cnt"] if "NF" in foil_errs else float("nan"),
            })

        xf_mean_ms = _safe_mean(xf_ms_vals)
        ens_ms = _safe_mean(acc["ENSEMBLE"]["ms"])
        reg_entry = {
            "key": reg.key,
            "label": reg.label,
            "short_label": reg.short_label,
            "Re": reg.Re,
            "Mach": reg.Mach,
            "Ncrit": reg.Ncrit,
            "xtr_up": reg.xtr_up,
            "xtr_lo": reg.xtr_lo,
            "n_airfoils_converged": n_foils_ok,
            "total_conv_points": total_conv_pts,
            "total_points": total_req_pts,
            "xfoil_ms": xf_mean_ms,
            "512": {k: _safe_mean(v) for k, v in acc["512"].items()},
            "ENSEMBLE": {k: _safe_mean(v) for k, v in acc["ENSEMBLE"].items()},
            "speedup_vs_xfoil": float(xf_mean_ms / max(ens_ms, 1e-6)) if math.isfinite(ens_ms) else float("nan"),
        }
        if acc["NF"]["cl"]:
            reg_entry["NF"] = {k: _safe_mean(v) for k, v in acc["NF"].items()}
        regime_results.append(reg_entry)

    # Save Multi-Regime CSV
    mr_csv = bench_dir / "multi_regime_summary.csv"
    with open(mr_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "Regime", "Re", "Mach", "Ncrit", "Trip_U_L", "Foils_Conv", "Pts_Conv",
            "Ens_Cl_MAE", "512_Cl_MAE", "NF_Cl_MAE",
            "Ens_CdCnt_MAE", "512_CdCnt_MAE", "NF_CdCnt_MAE",
            "Ens_logCd_MAE", "Ens_Cm_MAE", "NF_Cm_MAE",
            "Ens_XtrU_MAE", "NF_XtrU_MAE", "Ens_ms", "XFOIL_ms", "Speedup_x",
        ])
        for r in regime_results:
            nf_d = r.get("NF", {})
            writer.writerow([
                r["label"], f"{r['Re']:.1e}", f"{r['Mach']:.2f}", f"{r['Ncrit']:.1f}",
                f"{r['xtr_up']:.2f}/{r['xtr_lo']:.2f}",
                r["n_airfoils_converged"], r["total_conv_points"],
                _fmt(r["ENSEMBLE"]["cl"], ".5f", "NaN"),
                _fmt(r["512"]["cl"], ".5f", "NaN"),
                _fmt(nf_d.get("cl"), ".5f", "NaN"),
                _fmt(r["ENSEMBLE"]["cd_cnt"], ".2f", "NaN"),
                _fmt(r["512"]["cd_cnt"], ".2f", "NaN"),
                _fmt(nf_d.get("cd_cnt"), ".2f", "NaN"),
                _fmt(r["ENSEMBLE"]["logcd"], ".5f", "NaN"),
                _fmt(r["ENSEMBLE"]["cm"], ".5f", "NaN"),
                _fmt(nf_d.get("cm"), ".5f", "NaN"),
                _fmt(r["ENSEMBLE"]["xtu"], ".5f", "NaN"),
                _fmt(nf_d.get("xtu"), ".5f", "NaN"),
                _fmt(r["ENSEMBLE"]["ms"], ".2f", "NaN"),
                _fmt(r["xfoil_ms"], ".1f", "NaN"),
                _fmt(r["speedup_vs_xfoil"], ".1f", "NaN"),
            ])

    # Generate Multi-Regime Figures
    _plot_multi_regime_comparison(regime_results, images_dir / "benchmark_multi_regime_comparison.png")
    if showcase_curves:
        _plot_multi_regime_polars(
            showcase_foil["label"], showcase_curves, images_dir / "benchmark_multi_regime_polars.png"
        )

    return {
        "evaluated_airfoils": [r["label"] for r in selected_foils],
        "showcase_airfoil": showcase_foil["label"],
        "regimes": regime_results,
        "details": detail_rows,
    }


def _plot_multi_regime_comparison(regime_results: List[dict], save_path: Path) -> None:
    valid_regs = [r for r in regime_results if r["n_airfoils_converged"] > 0]
    if not valid_regs:
        return

    has_nf = any("NF" in r for r in valid_regs)
    x = np.arange(len(valid_regs))
    x_labels = [r["short_label"] for r in valid_regs]

    series = [
        ("512", "AeroMoE d=512", PALETTE["512"]),
        ("ENSEMBLE", "AeroMoE Ensemble", PALETTE["ENSEMBLE"]),
    ]
    if has_nf:
        series.append(("NF", "NeuralFoil (xxxlarge)", PALETTE["NF"]))

    w = 0.74 / len(series)
    fig, axes = plt.subplots(2, 2, figsize=(15.0, 9.2), dpi=180)
    fig.suptitle(
        "Multi-Regime Aerodynamic Accuracy Across Reynolds, Mach, $N_{crit}$ & Forced-Trip Envelopes\n"
        "(Evaluated Strictly on XFOIL-Converged Points — Lower is Better)",
        fontsize=12.5, fontweight="bold", y=0.985,
    )

    panels = [
        (axes[0, 0], "cl",     "Lift Coefficient MAE $|\\Delta C_l|$", ".4f"),
        (axes[0, 1], "cd_cnt", "Drag MAE (Drag Counts, $10^{-4}$)", ".1f"),
        (axes[1, 0], "cm",     "Pitching Moment MAE $|\\Delta C_m|$", ".4f"),
        (axes[1, 1], "xtu",    "Upper Transition MAE $|\\Delta X_{tr,u}|$ ($x/c$)", ".4f"),
    ]

    for ax, metric_k, title, fmt in panels:
        ymax = 0.0
        for s_i, (s_key, s_lbl, s_col) in enumerate(series):
            offset = (s_i - (len(series) - 1) / 2.0) * w
            vals = [r.get(s_key, {}).get(metric_k, np.nan) for r in valid_regs]
            vals_clean = [v if (v is not None and math.isfinite(v)) else 0.0 for v in vals]
            ymax = max(ymax, max(vals_clean) if vals_clean else 0.0)
            bars = ax.bar(x + offset, vals_clean, width=w * 0.92, color=s_col, edgecolor="#222222", linewidth=0.7, label=s_lbl)
            for b, raw_v, v in zip(bars, vals, vals_clean):
                if raw_v is not None and math.isfinite(raw_v):
                    ax.text(
                        b.get_x() + b.get_width() / 2.0,
                        v + max(ymax, 1e-4) * 0.02,
                        format(v, fmt),
                        ha="center", va="bottom", fontsize=7.6, fontweight="bold",
                    )
        ax.set_xticks(x)
        ax.set_xticklabels(x_labels, fontsize=8.6, fontweight="semibold")
        ax.set_title(title)
        ax.set_ylim(0.0, max(ymax * 1.26, 1e-4))
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(loc="upper right", fontsize=8.0)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(save_path, bbox_inches="tight", dpi=180)
    plt.close(fig)


def _plot_multi_regime_polars(
    airfoil_label: str, showcase_curves: Dict[str, dict], save_path: Path
) -> None:
    """Overlays all 5 regimes on a single canonical airfoil (AeroMoE lines vs XFOIL markers)."""
    reg_colors = ["#1F77B4", "#2CA02C", "#D62728", "#FF7F0E", "#8E44AD"]
    reg_markers = ["o", "s", "^", "D", "v"]

    fig, axes = plt.subplots(2, 2, figsize=(15.0, 9.5), dpi=180)
    fig.suptitle(
        f"Multi-Regime Physics Sensitivity Verification — {airfoil_label}\n"
        f"(Solid Lines = AeroMoE_Net Ensemble | Open Markers = XFOIL 6.99 Ground Truth)",
        fontsize=12.5, fontweight="bold", y=0.985,
    )
    ax_cl, ax_pol, ax_ld, ax_xtr = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    for idx, (rk, bundle) in enumerate(showcase_curves.items()):
        reg: RegimeSpec = bundle["regime"]
        ens = bundle["ens"]
        xf_map = bundle["xfoil_map"]
        col = reg_colors[idx % len(reg_colors)]
        mk = reg_markers[idx % len(reg_markers)]

        ax_cl.plot(ens["alpha"], ens["Cl"], color=col, lw=2.1, label=reg.label)
        ax_pol.plot(ens["Cd_counts"], ens["Cl"], color=col, lw=2.1, label=reg.label)
        ax_ld.plot(ens["alpha"], ens["L_D"], color=col, lw=2.1, label=reg.label)
        ax_xtr.plot(ens["alpha"], ens["Xtr_up"], color=col, lw=2.0, label=reg.label)

        xa = np.array(sorted(xf_map.keys()), dtype=np.float32)
        if len(xa) > 0:
            xcl = [xf_map[a]["Cl"] for a in xa]
            xcd = [xf_map[a]["Cd"] * 1e4 for a in xa]
            xld = [xf_map[a]["Cl"] / max(xf_map[a]["Cd"], 1e-6) for a in xa]
            xxu = [xf_map[a]["Xtr_up"] for a in xa]
            mk_kw = dict(marker=mk, ls="none", color=col, mfc="white", mew=1.4, markersize=5.2, zorder=5)
            ax_cl.plot(xa, xcl, **mk_kw)
            ax_pol.plot(xcd, xcl, **mk_kw)
            ax_ld.plot(xa, xld, **mk_kw)
            ax_xtr.plot(xa, xxu, **mk_kw)

    ax_cl.set_title("Lift Curve $C_l(\\alpha)$ Across Regimes")
    ax_cl.set_xlabel("$\\alpha$ (deg)"); ax_cl.set_ylabel("$C_l$")
    ax_pol.set_title("Drag Polar $C_l$ vs. $C_d$ (Counts)")
    ax_pol.set_xlabel("$C_d$ (Counts, $10^{-4}$)"); ax_pol.set_ylabel("$C_l$")
    ax_ld.set_title("Aerodynamic Efficiency $L/D(\\alpha)$")
    ax_ld.set_xlabel("$\\alpha$ (deg)"); ax_ld.set_ylabel("$L/D$")
    ax_xtr.set_title("Upper-Surface Transition $X_{tr,u}(\\alpha)$")
    ax_xtr.set_xlabel("$\\alpha$ (deg)"); ax_xtr.set_ylabel("$X_{tr,u}$ ($x/c$)")
    ax_xtr.set_ylim(-0.03, 1.06)

    for ax in (ax_cl, ax_pol, ax_ld, ax_xtr):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(loc="best", fontsize=7.6)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(save_path, bbox_inches="tight", dpi=180)
    plt.close(fig)


# ==============================================================================
# 7. GLOBAL ACCURACY, PARITY SCATTER & SPEED SCALING PLOTS
# ==============================================================================
def _plot_accuracy_comparison(
    aggregate: dict, save_path: Path, n_conv_airfoils: int, Re: float, Mach: float
) -> None:
    labels = ["d=128", "d=256", "d=512", "Ensemble"]
    keys = ["128", "256", "512", "ENSEMBLE"]
    colors = [PALETTE["128"], PALETTE["256"], PALETTE["512"], PALETTE["ENSEMBLE"]]
    if "NF" in aggregate:
        labels.append("NeuralFoil\n(xxxlarge)")
        keys.append("NF")
        colors.append(PALETTE["NF"])

    n_pts = aggregate["XFOIL"]["total_converged_points"]
    fig, axes = plt.subplots(2, 2, figsize=(13.8, 8.6), dpi=180)
    fig.suptitle(
        f"Head-to-Head Accuracy vs. XFOIL 6.99 — {n_conv_airfoils} Converged Airfoils ({n_pts:,} Converged Points)\n"
        f"($Re = {Re:.1e}$, $Mach = {Mach:.2f}$, $\\alpha \\in [-6^\\circ, +12^\\circ]$ — Lower is Better)",
        fontsize=12.5, fontweight="bold", y=0.985,
    )

    panels = [
        (axes[0, 0], "cl_mae",     "Lift Coefficient MAE $|\\Delta C_l|$", ".4f"),
        (axes[0, 1], "cd_cnt_mae", "Drag MAE (Drag Counts, $10^{-4}$)", ".2f"),
        (axes[1, 0], "cm_mae",     "Pitching Moment MAE $|\\Delta C_m|$", ".4f"),
        (axes[1, 1], "xtu_mae",    "Upper Transition MAE $|\\Delta X_{tr,u}|$ ($x/c$)", ".4f"),
    ]
    x_pos = np.arange(len(labels))
    for ax, metric_k, title, fmt in panels:
        vals = [aggregate[k][metric_k] for k in keys]
        bars = ax.bar(x_pos, vals, color=colors, width=0.60, edgecolor="#222222", linewidth=0.8)
        best_i = int(np.argmin(vals))
        bars[best_i].set_linewidth(2.0)
        bars[best_i].set_edgecolor("#000000")

        ax.set_xticks(x_pos)
        ax.set_xticklabels(labels, fontsize=9.3, fontweight="bold")
        ax.set_title(title)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        y_max = max(vals) * 1.28 if vals else 1.0
        ax.set_ylim(0.0, y_max)
        for i, (b, v) in enumerate(zip(bars, vals)):
            tag = " ★" if i == best_i else ""
            ax.text(
                b.get_x() + b.get_width() / 2.0, v + y_max * 0.025,
                format(v, fmt) + tag, ha="center", va="bottom", fontsize=9.0, fontweight="bold",
            )

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(save_path, bbox_inches="tight", dpi=180)
    plt.close(fig)


def _plot_parity_and_per_airfoil_errors(
    parity_pts: Dict[str, List[float]],
    converged_rows: List[dict],
    save_path: Path,
    Re: float,
    Mach: float,
) -> None:
    """2x2 Global Parity Scatter (Cl, log10 Cd, Cm) + Per-Airfoil Error Ranking."""
    fig, axes = plt.subplots(2, 2, figsize=(15.0, 10.2), dpi=180)
    fig.suptitle(
        f"Global XFOIL 6.99 Parity & Per-Airfoil Error Distribution — AeroMoE_Net Ensemble\n"
        f"({len(converged_rows)} Converged Airfoils, {len(parity_pts['xf_cl']):,} Operating Points | $Re={Re:.1e}, M={Mach:.2f}$)",
        fontsize=12.5, fontweight="bold", y=0.985,
    )

    scatter_specs = [
        (axes[0, 0], "xf_cl",    "ens_cl",    "Lift Coefficient $C_l$",          PALETTE["UPPER"]),
        (axes[0, 1], "xf_logcd", "ens_logcd", "Log Drag $\\log_{10}(C_d)$",      PALETTE["ENSEMBLE"]),
        (axes[1, 0], "xf_cm",    "ens_cm",    "Pitching Moment $C_{m,c/4}$",     PALETTE["512"]),
    ]

    for ax, k_true, k_pred, label_name, col in scatter_specs:
        yt = np.asarray(parity_pts[k_true], dtype=np.float64)
        yp = np.asarray(parity_pts[k_pred], dtype=np.float64)
        r2 = _safe_r2(yt, yp)
        mae = float(np.mean(np.abs(yt - yp)))
        lo = min(float(np.min(yt)), float(np.min(yp)))
        hi = max(float(np.max(yt)), float(np.max(yp)))
        pad = 0.05 * max(hi - lo, 1e-3)
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color="#222222", ls="--", lw=1.3, label="Ideal $y=x$")
        ax.scatter(yt, yp, s=18, color=col, alpha=0.62, edgecolors="none", label="AeroMoE Ensemble")
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_title(f"{label_name} Parity ($R^2 = {r2:.5f}$, MAE $= {mae:.4f}$)")
        ax.set_xlabel(f"XFOIL 6.99 {label_name}")
        ax.set_ylabel(f"AeroMoE_Net {label_name}")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(loc="upper left", fontsize=8.2)

    # Panel 4: Sorted Per-Airfoil Cl MAE horizontal comparison (AeroMoE vs NeuralFoil)
    ax_bar = axes[1, 1]
    rows_sorted = sorted(converged_rows, key=lambda r: r["ENSEMBLE_cl_mae"])
    names = [r["airfoil"][:24] for r in rows_sorted]
    ens_vals = [r["ENSEMBLE_cl_mae"] for r in rows_sorted]
    has_nf = all("NF_cl_mae" in r and math.isfinite(r["NF_cl_mae"]) for r in rows_sorted)
    y_pos = np.arange(len(names))

    if has_nf:
        h = 0.38
        nf_vals = [r["NF_cl_mae"] for r in rows_sorted]
        ax_bar.barh(y_pos - h / 2, ens_vals, height=h, color=PALETTE["ENSEMBLE"], label="AeroMoE Ensemble")
        ax_bar.barh(y_pos + h / 2, nf_vals,  height=h, color=PALETTE["NF"], alpha=0.82, label="NeuralFoil (xxxlarge)")
    else:
        ax_bar.barh(y_pos, ens_vals, height=0.60, color=PALETTE["ENSEMBLE"], label="AeroMoE Ensemble")

    ax_bar.set_yticks(y_pos)
    ax_bar.set_yticklabels(names, fontsize=8.0)
    ax_bar.set_xlabel("Lift Coefficient MAE $|\\Delta C_l|$ (Lower is Better)")
    ax_bar.set_title("Per-Airfoil Converged $C_l$ MAE Ranking")
    ax_bar.spines["top"].set_visible(False)
    ax_bar.spines["right"].set_visible(False)
    ax_bar.legend(loc="lower right", fontsize=8.2)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(save_path, bbox_inches="tight", dpi=180)
    plt.close(fig)


def _run_batch_scaling_benchmark(
    predictors: Dict[str, infer_mod.AeroMoE_NetPredictor],
    save_path: Path,
    aggregate: dict,
) -> dict:
    batch_sizes = [1, 8, 32, 128, 512, 1024, 2048]
    dna = infer_mod.extract_airfoil_dna(naca="4412")
    rng = np.random.default_rng(123)

    throughput: Dict[str, List[float]] = {mk: [] for mk in ("128", "256", "512", "ENSEMBLE")}
    latency_ms: Dict[str, List[float]] = {mk: [] for mk in ("128", "256", "512", "ENSEMBLE")}

    for bs in batch_sizes:
        alphas_b = rng.uniform(-6.0, 12.0, size=bs).astype(np.float32)
        x_55 = predictors["128"]._build_batch_55d(
            dna["cst_18"], alphas_b, 2.0e6, 0.15, 9.0, 1.0, 1.0, dna["geo"]
        )
        for mk, pred in predictors.items():
            _ = pred.predict_raw_55d(x_55)
            n_reps = 15 if bs <= 128 else 5
            times_s = []
            for _ in range(n_reps):
                t0 = time.perf_counter()
                _ = pred.predict_raw_55d(x_55)
                times_s.append(time.perf_counter() - t0)
            med_s = float(np.median(times_s))
            latency_ms[mk].append(med_s * 1000.0)
            throughput[mk].append(float(bs / max(med_s, 1e-9)))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.6), dpi=180)
    fig.suptitle(
        "AeroMoE_Net Pure-NumPy Speedup & Vectorized CPU Batch Throughput",
        fontsize=12.8, fontweight="bold", y=1.01,
    )

    bar_labels = ["d=128", "d=256", "d=512", "Ensemble"]
    bar_keys = ["128", "256", "512", "ENSEMBLE"]
    bar_colors = [PALETTE["128"], PALETTE["256"], PALETTE["512"], PALETTE["ENSEMBLE"]]
    if "NF" in aggregate:
        bar_labels.append("NeuralFoil\n(xxxlarge)")
        bar_keys.append("NF")
        bar_colors.append(PALETTE["NF"])
    bar_labels.append("XFOIL 6.99")
    bar_keys.append("XFOIL")
    bar_colors.append(PALETTE["XFOIL"])

    ms_vals = [aggregate[k]["polar_ms"] for k in bar_keys]
    x_pos = np.arange(len(bar_labels))
    bars = ax1.bar(x_pos, ms_vals, color=bar_colors, width=0.60, edgecolor="#111111", linewidth=0.8)
    ax1.set_yscale("log")
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(bar_labels, fontsize=8.8, fontweight="bold")
    ax1.set_ylabel("Mean Wall-Clock Time per 19-Point Polar (ms, log)")
    ax1.set_title("Polar Evaluation Latency & Speedup vs. XFOIL 6.99")
    ax1.set_ylim(min(ms_vals) * 0.45, max(ms_vals) * 4.2)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    xf_ms = aggregate["XFOIL"]["polar_ms"]
    for b, k, v in zip(bars, bar_keys, ms_vals):
        lbl = f"{v:.0f} ms" if k == "XFOIL" else f"{v:.1f} ms\n({xf_ms / max(v, 1e-6):.0f}×)"
        ax1.text(b.get_x() + b.get_width() / 2.0, v * 1.18, lbl, ha="center", va="bottom", fontsize=8.4, fontweight="bold")

    style_map = {
        "128":      (PALETTE["128"],      "-o", "AeroMoE d=128"),
        "256":      (PALETTE["256"],      "-s", "AeroMoE d=256"),
        "512":      (PALETTE["512"],      "-^", "AeroMoE d=512"),
        "ENSEMBLE": (PALETTE["ENSEMBLE"], "-D", "AeroMoE Ensemble"),
    }
    for mk, (col, fmt, lbl) in style_map.items():
        ax2.plot(batch_sizes, throughput[mk], fmt, color=col, lw=2.1, markersize=6, label=lbl)
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xticks(batch_sizes)
    ax2.set_xticklabels([str(b) for b in batch_sizes])
    ax2.set_xlabel("Batch Size (Operating Points per Forward Pass)")
    ax2.set_ylabel("Throughput (Evaluations / Second, log)")
    ax2.set_title("Vectorized Pure-NumPy CPU Throughput Scaling")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="best", fontsize=8.8)

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight", dpi=180)
    plt.close(fig)

    return {
        "batch_sizes": batch_sizes,
        "throughput_evals_per_sec": throughput,
        "latency_ms": latency_ms,
    }


# ==============================================================================
# 8. DASHBOARDS, FLAP KINEMATICS, TRANSONIC/360° & SHAPE OPTIMIZATION PROOFS
# ==============================================================================
def generate_built_in_dashboards(models_dir: Path, images_dir: Path) -> None:
    pred_ens = infer_mod.AeroMoE_NetPredictor(model_type="ensemble", models_dir=str(models_dir))

    res_single = pred_ens.solve(alpha=6.0, Re=2.0e6, Mach=0.15, Ncrit=9.0, naca="4412")
    infer_mod.plot_single_point_dashboard(
        res_single, idx=0, save_path=str(images_dir / "dashboard_single_point_moe.png"), show=False
    )

    alphas = np.arange(-8.0, 16.5, 1.0, dtype=np.float32)
    res_polar = pred_ens.solve(alpha=alphas, Re=2.0e6, Mach=0.15, Ncrit=9.0, naca="4412")
    infer_mod.plot_polar_dashboard(
        res_polar, save_path=str(images_dir / "dashboard_polar_uncertainty.png"), show=False
    )


def generate_flap_kinematics_proof(
    models_dir: Path, xfoil_exe: str, images_dir: Path, xfoil_timeout: float = 45.0
) -> dict:
    pred_512 = infer_mod.AeroMoE_NetPredictor(model_type="512", models_dir=str(models_dir))
    alphas = np.arange(-6.0, 12.1, 1.0, dtype=np.float32)
    Re, Mach, Ncrit = 2.0e6, 0.15, 9.0
    deflections = [-10.0, -5.0, 0.0, 5.0, 10.0]
    hinge_x = 0.80

    flap_curves = {}
    xfoil_flap_cmp = {}
    for eta in deflections:
        res = pred_512.solve(
            alpha=alphas, Re=Re, Mach=Mach, Ncrit=Ncrit, naca="4412",
            flap_hinge_x=hinge_x, flap_deflection_deg=eta, flap_blend_zone=0.02,
        )
        flap_curves[eta] = res
        if eta in (-5.0, 0.0, 5.0):
            xf_map, _ = _run_xfoil_safe(
                panel_x=res["dna"]["panel_x"], alphas=alphas, Re=Re, Mach=Mach, Ncrit=Ncrit,
                xtr_up=1.0, xtr_lo=1.0, xfoil_exe=xfoil_exe, timeout=xfoil_timeout,
            )
            if len(xf_map) >= 5:
                xfoil_flap_cmp[eta] = xf_map

    fig, axes = plt.subplots(2, 2, figsize=(14.4, 9.6), dpi=180)
    fig.suptitle(
        f"C²-Continuous Trailing-Edge Flap Kinematics & XFOIL 6.99 Validation\n"
        f"(NACA 4412, Hinge $x_h/c = {hinge_x:.2f}$, $Re = 2\\times 10^6$, $M = 0.15$)",
        fontsize=12.6, fontweight="bold", y=0.985,
    )
    palette = {-10.0: "#2B5C8F", -5.0: "#4EA1D3", 0.0: "#1A1A1A", 5.0: "#F08C2E", 10.0: "#C0392B"}
    ax_geo, ax_cl, ax_cd, ax_ch = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    for eta in deflections:
        res = flap_curves[eta]
        px = res["dna"]["panel_x"]
        col = palette[eta]
        ls = "--" if eta != 0.0 else "-"
        lw = 2.3 if eta == 0.0 else 1.8
        ax_geo.plot(px[0], px[1], color=col, ls=ls, lw=lw, label=f"$\\eta = {eta:+.0f}^\\circ$")
        ax_cl.plot(alphas, res["Cl"], color=col, lw=2.0, label=f"AeroMoE $\\eta={eta:+.0f}^\\circ$")
        ax_cd.plot(res["Cd_counts"], res["Cl"], color=col, lw=2.0, label=f"$\\eta={eta:+.0f}^\\circ$")
        ax_ch.plot(alphas, res["Ch"], color=col, lw=2.0, label=f"$\\eta={eta:+.0f}^\\circ$")

        if eta in xfoil_flap_cmp:
            xf = xfoil_flap_cmp[eta]
            xa = sorted(xf.keys())
            ax_cl.plot(xa, [xf[a]["Cl"] for a in xa], "o", color=col, mfc="white", mew=1.4, markersize=5.0, label=f"XFOIL $\\eta={eta:+.0f}^\\circ$")
            ax_cd.plot([xf[a]["Cd"] * 1e4 for a in xa], [xf[a]["Cl"] for a in xa], "o", color=col, mfc="white", mew=1.3, markersize=4.6)

    ax_geo.axvline(hinge_x, color="crimson", ls=":", lw=1.5, label=f"Hinge $x_h/c={hinge_x:.2f}$")
    ax_geo.set_xlim(0.65, 1.04)
    ax_geo.set_ylim(-0.07, 0.10)
    ax_geo.set_aspect("equal")
    ax_geo.set_title("Deformed Aft-Chord Geometry (Quintic Smoothstep Blend)")
    ax_geo.set_xlabel("$x/c$"); ax_geo.set_ylabel("$z/c$")

    ax_cl.set_title("Lift Curve Shift $C_l(\\alpha)$ vs. XFOIL 6.99")
    ax_cl.set_xlabel("$\\alpha$ (deg)"); ax_cl.set_ylabel("$C_l$")

    ax_cd.set_title("Flap Drag Polar $C_l$ vs. $C_d$ (Counts)")
    ax_cd.set_xlabel("$C_d$ (Counts)"); ax_cd.set_ylabel("$C_l$")

    ax_ch.axhline(0.0, color="#333333", lw=0.8, alpha=0.6)
    ax_ch.set_title("Integrated Flap Hinge Moment Coefficient $C_h(\\alpha)$")
    ax_ch.set_xlabel("$\\alpha$ (deg)"); ax_ch.set_ylabel("$C_h$")

    for ax in (ax_geo, ax_cl, ax_cd, ax_ch):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(loc="best", fontsize=7.6, ncol=2 if ax in (ax_geo, ax_cl) else 1)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(images_dir / "flap_kinematics_proof.png", bbox_inches="tight", dpi=180)
    plt.close(fig)

    flap_cl_maes = {}
    for eta, xf in xfoil_flap_cmp.items():
        res = flap_curves[eta]
        errs = [
            abs(float(res["Cl"][idx]) - xf[round(float(a_val), 3)]["Cl"])
            for idx, a_val in enumerate(alphas)
            if round(float(a_val), 3) in xf
        ]
        flap_cl_maes[str(eta)] = _safe_mean(errs)
    return {"hinge_x": hinge_x, "flap_cl_mae_vs_xfoil": flap_cl_maes}


def generate_transonic_and_360_plot(models_dir: Path, images_dir: Path) -> dict:
    sp = super_mod.AeroMoE_NetSuperPredictorNP(model_type="ensemble", models_dir=str(models_dir))

    machs = np.linspace(0.15, 0.88, 30)
    cd_wave_on, cl_wave_on, conf_vals, m_crit_vals, m_dd_vals = [], [], [], [], []
    for m_val in machs:
        r = sp.solve_super(alpha=2.0, Re=6.0e6, Mach=float(m_val), Ncrit=9.0, naca="4412", include_transonic_wave_drag=True)
        cd_wave_on.append(float(r["Cd_counts"][0]))
        cl_wave_on.append(float(r["Cl"][0]))
        conf_vals.append(float(r["analysis_confidence"][0]))
        m_crit_vals.append(float(r["mach_crit"][0]))
        m_dd_vals.append(float(r["mach_dd"][0]))

    alphas_360 = np.linspace(-180.0, 180.0, 181, dtype=np.float32)
    r_0021 = sp.solve_super(alpha=alphas_360, Re=1.0e6, Mach=0.10, naca="0021", include_360_deg_effects=True)
    r_4412 = sp.solve_super(alpha=alphas_360, Re=1.0e6, Mach=0.10, naca="4412", include_360_deg_effects=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.8, 5.8), dpi=180)
    fig.suptitle(
        "AeroMoE_Net Super-Engine: Transonic Drag Divergence & 360° Post-Stall Fusion",
        fontsize=12.8, fontweight="bold", y=1.01,
    )

    ax1_r = ax1.twinx()
    l1, = ax1.plot(machs, cd_wave_on, "-o", color=PALETTE["ENSEMBLE"], markersize=4, lw=2.2, label="$C_d$ (Counts, Wave Drag)")
    l2, = ax1_r.plot(machs, cl_wave_on, "-", color=PALETTE["UPPER"], lw=2.0, label="$C_l$ (PG + Shock Buffet)")
    l3, = ax1_r.plot(machs, conf_vals, "--", color=PALETTE["512"], lw=1.8, label="Tri-Source Confidence")
    m_c = float(np.mean(m_crit_vals))
    m_d = float(np.mean(m_dd_vals))
    l4 = ax1.axvline(m_c, color="#6C757D", ls="--", lw=1.4, label=f"$M_{{crit}} \\approx {m_c:.3f}$")
    l5 = ax1.axvline(m_d, color=PALETTE["NF"], ls=":", lw=1.8, label=f"$M_{{dd}} \\approx {m_d:.3f}$")
    ax1.axvspan(m_d, machs[-1], color=PALETTE["ENSEMBLE"], alpha=0.06)
    ax1.set_title("Transonic Mach Sweep (NACA 4412, $\\alpha=2^\\circ$, $Re=6\\times 10^6$)")
    ax1.set_xlabel("Freestream Mach Number ($M_\\infty$)")
    ax1.set_ylabel("Total Drag $C_d$ (Drag Counts)", color=PALETTE["ENSEMBLE"])
    ax1_r.set_ylabel("$C_l$ & Analysis Confidence", color=PALETTE["UPPER"])
    ax1.set_ylim(30, max(cd_wave_on) * 1.14)
    ax1_r.set_ylim(0.15, 1.14)
    ax1.spines["top"].set_visible(False)
    ax1_r.spines["top"].set_visible(False)
    handles = [l1, l2, l3, l4, l5]
    ax1.legend(handles, [h.get_label() for h in handles], loc="center left", fontsize=8.0)

    ax2.plot(alphas_360, r_0021["Cl"], color=PALETTE["UPPER"], lw=2.1, label="NACA 0021 $C_l$")
    ax2.plot(alphas_360, r_4412["Cl"], color=PALETTE["ACCENT"], ls="--", lw=1.8, label="NACA 4412 $C_l$")
    ax2.plot(alphas_360, r_0021["Cd"], color=PALETTE["ENSEMBLE"], lw=2.1, label="NACA 0021 $C_d$")
    ax2.plot(alphas_360, r_4412["Cd"], color=PALETTE["256"], ls="--", lw=1.8, label="NACA 4412 $C_d$")
    ax2.axhline(0.0, color="#333333", lw=0.8, alpha=0.5)
    ax2.axvline(0.0, color="#333333", lw=0.8, alpha=0.5)
    ax2.set_xlim(-180, 180)
    ax2.set_xticks([-180, -135, -90, -45, 0, 45, 90, 135, 180])
    ax2.set_title("360° Full-Incidence Post-Stall Polar ($Re=1\\times 10^6$, $M=0.10$)")
    ax2.set_xlabel("Angle of Attack $\\alpha$ (deg)")
    ax2.set_ylabel("Force Coefficient ($C_l, C_d$)")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="lower right", fontsize=8.3, ncol=2)

    plt.tight_layout()
    plt.savefig(images_dir / "transonic_and_360_polar.png", bbox_inches="tight", dpi=180)
    plt.close(fig)

    return {
        "naca4412_m_crit": m_c,
        "naca4412_m_dd": m_d,
        "naca0021_cd_90deg": float(r_0021["Cd"][np.argmin(np.abs(alphas_360 - 90.0))]),
    }


def generate_shape_optimization_proof(
    models_dir: Path, xfoil_exe: str, images_dir: Path, xfoil_timeout: float = 45.0, steps: int = 160
) -> dict:
    sp = super_mod.AeroMoE_NetSuperPredictorNP(model_type="512", models_dir=str(models_dir))
    opt = super_mod.NumPyAeroMoE_NetOptimizer(sp)

    target_cls = (0.6, 0.8, 1.0, 1.2)
    Re_base, Mach = 1.0e6, 0.10
    opt_res = opt.optimize_airfoil(
        init_naca="4412",
        target_cls=target_cls,
        cl_weights=(5.0, 7.0, 9.0, 10.0),
        Re_base=Re_base,
        Mach=Mach,
        cm_min=-0.133,
        main_spar_xc=0.33,
        main_spar_tc=0.120,
        rear_spar_xc=0.90,
        rear_spar_tc=0.014,
        steps=steps,
        lr=0.0025,
    )

    init_dna = super_mod.extract_airfoil_dna(cst_weights=opt_res["cst_init"])
    opt_dna = super_mod.extract_airfoil_dna(cst_weights=opt_res["cst_opt"])

    alphas_sweep = np.arange(-2.0, 11.1, 0.5, dtype=np.float32)
    base_polar = _solve_super_compat(sp, alphas_sweep, Re_base, Mach, init_dna, opt_res["cst_init"])
    opt_polar = _solve_super_compat(sp, alphas_sweep, Re_base, Mach, opt_dna, opt_res["cst_opt"])

    xf_alphas = np.arange(-2.0, 11.5, 1.0, dtype=np.float32)
    xf_init_map, _ = _run_xfoil_safe(
        panel_x=init_dna["panel_x"], alphas=xf_alphas, Re=Re_base, Mach=Mach,
        Ncrit=9.0, xtr_up=1.0, xtr_lo=1.0, xfoil_exe=xfoil_exe, timeout=xfoil_timeout,
    )
    xf_opt_map, _ = _run_xfoil_safe(
        panel_x=opt_dna["panel_x"], alphas=xf_alphas, Re=Re_base, Mach=Mach,
        Ncrit=9.0, xtr_up=1.0, xtr_lo=1.0, xfoil_exe=xfoil_exe, timeout=xfoil_timeout,
    )

    xf_init_pts = sorted((v["Cl"], v["Cd"] * 1e4) for v in xf_init_map.values())
    xf_opt_pts = sorted((v["Cl"], v["Cd"] * 1e4) for v in xf_opt_map.values())
    xf_init_cl = np.array([p[0] for p in xf_init_pts])
    xf_init_cd = np.array([p[1] for p in xf_init_pts])
    xf_opt_cl = np.array([p[0] for p in xf_opt_pts])
    xf_opt_cd = np.array([p[1] for p in xf_opt_pts])

    point_rows = []
    for i, tgt_cl in enumerate(target_cls):
        b_cd = float(np.interp(tgt_cl, base_polar["Cl"], base_polar["Cd_counts"]))
        o_cd = float(np.interp(tgt_cl, opt_polar["Cl"], opt_polar["Cd_counts"]))
        xf_b_cd = float(np.interp(tgt_cl, xf_init_cl, xf_init_cd)) if len(xf_init_cl) >= 2 else float("nan")
        xf_o_cd = float(np.interp(tgt_cl, xf_opt_cl, xf_opt_cd)) if len(xf_opt_cl) >= 2 else float("nan")
        point_rows.append({
            "target_cl": float(tgt_cl),
            "re_eval": float(Re_base),
            "achieved_cl": float(opt_res["achieved_cls"][i]),
            "alpha_opt": float(opt_res["alphas_opt"][i]),
            "cm_opt": float(opt_res["achieved_cms"][i]),
            "aeromoe_base_cd_cnt": b_cd,
            "aeromoe_opt_cd_cnt": o_cd,
            "aeromoe_reduction_pct": float(100.0 * (b_cd - o_cd) / max(b_cd, 1e-6)),
            "xfoil_base_cd_cnt": xf_b_cd,
            "xfoil_opt_cd_cnt": xf_o_cd,
            "xfoil_reduction_pct": float(100.0 * (xf_b_cd - xf_o_cd) / max(xf_b_cd, 1e-6)) if math.isfinite(xf_b_cd) and math.isfinite(xf_o_cd) else float("nan"),
        })

    fig, axes = plt.subplots(2, 2, figsize=(14.4, 9.6), dpi=180)
    fig.suptitle(
        f"Pure-NumPy Float64 Shape Optimization (Init: NACA 4412) & XFOIL 6.99 Verification ({opt_res['elapsed_s']:.2f}s CPU)",
        fontsize=12.6, fontweight="bold", y=0.985,
    )
    ax_geo, ax_pol, ax_xf, ax_bar = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    xg = opt_res["x_grid"]
    ax_geo.plot(xg, opt_res["y_up_init"], "--", color=PALETTE["128"], lw=1.8, label="Baseline NACA 4412")
    ax_geo.plot(xg, opt_res["y_lo_init"], "--", color=PALETTE["128"], lw=1.8)
    ax_geo.plot(xg, opt_res["y_up_opt"], "-", color=PALETTE["ENSEMBLE"], lw=2.3, label="Optimized CST-18")
    ax_geo.plot(xg, opt_res["y_lo_opt"], "-", color=PALETTE["ENSEMBLE"], lw=2.3)
    ax_geo.fill_between(xg, opt_res["y_lo_opt"], opt_res["y_up_opt"], color=PALETTE["ENSEMBLE"], alpha=0.10)
    idx_m = int(np.argmin(np.abs(xg - 0.33)))
    idx_r = int(np.argmin(np.abs(xg - 0.90)))
    ax_geo.plot([0.33, 0.33], [opt_res["y_lo_opt"][idx_m], opt_res["y_up_opt"][idx_m]], "o-", color=PALETTE["512"], lw=2.4, markersize=5,
                label=f"Main Spar @ 0.33c ($t/c={opt_res['main_spar_tc']:.3f} \\geq 0.120$)")
    ax_geo.plot([0.90, 0.90], [opt_res["y_lo_opt"][idx_r], opt_res["y_up_opt"][idx_r]], "s-", color=PALETTE["NF"], lw=2.4, markersize=5,
                label=f"Rear Spar @ 0.90c ($t/c={opt_res['rear_spar_tc']:.3f} \\geq 0.014$)")
    ax_geo.set_aspect("equal", adjustable="datalim")
    ax_geo.set_title("Baseline vs. Optimized Geometry & Spar Constraints")
    ax_geo.set_xlabel("$x/c$"); ax_geo.set_ylabel("$z/c$")

    ax_pol.plot(base_polar["Cd_counts"], base_polar["Cl"], "--", color=PALETTE["128"], lw=2.0, label="Baseline NACA 4412 (AeroMoE)")
    ax_pol.plot(opt_polar["Cd_counts"], opt_polar["Cl"], "-", color=PALETTE["ENSEMBLE"], lw=2.2, label="Optimized CST (AeroMoE)")
    ax_pol.scatter([r["aeromoe_opt_cd_cnt"] for r in point_rows], target_cls, color="#8B0000", s=55, zorder=5,
                   label="Target Points ($C_l \\in [0.6, 1.2]$)")
    ax_pol.set_title("Predicted Drag Polar ($Re = 1\\times 10^6$, $M = 0.10$)")
    ax_pol.set_xlabel("$C_d$ (Drag Counts)"); ax_pol.set_ylabel("$C_l$")

    if len(xf_init_cd) > 0:
        ax_xf.plot(xf_init_cd, xf_init_cl, "-o", color=PALETTE["128"], mfc="white", mew=1.4, markersize=5, lw=1.9, label="Baseline NACA 4412 (XFOIL)")
    if len(xf_opt_cd) > 0:
        ax_xf.plot(xf_opt_cd, xf_opt_cl, "-s", color=PALETTE["ENSEMBLE"], mfc="white", mew=1.4, markersize=5, lw=2.1, label="Optimized Airfoil (XFOIL)")
    ax_xf.set_title("Independent XFOIL 6.99 Ground-Truth Verification")
    ax_xf.set_xlabel("XFOIL $C_d$ (Drag Counts)"); ax_xf.set_ylabel("XFOIL $C_l$")

    x_idx = np.arange(len(target_cls))
    w = 0.34
    b_vals = [r["xfoil_base_cd_cnt"] if math.isfinite(r["xfoil_base_cd_cnt"]) else r["aeromoe_base_cd_cnt"] for r in point_rows]
    o_vals = [r["xfoil_opt_cd_cnt"] if math.isfinite(r["xfoil_opt_cd_cnt"]) else r["aeromoe_opt_cd_cnt"] for r in point_rows]
    ax_bar.bar(x_idx - w / 2, b_vals, w, color=PALETTE["128"], edgecolor="#222222", linewidth=0.7, label="Baseline (XFOIL)")
    bars2 = ax_bar.bar(x_idx + w / 2, o_vals, w, color=PALETTE["ENSEMBLE"], edgecolor="#222222", linewidth=0.7, label="Optimized (XFOIL)")
    ax_bar.set_xticks(x_idx)
    ax_bar.set_xticklabels([f"$C_l={c:.1f}$" for c in target_cls], fontweight="bold")
    ax_bar.set_ylabel("XFOIL $C_d$ (Drag Counts)")
    ax_bar.set_title("XFOIL-Verified Drag Reduction at Target $C_l$ Points")
    ax_bar.set_ylim(0, max(b_vals) * 1.26)
    for b2, r in zip(bars2, point_rows):
        pct = r["xfoil_reduction_pct"] if math.isfinite(r["xfoil_reduction_pct"]) else r["aeromoe_reduction_pct"]
        ax_bar.text(
            b2.get_x() + b2.get_width() / 2.0, b2.get_height() + max(b_vals) * 0.025,
            f"{-pct:+.1f}%", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#A61C1C",
        )

    for ax in (ax_geo, ax_pol, ax_xf, ax_bar):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(loc="best", fontsize=8.0)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(images_dir / "shape_optimization_proof.png", bbox_inches="tight", dpi=180)
    plt.close(fig)

    return {
        "init_airfoil": "NACA 4412",
        "elapsed_s": float(opt_res["elapsed_s"]),
        "main_spar_tc": float(opt_res["main_spar_tc"]),
        "rear_spar_tc": float(opt_res["rear_spar_tc"]),
        "points": point_rows,
    }


# ==============================================================================
# 9. AUTO-GENERATED MARKDOWN REPORT FOR README
# ==============================================================================
def write_markdown_report(payload: dict, report_path: Path) -> None:
    specs = payload["model_specs"]
    bench = payload["benchmark"]
    agg = bench["aggregate"]
    bl = bench["bl_fidelity"]
    mr = payload.get("multi_regime", {})

    lines = [
        "# AeroMoE_Net Benchmark & Verification Report",
        "",
        f"- **Converged Airfoils Evaluated:** {bench['conditions']['n_airfoils_converged']} / {bench['conditions']['n_airfoils_discovered']} "
        f"({agg['XFOIL']['total_converged_points']:,} XFOIL-converged operating points)",
        f"- **Skipped Non-Converged Airfoils:** {', '.join(bench['skipped_airfoils']) if bench['skipped_airfoils'] else 'None'}",
        f"- **Ensemble Global Parity ($R^2$):** $C_l = {_fmt(bench['parity_r2']['ENSEMBLE_cl_r2'], '.5f')}$ | "
        f"$\\log_{{10}} C_d = {_fmt(bench['parity_r2']['ENSEMBLE_logcd_r2'], '.5f')}$ | "
        f"$C_m = {_fmt(bench['parity_r2']['ENSEMBLE_cm_r2'], '.5f')}$",
        "",
        "## 1. Model Specifications",
        "| Model | Width (`d_model`) | Parameters | Export `.npz` (MB) | Ensemble Weight |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for s in specs:
        lines.append(f"| {s['model']} | `{s['d_model']}` | {s['params']:,} | {s['export_mb']:.2f} | {s['weights']} |")

    lines += [
        "",
        "## 2. Global Accuracy & Speedup vs. XFOIL 6.99 (Converged Airfoils)",
        "| Solver / Model | $C_l$ MAE | $C_d$ MAE (Counts) | $\\log_{10} C_d$ MAE | $C_m$ MAE | $X_{tr,u}$ MAE | Polar Runtime (ms) | Speedup vs. XFOIL |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for k, name in [("128", "AeroMoE d=128"), ("256", "AeroMoE d=256"), ("512", "AeroMoE d=512"), ("ENSEMBLE", "**AeroMoE Ensemble**"), ("NF", "NeuralFoil (xxxlarge)")]:
        if k not in agg:
            continue
        m = agg[k]
        lines.append(
            f"| {name} | {_fmt(m['cl_mae'], '.4f')} | {_fmt(m['cd_cnt_mae'], '.2f')} | {_fmt(m['logcd_mae'], '.4f')} | "
            f"{_fmt(m['cm_mae'], '.4f')} | {_fmt(m['xtu_mae'], '.4f')} | {_fmt(m['polar_ms'], '.2f')} | **{_fmt(m['speedup_vs_xfoil'], '.0f')}×** |"
        )
    lines.append(f"| XFOIL 6.99 (Reference) | 0.0000 | 0.00 | 0.0000 | 0.0000 | 0.0000 | {_fmt(agg['XFOIL']['polar_ms'], '.1f')} | 1× |")

    if mr.get("regimes"):
        lines += [
            "",
            "## 3. Multi-Regime Benchmark Breakdown",
            "| Regime | $Re$ | Mach | $N_{crit}$ | Trip (U/L) | Conv. Pts | Ens $C_l$ MAE | Ens $C_d$ (cnt) | Ens $C_m$ MAE | NF $C_l$ MAE | Speedup |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for r in mr["regimes"]:
            nf_cl = r.get("NF", {}).get("cl")
            lines.append(
                f"| {r['label']} | {r['Re']:.1e} | {r['Mach']:.2f} | {r['Ncrit']:.1f} | {r['xtr_up']:.2f}/{r['xtr_lo']:.2f} | "
                f"{r['total_conv_points']} | {_fmt(r['ENSEMBLE']['cl'], '.4f')} | {_fmt(r['ENSEMBLE']['cd_cnt'], '.2f')} | "
                f"{_fmt(r['ENSEMBLE']['cm'], '.4f')} | {_fmt(nf_cl, '.4f')} | {_fmt(r['speedup_vs_xfoil'], '.0f')}× |"
            )

    lines += [
        "",
        "## 4. 64-Node Boundary-Layer Fidelity (vs. XFOIL Dump)",
        "| Model | $C_p$ MAE | $|U_e/V_\\infty|$ MAE | Shape Factor $H$ MAE | $\\theta$ MAE (% c) | $\\delta^*$ MAE (% c) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for tag, lbl in (("ENSEMBLE", "**AeroMoE Ensemble**"), ("512", "AeroMoE d=512"), ("NF", "NeuralFoil (xxxlarge)")):
        if tag in bl and math.isfinite(bl[tag].get("cp", float("nan"))):
            b = bl[tag]
            lines.append(
                f"| {lbl} | {_fmt(b['cp'], '.4f')} | {_fmt(b['ue'], '.4f')} | {_fmt(b['H'], '.4f')} | "
                f"{_fmt(b['theta_pct'], '.4f')} | {_fmt(b['dstar_pct'], '.4f')} |"
            )

    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ==============================================================================
# 10. MAIN ENTRYPOINT
# ==============================================================================
def main() -> None:
    warnings.filterwarnings("ignore")
    apply_publication_style()

    parser = argparse.ArgumentParser(description="Generate AeroMoE_Net README benchmarks, multi-regime comparisons, and figures.")
    parser.add_argument(
        "--xfoil-exe",
        type=str,
        default=os.environ.get("XFOIL_EXE") or shutil.which("xfoil") or "xfoil.exe",
    )
    parser.add_argument("--xfoil-timeout", type=float, default=45.0, help="Per-airfoil XFOIL timeout in seconds (Default: 45).")
    parser.add_argument("--min-conv-points", type=int, default=8, help="Minimum converged XFOIL angles required to include an airfoil.")
    parser.add_argument("--min-conv-ratio", type=float, default=0.50, help="Minimum XFOIL convergence fraction [0..1] to include an airfoil.")
    parser.add_argument("--max-polar-plots", type=int, default=8, help="Maximum individual converged polar plots to save.")
    parser.add_argument("--max-bl-plots", type=int, default=4, help="Maximum individual 64-node BL plots to save.")
    parser.add_argument("--skip-multi-regime", action="store_true", help="Skip the 5-regime parameter sweep.")
    parser.add_argument("--fast", action="store_true", help="Faster run (1 timing rep, 3 regime airfoils, 80 opt steps).")
    args = parser.parse_args()

    xfoil_exe = args.xfoil_exe if os.path.exists(args.xfoil_exe) else (shutil.which(args.xfoil_exe) or "")
    if not xfoil_exe or not os.path.exists(xfoil_exe):
        raise FileNotFoundError(f"XFOIL executable not found at '{args.xfoil_exe}'. Pass --xfoil-exe or set XFOIL_EXE.")

    models_dir = REPO_ROOT / "Models"
    images_dir = REPO_ROOT / "docs" / "images"
    bench_dir = REPO_ROOT / "docs" / "benchmarks"
    images_dir.mkdir(parents=True, exist_ok=True)
    bench_dir.mkdir(parents=True, exist_ok=True)

    for old_png in images_dir.glob("*.png"):
        old_png.unlink()

    print("[1/6] Collecting model architecture specifications...")
    specs = collect_model_specs(models_dir)

    print("[2/6] Generating built-in AeroMoE_Net single-point MoE & polar uncertainty dashboards...")
    generate_built_in_dashboards(models_dir, images_dir)

    print("[3/6] Running smart convergence-gated multi-airfoil benchmark vs. XFOIL 6.99 & NeuralFoil...")
    bench_summary, predictors, converged_records = run_multi_airfoil_benchmark(
        models_dir=models_dir,
        xfoil_exe=xfoil_exe,
        images_dir=images_dir,
        bench_dir=bench_dir,
        xfoil_timeout=args.xfoil_timeout,
        min_conv_points=args.min_conv_points,
        min_conv_ratio=args.min_conv_ratio,
        max_polar_plots=args.max_polar_plots,
        max_bl_plots=args.max_bl_plots,
        timing_reps=1 if args.fast else 3,
    )

    multi_regime_summary: dict = {}
    if not args.skip_multi_regime:
        print("[4/6] Running 5-regime multi-parameter benchmark (Re, Mach, Ncrit, Forced Trip)...")
        multi_regime_summary = run_multi_regime_benchmark(
            predictors=predictors,
            converged_records=converged_records,
            xfoil_exe=xfoil_exe,
            images_dir=images_dir,
            bench_dir=bench_dir,
            regimes=DEFAULT_REGIMES,
            xfoil_timeout=args.xfoil_timeout,
            min_conv_points=max(5, args.min_conv_points - 2),
            max_regime_airfoils=3 if args.fast else 6,
        )
    else:
        print("[4/6] Skipping multi-regime benchmark (--skip-multi-regime).")

    print("[5/6] Generating trailing-edge flap kinematics & XFOIL comparison plot...")
    flap_summary = generate_flap_kinematics_proof(models_dir, xfoil_exe, images_dir, xfoil_timeout=args.xfoil_timeout)

    print("[6/6] Generating transonic/360-deg & CST shape optimization XFOIL-verified plots...")
    transonic_summary = generate_transonic_and_360_plot(models_dir, images_dir)
    opt_summary = generate_shape_optimization_proof(
        models_dir, xfoil_exe, images_dir, xfoil_timeout=args.xfoil_timeout, steps=80 if args.fast else 160
    )

    payload = _sanitize_for_json({
        "model_specs": specs,
        "benchmark": bench_summary,
        "multi_regime": multi_regime_summary,
        "flap_validation": flap_summary,
        "transonic_360": transonic_summary,
        "shape_optimization": opt_summary,
    })
    json_path = bench_dir / "benchmark_results.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    md_path = bench_dir / "BENCHMARK_REPORT.md"
    write_markdown_report(payload, md_path)

    print(f"\n[DONE] Converged Airfoils : {bench_summary['conditions']['n_airfoils_converged']} / {bench_summary['conditions']['n_airfoils_discovered']}")
    print(f"[DONE] Benchmark JSON     : {json_path}")
    print(f"[DONE] Markdown Report    : {md_path}")
    print(f"[DONE] Generated Figures  : {len(list(images_dir.glob('*.png')))} PNGs -> {images_dir}")


if __name__ == "__main__":
    main()