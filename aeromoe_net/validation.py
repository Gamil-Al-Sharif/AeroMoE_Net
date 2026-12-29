#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Input Validation Engine for AeroMoE_Net.

Ensures geometry descriptors, coordinate files, flow conditions, flap kinematics,
model selections, and optimization bounds are physically realistic, mathematically
bounded, and structurally sound before solver execution.
"""

from __future__ import annotations

import os
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import numpy as np


VALID_MODEL_TYPES = ("128", "256", "512", "ensemble")


class AeroMoEValidationError(ValueError):
    """Structured validation error raised when AeroMoE_Net inputs are invalid."""


def _is_real_number(val: Any) -> bool:
    return isinstance(val, (int, float, np.integer, np.floating)) and not isinstance(val, bool)


def _require_finite_float(val: Any, name: str) -> float:
    if not _is_real_number(val):
        raise AeroMoEValidationError(
            f"Parameter '{name}' must be a real numeric scalar, got {type(val).__name__}."
        )
    fval = float(val)
    if not np.isfinite(fval):
        raise AeroMoEValidationError(f"Parameter '{name}' must be finite (got {val!r}).")
    return fval


def validate_naca_code(digits: Any) -> str:
    """Validate a 4-digit or standard 5-digit NACA airfoil designation."""
    if digits is None or isinstance(digits, bool):
        raise AeroMoEValidationError("NACA code must be a 4- or 5-digit string (e.g. '2412', '23012').")
    s = str(digits).strip()
    if len(s) not in (4, 5) or not s.isdigit():
        raise AeroMoEValidationError(
            f"Invalid NACA code '{digits}'. Expected exactly 4 or 5 digits (e.g. '0012', '4412', '23012')."
        )
    if len(s) == 5:
        camber_idx = int(s[1])
        if not (1 <= camber_idx <= 5):
            raise AeroMoEValidationError(
                f"Invalid 5-digit NACA code '{s}': 2nd digit (camber position index) must be in 1..5, got {camber_idx}."
            )
        if s[2] != "0":
            raise AeroMoEValidationError(
                f"Invalid 5-digit NACA code '{s}': only standard non-reflex series (3rd digit '0') are supported."
            )
    return s


def validate_dat_file(coord_file: str) -> np.ndarray:
    """Parse and validate a Selig/Lednicer airfoil coordinate .dat/.txt file."""
    if not isinstance(coord_file, (str, os.PathLike)):
        raise AeroMoEValidationError(f"coord_file must be a path string, got {type(coord_file).__name__}.")
    path_str = os.fspath(coord_file)
    if not os.path.isfile(path_str):
        raise FileNotFoundError(f"Airfoil coordinate file not found: '{path_str}'.")

    raw_pts = []
    with open(path_str, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line_s = line.strip()
            if not line_s or line_s.startswith("#"):
                continue
            parts = line_s.split()
            if len(parts) >= 2:
                try:
                    x_v, y_v = float(parts[0]), float(parts[1])
                    raw_pts.append([x_v, y_v])
                except ValueError:
                    continue

    if len(raw_pts) < 4:
        raise AeroMoEValidationError(
            f"Airfoil file '{path_str}' contains {len(raw_pts)} valid coordinate pairs; at least 4 points are required."
        )

    pts = np.asarray(raw_pts, dtype=np.float64)
    if not np.all(np.isfinite(pts)):
        raise AeroMoEValidationError(f"Airfoil file '{path_str}' contains non-finite (NaN/Inf) coordinates.")
    x_span = float(np.max(pts[:, 0]) - np.min(pts[:, 0]))
    if x_span <= 1e-12:
        raise AeroMoEValidationError(f"Airfoil file '{path_str}' has degenerate zero chord span (dx={x_span:.2e}).")
    return pts.T


def validate_coords_array(coords: Any) -> np.ndarray:
    """Validate an in-memory (2, N) or (N, 2) airfoil coordinate array."""
    try:
        arr = np.asarray(coords, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise AeroMoEValidationError(f"coords could not be converted to a float64 array: {exc}") from exc

    if arr.ndim != 2 or (arr.shape[0] != 2 and arr.shape[1] != 2):
        raise AeroMoEValidationError(
            f"coords must be a 2D array with shape (2, N) or (N, 2), got {arr.shape}."
        )
    if arr.shape[0] > arr.shape[1]:
        arr = arr.T
    if arr.shape[1] < 4:
        raise AeroMoEValidationError(f"coords must contain at least 4 airfoil points, got {arr.shape[1]}.")
    if not np.all(np.isfinite(arr)):
        raise AeroMoEValidationError("coords contains non-finite (NaN/Inf) values.")
    x_span = float(np.max(arr[0, :]) - np.min(arr[0, :]))
    if x_span <= 1e-12:
        raise AeroMoEValidationError(f"coords has degenerate zero chord span (dx={x_span:.2e}).")
    return arr


def validate_cst_weights(cst_weights: Any) -> np.ndarray:
    """Validate an 18-parameter CST airfoil vector."""
    try:
        arr = np.asarray(cst_weights, dtype=np.float32).ravel()
    except (TypeError, ValueError) as exc:
        raise AeroMoEValidationError(f"cst_weights must be a numeric sequence of length 18: {exc}") from exc

    if arr.shape != (18,):
        raise AeroMoEValidationError(f"cst_weights must contain exactly 18 entries, got shape {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise AeroMoEValidationError("cst_weights contains non-finite (NaN/Inf) values.")
    if float(arr[17]) < -1e-5:
        raise AeroMoEValidationError(
            f"cst_weights[17] (trailing-edge thickness) cannot be negative (got {float(arr[17]):.6g})."
        )
    return arr


def validate_flap_params(
    flap_hinge_x: Optional[float],
    flap_deflection_deg: float,
    flap_hinge_z: Optional[float],
    flap_blend_zone: float,
) -> Tuple[Optional[float], float, Optional[float], float]:
    """Validate trailing-edge flap hinge location, deflection angle, and blend zone."""
    xh_out: Optional[float] = None
    if flap_hinge_x is not None:
        xh_out = _require_finite_float(flap_hinge_x, "flap_hinge_x")
        if not (0.0 < xh_out <= 1.0):
            raise AeroMoEValidationError(
                f"flap_hinge_x must lie in (0.0, 1.0], got {xh_out}."
            )

    def_out = _require_finite_float(flap_deflection_deg, "flap_deflection_deg")
    if not (-60.0 <= def_out <= 60.0):
        raise AeroMoEValidationError(
            f"flap_deflection_deg must lie in [-60.0, 60.0] deg, got {def_out}."
        )

    zh_out: Optional[float] = None
    if flap_hinge_z is not None:
        zh_out = _require_finite_float(flap_hinge_z, "flap_hinge_z")

    blend_out = _require_finite_float(flap_blend_zone, "flap_blend_zone")
    if not (0.0 <= blend_out <= 0.5):
        raise AeroMoEValidationError(
            f"flap_blend_zone must lie in [0.0, 0.5], got {blend_out}."
        )

    return xh_out, def_out, zh_out, blend_out


def validate_npanel(npanel: Any) -> int:
    """Validate panel count for curvature-clustered paneling."""
    if isinstance(npanel, bool) or not isinstance(npanel, (int, np.integer)):
        raise AeroMoEValidationError(f"npanel must be an integer, got {type(npanel).__name__}.")
    n_val = int(npanel)
    if not (20 <= n_val <= 1000):
        raise AeroMoEValidationError(f"npanel must be in [20, 1000], got {n_val}.")
    return n_val


def validate_model_spec(model_type: Union[int, str]) -> str:
    """Validate model architecture size."""
    if isinstance(model_type, bool):
        raise AeroMoEValidationError("model_type cannot be a boolean.")
    m_str = str(model_type).strip().lower()
    if m_str not in VALID_MODEL_TYPES:
        raise AeroMoEValidationError(
            f"Unknown model_type '{model_type}'. Choose one of {VALID_MODEL_TYPES}."
        )
    return m_str


def validate_flow_conditions(
    alpha: Any,
    Re: float,
    Mach: float,
    Ncrit: float,
    xtr_up: float,
    xtr_lo: float,
) -> Tuple[np.ndarray, float, float, float, float, float]:
    """Validate aerodynamic operating-point inputs before neural evaluation."""
    try:
        alpha_arr = np.atleast_1d(np.asarray(alpha, dtype=np.float32)).ravel()
    except (TypeError, ValueError) as exc:
        raise AeroMoEValidationError(f"alpha must be numeric scalar or 1D sequence: {exc}") from exc

    if alpha_arr.size > 0 and not np.all(np.isfinite(alpha_arr)):
        raise AeroMoEValidationError("alpha contains non-finite (NaN/Inf) values.")

    re_val = _require_finite_float(Re, "Re")
    if not (0.0 < re_val <= 1.0e10):
        raise AeroMoEValidationError(f"Reynolds number Re must lie in (0, 1e10], got {re_val}.")

    mach_val = _require_finite_float(Mach, "Mach")
    if not (0.0 <= mach_val <= 2.0):
        raise AeroMoEValidationError(f"Mach number must lie in [0.0, 2.0], got {mach_val}.")

    ncrit_val = _require_finite_float(Ncrit, "Ncrit")
    if not (0.0 <= ncrit_val <= 25.0):
        raise AeroMoEValidationError(f"Ncrit must lie in [0.0, 25.0], got {ncrit_val}.")

    xu_val = _require_finite_float(xtr_up, "xtr_up")
    if not (0.0 <= xu_val <= 1.0):
        raise AeroMoEValidationError(f"xtr_up must lie in [0.0, 1.0], got {xu_val}.")

    xl_val = _require_finite_float(xtr_lo, "xtr_lo")
    if not (0.0 <= xl_val <= 1.0):
        raise AeroMoEValidationError(f"xtr_lo must lie in [0.0, 1.0], got {xl_val}.")

    return alpha_arr, re_val, mach_val, ncrit_val, xu_val, xl_val


def validate_optimizer_config(
    init_naca: str,
    target_cls: Sequence[float],
    cl_weights: Sequence[float],
    Re_base: float,
    Mach: float,
    cm_min: float,
    main_spar_xc: float,
    main_spar_tc: float,
    rear_spar_xc: float,
    rear_spar_tc: float,
    steps: int,
    lr: float,
) -> dict:
    """Validate airfoil shape optimizer parameters and structural spar constraints."""
    naca_clean = validate_naca_code(init_naca)

    tgt = np.asarray(target_cls, dtype=np.float64).ravel()
    wts = np.asarray(cl_weights, dtype=np.float64).ravel()
    if tgt.size == 0:
        raise AeroMoEValidationError("target_cls must contain at least one target lift coefficient.")
    if tgt.shape != wts.shape:
        raise AeroMoEValidationError(
            f"target_cls length ({tgt.size}) must match cl_weights length ({wts.size})."
        )
    if not np.all(np.isfinite(tgt)) or np.any(np.abs(tgt) > 5.0):
        raise AeroMoEValidationError("target_cls values must be finite and within [-5.0, 5.0].")
    if not np.all(np.isfinite(wts)) or np.any(wts < 0.0) or float(np.sum(wts)) <= 0.0:
        raise AeroMoEValidationError("cl_weights must be finite, non-negative, and sum to > 0.")

    re_val = _require_finite_float(Re_base, "Re_base")
    if not (1.0e3 <= re_val <= 1.0e10):
        raise AeroMoEValidationError(f"Re_base must lie in [1e3, 1e10], got {re_val}.")

    mach_val = _require_finite_float(Mach, "Mach")
    if not (0.0 <= mach_val < 1.0):
        raise AeroMoEValidationError(f"Optimizer Mach must lie in [0.0, 1.0), got {mach_val}.")

    cm_val = _require_finite_float(cm_min, "cm_min")

    m_xc = _require_finite_float(main_spar_xc, "main_spar_xc")
    r_xc = _require_finite_float(rear_spar_xc, "rear_spar_xc")
    if not (0.0 < m_xc < 1.0) or not (0.0 < r_xc < 1.0):
        raise AeroMoEValidationError(
            f"Spar chord locations must lie in (0.0, 1.0), got main={m_xc}, rear={r_xc}."
        )

    m_tc = _require_finite_float(main_spar_tc, "main_spar_tc")
    r_tc = _require_finite_float(rear_spar_tc, "rear_spar_tc")
    if not (0.0 <= m_tc < 1.0) or not (0.0 <= r_tc < 1.0):
        raise AeroMoEValidationError(
            f"Spar thickness bounds must lie in [0.0, 1.0), got main={m_tc}, rear={r_tc}."
        )

    if isinstance(steps, bool) or not isinstance(steps, (int, np.integer)) or int(steps) < 1:
        raise AeroMoEValidationError(f"steps must be a positive integer >= 1, got {steps!r}.")

    lr_val = _require_finite_float(lr, "lr")
    if lr_val <= 0.0:
        raise AeroMoEValidationError(f"Learning rate lr must be > 0, got {lr_val}.")

    return {
        "init_naca": naca_clean,
        "target_cls": tgt,
        "cl_weights": wts,
        "Re_base": re_val,
        "Mach": mach_val,
        "cm_min": cm_val,
        "main_spar_xc": m_xc,
        "main_spar_tc": m_tc,
        "rear_spar_xc": r_xc,
        "rear_spar_tc": r_tc,
        "steps": int(steps),
        "lr": lr_val,
    }


def validate_run_config(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Validate a complete configuration dictionary (for JSON/CLI/automated runs)."""
    if not isinstance(cfg, dict):
        raise AeroMoEValidationError(f"Configuration must be a dictionary, got {type(cfg).__name__}.")

    model_type = validate_model_spec(cfg.get("model", "512"))
    alpha_arr, re_v, mach_v, ncrit_v, xu_v, xl_v = validate_flow_conditions(
        alpha=cfg.get("alpha", 4.0),
        Re=cfg.get("Re", 1.0e6),
        Mach=cfg.get("Mach", 0.15),
        Ncrit=cfg.get("Ncrit", 9.0),
        xtr_up=cfg.get("xtr_up", 1.0),
        xtr_lo=cfg.get("xtr_lo", 1.0),
    )

    flap_xh, flap_def, flap_hz, flap_blend = validate_flap_params(
        cfg.get("flap_hinge_x"),
        cfg.get("flap_deflection_deg", 0.0),
        cfg.get("flap_hinge_z"),
        cfg.get("flap_blend_zone", 0.02),
    )

    naca = cfg.get("naca")
    coord_file = cfg.get("coord_file")
    coords = cfg.get("coords")
    cst_weights = cfg.get("cst_weights")

    if coord_file is not None:
        validate_dat_file(coord_file)
    elif coords is not None:
        validate_coords_array(coords)
    elif cst_weights is not None:
        validate_cst_weights(cst_weights)
    else:
        naca = validate_naca_code(naca if naca is not None else "2412")

    return {
        "model": model_type,
        "naca": naca,
        "coord_file": coord_file,
        "coords": coords,
        "cst_weights": cst_weights,
        "alpha": alpha_arr,
        "Re": re_v,
        "Mach": mach_v,
        "Ncrit": ncrit_v,
        "xtr_up": xu_v,
        "xtr_lo": xl_v,
        "flap_hinge_x": flap_xh,
        "flap_deflection_deg": flap_def,
        "flap_hinge_z": flap_hz,
        "flap_blend_zone": flap_blend,
    }


def prompt_interactive_config(default_models_dir: str) -> Dict[str, Any]:
    """Interactive CLI wizard that prompts and validates solver configuration."""
    print("=" * 72)
    print(" AEROMOE_NET INTERACTIVE CONFIGURATION & VALIDATION WIZARD")
    print("=" * 72)

    def _ask(prompt_txt: str, default: str) -> str:
        raw = input(f"  {prompt_txt} [{default}]: ").strip()
        return raw if raw else default

    while True:
        try:
            model_raw = _ask("Model size (128 / 256 / 512 / ensemble)", "ensemble")
            source_mode = _ask("Airfoil source (naca / file)", "naca").lower()
            naca_val: Optional[str] = None
            file_val: Optional[str] = None
            if source_mode == "file":
                file_val = _ask("Path to .dat/.txt coordinate file", "airfoils/SG6040.dat")
            elif source_mode == "naca":
                naca_val = _ask("NACA 4/5-digit code", "4412")
            else:
                raise AeroMoEValidationError("Airfoil source must be 'naca' or 'file'.")

            alpha_raw = _ask("Alpha (single deg, or 'start:end:step' sweep)", "4.0")
            if ":" in alpha_raw:
                parts = [float(p.strip()) for p in alpha_raw.split(":")]
                if len(parts) != 3 or parts[2] <= 0:
                    raise AeroMoEValidationError("Alpha sweep must be 'start:end:step' with step > 0.")
                alpha_val: Any = np.arange(parts[0], parts[1] + parts[2] * 0.001, parts[2], dtype=np.float32)
            else:
                alpha_val = float(alpha_raw)

            re_val = float(_ask("Reynolds number Re", "2e6"))
            mach_val = float(_ask("Mach number", "0.15"))
            ncrit_val = float(_ask("Ncrit", "9.0"))
            xtr_u = float(_ask("Upper transition trip xtr_up (0..1)", "1.0"))
            xtr_l = float(_ask("Lower transition trip xtr_lo (0..1)", "1.0"))

            flap_raw = _ask("Trailing-edge flap ('x_hinge,deg' or 'none')", "none")
            flap_xh, flap_def = None, 0.0
            if flap_raw.lower() not in ("none", "no", ""):
                fparts = [float(p.strip()) for p in flap_raw.replace(",", " ").split()]
                if len(fparts) != 2:
                    raise AeroMoEValidationError("Flap input must be 'x_hinge,deg' (e.g. '0.80,5.0').")
                flap_xh, flap_def = fparts[0], fparts[1]

            validated = validate_run_config({
                "model": model_raw,
                "naca": naca_val,
                "coord_file": file_val,
                "alpha": alpha_val,
                "Re": re_val,
                "Mach": mach_val,
                "Ncrit": ncrit_val,
                "xtr_up": xtr_u,
                "xtr_lo": xtr_l,
                "flap_hinge_x": flap_xh,
                "flap_deflection_deg": flap_def,
            })
            validated["models_dir"] = default_models_dir
            print("[OK] All inputs validated successfully.\n")
            return validated
        except (AeroMoEValidationError, FileNotFoundError, ValueError) as exc:
            print(f"[!] Invalid input: {exc} Please try again.\n")
