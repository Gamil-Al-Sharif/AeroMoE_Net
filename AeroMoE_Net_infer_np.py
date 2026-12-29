#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
==============================================================================
FILE: AeroMoE_Net_infer_np.py
PROJECT: AeroMoE_Net Deep Aerodynamic Solver (100% Pure NumPy / Zero PyTorch)
DEVELOPER: Gamil Abdullah Al-Sharif & Yahya Abdullah Al-Wazir
DEPARTMENT: Mechanical Engineering, Sana'a, Yemen
CONTACT: mely104haja@gmail.com
DESCRIPTION: Standalone Inference, Trailing-Edge Flap Kinematics, Pure 64-Node
             Boundary-Layer Prediction, and Multi-Panel Visualization Engine
             for AeroMoE_Net Master Models (128, 256, 512, Ensemble).
==============================================================================
"""

import os
import time
import json
import csv
import argparse
import warnings
from typing import Optional, Union, List, Dict, Tuple

import numpy as np
from scipy.special import comb
from scipy.interpolate import CubicSpline, interp1d
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from aeromoe_net.resources import get_default_models_dir
from aeromoe_net.validation import (
    prompt_interactive_config,
    validate_coords_array,
    validate_cst_weights,
    validate_dat_file,
    validate_flap_params,
    validate_flow_conditions,
    validate_model_spec,
    validate_naca_code,
    validate_npanel,
    validate_run_config,
)

DEFAULT_MODELS_DIR = get_default_models_dir()

SEQ_LEN = 64
_XN_64 = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, SEQ_LEN, dtype=np.float32)))
_DX_64 = np.gradient(_XN_64).astype(np.float32) * 10.0
_COSINE_GRID_NP = np.stack([_XN_64, _DX_64], axis=0)[None, :, :]

_TRAPZ_W = np.zeros_like(_XN_64)
_TRAPZ_W[0]    = 0.5 * (_XN_64[1] - _XN_64[0])
_TRAPZ_W[1:-1] = 0.5 * (_XN_64[2:] - _XN_64[:-2])
_TRAPZ_W[-1]   = 0.5 * (_XN_64[-1] - _XN_64[-2])

_BETA_500 = np.linspace(0.0, np.pi, 500)
_X_COS_500 = 0.5 * (1.0 - np.cos(_BETA_500))
_S_FINE_2000 = np.linspace(0.0, 1.0, 2000)
_QUAD_X = np.array([0.046910077, 0.230765345, 0.5, 0.769234655, 0.953089923])
_QUAD_W = np.array([0.118463443, 0.239314335, 0.284444444, 0.239314335, 0.118463443])


# ==============================================================================
# 1. TWO-STAGE ORTHOGONAL CST & GEOMETRY ENGINE
# ==============================================================================
class CST_Engine:
    def __init__(self, num_weights_top: int = 8, num_weights_bot: int = 8):
        self.nw_top = num_weights_top
        self.nw_bot = num_weights_bot
        self._N = self.nw_top - 1
        self._i_arr = np.arange(self._N + 1)[:, None]
        self._K_col = comb(self._N, np.arange(self._N + 1))[:, None]

    def fit_airfoil(self, x: np.ndarray, y: np.ndarray) -> dict:
        x_safe = np.clip(np.asarray(x, dtype=np.float64), 0.0, 1.0)
        y_arr  = np.asarray(y, dtype=np.float64)

        le_idx = int(np.argmin(x_safe))
        idx_arr = np.arange(len(x_safe))

        if np.mean(y_arr[: le_idx + 1]) > np.mean(y_arr[le_idx:]):
            is_upper = idx_arr <= le_idx
        else:
            is_upper = idx_arr >= le_idx

        C = (x_safe ** 0.5) * (1.0 - x_safe)
        S_matrix = (
            self._K_col
            * (x_safe[None, :] ** self._i_arr)
            * ((1.0 - x_safe)[None, :] ** (self._N - self._i_arr))
        )

        A_lower = np.where(is_upper, 0.0, C * S_matrix)
        A_upper = np.where(is_upper, C * S_matrix, 0.0)
        A_TE    = np.where(is_upper, 0.5 * x_safe, -0.5 * x_safe)
        A_LE    = x_safe * (np.maximum(1.0 - x_safe, 0.0) ** (self.nw_top + 0.5))

        A_17 = np.column_stack([A_lower.T, A_upper.T, A_TE])
        W17, _, _, _ = np.linalg.lstsq(A_17, y_arr, rcond=None)

        if W17[-1] < 0.0:
            W16, _, _, _ = np.linalg.lstsq(A_17[:, :-1], y_arr, rcond=None)
            w_lo = W16[:8]
            w_up = W16[8:16]
            te_thick = 0.0
            y_fit = A_17[:, :-1] @ W16
        else:
            w_lo = W17[:8]
            w_up = W17[8:16]
            te_thick = float(W17[-1])
            y_fit = A_17 @ W17

        res = y_arr - y_fit
        le_weight = float(np.dot(A_LE, res) / max(float(np.dot(A_LE, A_LE)), 1e-12))

        return {
            "weights_lower": w_lo.tolist(),
            "weights_upper": w_up.tolist(),
            "leading_edge_weight": le_weight,
            "TE_thickness": te_thick,
        }


_SHARED_CST = CST_Engine(8, 8)


def _cst_eval(w: np.ndarray, x: np.ndarray, n1: float, n2: float, dz: float, w_le: float = 0.0) -> np.ndarray:
    c = (x ** n1) * ((1.0 - x) ** n2)
    n = len(w) - 1
    k_arr = comb(n, np.arange(n + 1))
    s = np.zeros_like(x)
    for i in range(len(w)):
        s += k_arr[i] * (x ** i) * ((1.0 - x) ** (n - i)) * w[i]
    lem = w_le * x * (np.maximum(1.0 - x, 0.0) ** (len(w) + 0.5))
    return c * s + lem + x * dz


def sanitize_coords(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64).copy()
    if X.shape[0] > X.shape[1]:
        X = X.T

    x_min, x_max = np.min(X[0, :]), np.max(X[0, :])
    span = max(x_max - x_min, 1e-12)
    X[0, :] = (X[0, :] - x_min) / span
    X[1, :] = X[1, :] / span

    dx = np.diff(X[0, :])
    jumps = np.where(dx < -0.4)[0]
    if len(jumps) == 1:
        split = jumps[0] + 1
        part1, part2 = X[:, :split], X[:, split:]
    else:
        le_idx = int(np.argmin(X[0, :]))
        part1, part2 = X[:, : le_idx + 1], X[:, le_idx:]

    if part1[0, 0] > part1[0, -1]:
        part1 = np.fliplr(part1)
    if part2[0, 0] > part2[0, -1]:
        part2 = np.fliplr(part2)

    def clean_surface(p):
        x, y = p[0, :], p[1, :]
        xc, yc = [x[0]], [y[0]]
        max_x = x[0]
        for i in range(1, len(x)):
            dist = np.hypot(x[i] - xc[-1], y[i] - yc[-1])
            if dist > 1e-5 and x[i] >= max_x - 1e-4:
                xc.append(x[i])
                yc.append(y[i])
                max_x = max(max_x, x[i])
        return np.array(xc), np.array(yc)

    x1, y1 = clean_surface(part1)
    x2, y2 = clean_surface(part2)

    if np.mean(y1) > np.mean(y2):
        xu, yu, xl, yl = x1, y1, x2, y2
    else:
        xu, yu, xl, yl = x2, y2, x1, y1

    gap = yu[-1] - yl[-1]
    min_gap = 0.002
    if gap < min_gap:
        diff = (min_gap - gap) / 2.0
        mask_u = xu > 0.7
        blend_u = (xu[mask_u] - 0.7) / 0.3
        yu[mask_u] += diff * (3.0 * blend_u ** 2 - 2.0 * blend_u ** 3)

        mask_l = xl > 0.7
        blend_l = (xl[mask_l] - 0.7) / 0.3
        yl[mask_l] -= diff * (3.0 * blend_l ** 2 - 2.0 * blend_l ** 3)

    x_final = np.concatenate((xl[::-1], xu[1:]))
    y_final = np.concatenate((yl[::-1], yu[1:]))
    te_x = max(x_final[0], x_final[-1])
    x_final[0] = te_x
    x_final[-1] = te_x
    return np.vstack((x_final, y_final))


def generate_naca_coords(digits: str) -> np.ndarray:
    digits = validate_naca_code(digits)
    x = _X_COS_500
    t = 0.2969 * np.sqrt(x) - 0.126 * x - 0.3516 * x ** 2 + 0.2843 * x ** 3 - 0.1015 * x ** 4
    t = t * (float(digits[-2:]) * 0.01) / 0.2
    c = np.zeros_like(x)

    if len(digits) == 4:
        m, p = float(digits[0]) * 0.01, float(digits[1]) * 0.1
        if m > 0 and p > 0:
            mask1 = x >= p
            c[mask1] = (m / (1.0 - p) ** 2) * ((1.0 - 2.0 * p) + 2.0 * p * x[mask1] - x[mask1] ** 2)
            mask2 = x < p
            c[mask2] = (m / p ** 2) * (2.0 * p * x[mask2] - x[mask2] ** 2)
    elif len(digits) == 5:
        n = int(digits[1])
        mv = [0.058, 0.126, 0.2025, 0.29, 0.391]
        cv = [361.4, 51.64, 15.957, 6.643, 3.23]
        m, cc = mv[n - 1], cv[n - 1]
        mask1 = x <= m
        c[mask1] = (cc / 6.0) * (x[mask1] ** 3 - 3.0 * m * x[mask1] ** 2 + m ** 2 * (3.0 - m) * x[mask1])
        mask2 = x > m
        c[mask2] = (cc / 6.0) * m ** 3 * (1.0 - x[mask2])

    zu, zl = c + t, c - t
    xs = np.concatenate((np.flip(x), x[1:]))
    zs = np.concatenate((np.flip(zl), zu[1:]))
    return sanitize_coords(np.vstack((xs, zs)))


def generate_cst_coords(cst_18: Union[list, np.ndarray]) -> np.ndarray:
    cst_18 = validate_cst_weights(cst_18).astype(np.float64)
    w_lo, w_up = cst_18[:8], cst_18[8:16]
    w_le, dz_te = float(cst_18[16]), float(cst_18[17])
    x = _X_COS_500
    yu = _cst_eval(w_up, x, 0.5, 1.0,  dz_te / 2.0, w_le)
    yl = _cst_eval(w_lo, x, 0.5, 1.0, -dz_te / 2.0, w_le)
    xs = np.concatenate((x[::-1], x[1:]))
    zs = np.concatenate((yl[::-1], yu[1:]))
    return sanitize_coords(np.vstack((xs, zs)))


def apply_flap_deflection(
    xpoint: np.ndarray, xh: float, eta_deg: float, zh: Optional[float] = None, blend_zone: float = 0.02
) -> Tuple[np.ndarray, np.ndarray]:
    X = xpoint.copy()
    N = X.shape[1]

    if zh is None:
        le_idx = int(np.argmin(X[0, :]))
        p1_x, p1_y = X[0, : le_idx + 1][::-1], X[1, : le_idx + 1][::-1]
        p2_x, p2_y = X[0, le_idx:], X[1, le_idx:]
        y1_h = float(np.interp(xh, p1_x, p1_y))
        y2_h = float(np.interp(xh, p2_x, p2_y))
        zh = 0.5 * (y1_h + y2_h)

    xzhinge = np.array([float(xh), float(zh)], dtype=np.float64)
    if abs(eta_deg) < 1e-7:
        return X, xzhinge

    rad = np.radians(eta_deg)
    cos_e, sin_e = np.cos(rad), np.sin(rad)
    R = np.array([[cos_e, sin_e], [-sin_e, cos_e]])

    if blend_zone <= 1e-5:
        idx_f = np.nonzero(X[0, :] > xh)[0]
        for i in idx_f:
            X[:, i] = xzhinge + R @ (X[:, i] - xzhinge)
        i_rem = idx_f[X[0, idx_f] < xh]
        i_keep = np.setdiff1d(np.arange(N), i_rem)
        X = X[:, i_keep]
    else:
        for i in range(N):
            x = X[0, i]
            if x <= xh - blend_zone:
                continue
            p_orig = X[:, i]
            p_rot = xzhinge + R @ (p_orig - xzhinge)
            if x >= xh + blend_zone:
                X[:, i] = p_rot
            else:
                t = (x - (xh - blend_zone)) / (2.0 * blend_zone)
                weight = (t ** 3) * (t * (t * 6.0 - 15.0) + 10.0)
                X[:, i] = (1.0 - weight) * p_orig + weight * p_rot
    return X, xzhinge


def _spline2d(X: np.ndarray) -> dict:
    dx = np.diff(X, axis=1)
    S = np.concatenate(([0.0], np.cumsum(np.hypot(dx[0, :], dx[1, :]))))
    PPX, PPY = CubicSpline(S, X[0, :]), CubicSpline(S, X[1, :])
    for _ in range(3):
        ds = np.diff(S)
        st = _QUAD_X[:, None] * ds[None, :]
        px, py = PPX.c[:, :], PPY.c[:, :]
        xs = 3.0 * px[0] * st ** 2 + 2.0 * px[1] * st + px[2]
        ys = 3.0 * py[0] * st ** 2 + 2.0 * py[1] * st + py[2]
        seg_len = np.sum(_QUAD_W[:, None] * np.hypot(xs, ys), axis=0) * ds
        S = np.concatenate(([0.0], np.cumsum(seg_len)))
        PPX, PPY = CubicSpline(S, X[0, :]), CubicSpline(S, X[1, :])
    return {"X": PPX, "Y": PPY}


def make_curvature_panels(xpoint: np.ndarray, npanel: int = 160) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    xmin, xmax = np.min(xpoint[0, :]), np.max(xpoint[0, :])
    PP = _spline2d(xpoint)
    nfine = 501
    s = np.linspace(0.0, PP["X"].x[-1], nfine)
    xyfine = np.vstack((PP["X"](s), PP["Y"](s)))
    PPfine = _spline2d(xyfine)

    s = PPfine["X"].x
    ds = np.diff(s)
    st = _QUAD_X[:, None] * ds[None, :]
    px0, px1 = PPfine["X"].c[0, :], PPfine["X"].c[1, :]
    py0, py1 = PPfine["Y"].c[0, :], PPfine["Y"].c[1, :]
    xss = 6.0 * px0[None, :] * st + 2.0 * px1[None, :]
    yss = 6.0 * py0[None, :] * st + 2.0 * py1[None, :]
    skint = 0.02 + 0.5 * np.sum(_QUAD_W[:, None] * np.hypot(xss, yss), axis=0) * ds
    xx = (0.5 * (xyfine[0, :-1] + xyfine[0, 1:]) - xmin) / max(xmax - xmin, 1e-12)
    te_term = 0.05 * np.exp(-100.0 * (1.0 - xx))
    sk = np.concatenate(([0.0], np.cumsum(skint + te_term)))
    sk += 2.0 * np.sum(sk) / nfine

    s_tgt = interp1d(sk, s, kind="cubic")(np.linspace(np.min(sk), np.max(sk), npanel + 1))
    X_pan = np.vstack((PPfine["X"](s_tgt), PPfine["Y"](s_tgt)))
    XS_pan = np.vstack((PPfine["X"].derivative()(s_tgt), PPfine["Y"].derivative()(s_tgt)))
    return X_pan, s_tgt, XS_pan


def analyze_xpoint_geometry(X: np.ndarray) -> Dict[str, float]:
    le_idx = int(np.argmin(X[0, :]))
    p1_x, p1_y = X[0, : le_idx + 1][::-1], X[1, : le_idx + 1][::-1]
    p2_x, p2_y = X[0, le_idx:], X[1, le_idx:]

    if np.mean(p1_y) > np.mean(p2_y):
        upper_x, upper_y, lower_x, lower_y = p1_x, p1_y, p2_x, p2_y
    else:
        upper_x, upper_y, lower_x, lower_y = p2_x, p2_y, p1_x, p1_y

    def _dedup_mono(xm: np.ndarray, ym: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        order = np.argsort(xm, kind="mergesort")
        xm, ym = xm[order], ym[order]
        keep = np.concatenate(([True], np.diff(xm) > 1e-9))
        return xm[keep], ym[keep]

    ux, uy = _dedup_mono(upper_x, upper_y)
    lx, ly = _dedup_mono(lower_x, lower_y)

    y_up = np.interp(_S_FINE_2000, ux, uy)
    y_lo = np.interp(_S_FINE_2000, lx, ly)
    thickness = y_up - y_lo
    camber = 0.5 * (y_up + y_lo)

    t_idx = int(np.argmax(thickness))
    c_idx = int(np.argmax(np.abs(camber)))

    x_probe = 0.0005
    zt_probe = 0.5 * float(np.interp(x_probe, ux, uy) - np.interp(x_probe, lx, ly))
    if zt_probe > 1e-6:
        a0_est = zt_probe / (np.sqrt(x_probe) - 0.4244 * x_probe)
        le_rad = float(0.5 * (a0_est ** 2))
    else:
        le_rad = 0.0

    return {
        "t_max": float(thickness[t_idx]),
        "x_t_max": float(_S_FINE_2000[t_idx]),
        "c_max": float(camber[c_idx]),
        "x_c_max": float(_S_FINE_2000[c_idx]),
        "le_radius": le_rad,
    }


def extract_airfoil_dna(
    coords: Optional[np.ndarray] = None,
    coord_file: Optional[str] = None,
    naca: Optional[str] = None,
    cst_weights: Optional[Union[list, np.ndarray]] = None,
    flap_hinge_x: Optional[float] = None,
    flap_deflection_deg: float = 0.0,
    flap_hinge_z: Optional[float] = None,
    flap_blend_zone: float = 0.02,
    npanel: int = 160,
) -> dict:
    npanel = validate_npanel(npanel)
    flap_hinge_x, flap_deflection_deg, flap_hinge_z, flap_blend_zone = validate_flap_params(
        flap_hinge_x, flap_deflection_deg, flap_hinge_z, flap_blend_zone
    )
    foil_name = "Custom Airfoil"
    if coord_file is not None:
        raw_arr = validate_dat_file(coord_file)
        xpoint_clean = sanitize_coords(raw_arr)
        foil_name = os.path.splitext(os.path.basename(coord_file))[0]
    elif coords is not None:
        xpoint_clean = sanitize_coords(validate_coords_array(coords))
    elif cst_weights is not None:
        cst_valid = validate_cst_weights(cst_weights)
        xpoint_clean = generate_cst_coords(cst_valid)
        foil_name = "CST-18 Airfoil"
    else:
        naca_str = validate_naca_code(naca if naca is not None else "2412")
        xpoint_clean = generate_naca_coords(naca_str)
        foil_name = f"NACA {naca_str}"

    panel_x_clean, _, _ = make_curvature_panels(xpoint_clean, npanel=npanel)

    has_flap = (flap_hinge_x is not None) and (abs(flap_deflection_deg) > 1e-6)
    if flap_hinge_x is not None:
        xpoint_active, xzhinge = apply_flap_deflection(
            xpoint_clean,
            xh=flap_hinge_x,
            eta_deg=flap_deflection_deg,
            zh=flap_hinge_z,
            blend_zone=flap_blend_zone,
        )
        if has_flap:
            foil_name += f" (Flap x/c={flap_hinge_x:.2f}, def={flap_deflection_deg:+.1f} deg)"
    else:
        xpoint_active = xpoint_clean.copy()
        xzhinge = None

    panel_x_active, panel_s_active, panel_t_active = make_curvature_panels(xpoint_active, npanel=npanel)


# Use spline-refined panel_x_active so coarse Selig files have an exact smooth LE (y_le ~ 0)
    x_s, y_s = panel_x_active[0, :], panel_x_active[1, :]
    x_te = 0.5 * (x_s[0] + x_s[-1])
    y_te = 0.5 * (y_s[0] + y_s[-1])
    le_idx = int(np.argmin(x_s))
    x_le, y_le = float(x_s[le_idx]), float(y_s[le_idx])

    dx_c, dy_c = x_te - x_le, y_te - y_le
    scale_fac = 1.0 / max(np.hypot(dx_c, dy_c), 1e-12)
    rot_ang_rad = -np.arctan2(dy_c, dx_c)
    rot_ang_deg = float(np.degrees(rot_ang_rad))

    x_norm = (x_s - x_le) * scale_fac
    y_norm = (y_s - y_le) * scale_fac
    cos_r, sin_r = np.cos(rot_ang_rad), np.sin(rot_ang_rad)
    xr = x_norm * cos_r - y_norm * sin_r
    yr = x_norm * sin_r + y_norm * cos_r
    xr_min, xr_max = float(np.min(xr)), float(np.max(xr))
    xr_span = max(xr_max - xr_min, 1e-12)
    xn = (xr - xr_min) / xr_span
    yn = yr / xr_span
    scale_fac = scale_fac / xr_span    
    
    # xn = np.clip(x_norm * cos_r - y_norm * sin_r, 0.0, 1.0)
    # yn = x_norm * sin_r + y_norm * cos_r

    if cst_weights is not None and not has_flap:
        weights_18 = np.asarray(cst_weights, dtype=np.float32)
        geo = analyze_xpoint_geometry(xpoint_clean)
        rot_ang_deg = 0.0
        scale_fac = 1.0
    else:
        cst_w = _SHARED_CST.fit_airfoil(xn, yn)
        weights_18 = np.array(
            cst_w["weights_lower"]
            + cst_w["weights_upper"]
            + [cst_w["leading_edge_weight"], cst_w["TE_thickness"]],
            dtype=np.float32,
        )
        # Always compute geo on the exact same canonical de-rotated frame as cst_18
        geo = analyze_xpoint_geometry(np.vstack((xn, yn)))

    return {
        "name": foil_name,
        "cst_18": weights_18,
        "geo": geo,
        "rot_ang_deg": rot_ang_deg if abs(rot_ang_deg) > 1e-3 else 0.0,
        "scale_fac": scale_fac if abs(scale_fac - 1.0) > 1e-4 else 1.0,
        "x_le": x_le,
        "y_le": y_le,
        "panel_x_clean": panel_x_clean,
        "panel_x": panel_x_active,
        "panel_s": panel_s_active,
        "panel_t": panel_t_active,
        "xzhinge": xzhinge,
        "has_flap": has_flap,
        "flap_deflection_deg": flap_deflection_deg if flap_hinge_x is not None else 0.0,
        "flap_hinge_x": flap_hinge_x,
    }

# def analyze_xpoint_geometry(X: np.ndarray) -> Dict[str, float]:
    # le_idx = int(np.argmin(X[0, :]))
    # p1_x, p1_y = X[0, : le_idx + 1][::-1], X[1, : le_idx + 1][::-1]
    # p2_x, p2_y = X[0, le_idx:], X[1, le_idx:]

    # if np.mean(p1_y) > np.mean(p2_y):
        # upper_x, upper_y, lower_x, lower_y = p1_x, p1_y, p2_x, p2_y
    # else:
        # upper_x, upper_y, lower_x, lower_y = p2_x, p2_y, p1_x, p1_y

    # u_interp = interp1d(upper_x, upper_y, kind="linear", fill_value="extrapolate")
    # l_interp = interp1d(lower_x, lower_y, kind="linear", fill_value="extrapolate")

    # y_up, y_lo = u_interp(_S_FINE_2000), l_interp(_S_FINE_2000)
    # thickness = y_up - y_lo
    # camber = 0.5 * (y_up + y_lo)

    # t_idx = int(np.argmax(thickness))
    # c_idx = int(np.argmax(np.abs(camber)))

    # x_probe = 0.0005
    # zt_probe = 0.5 * float(u_interp(x_probe) - l_interp(x_probe))
    # if zt_probe > 1e-6:
        # a0_est = zt_probe / (np.sqrt(x_probe) - 0.4244 * x_probe)
        # le_rad = float(0.5 * (a0_est ** 2))
    # else:
        # le_rad = 0.0

    # return {
        # "t_max": float(thickness[t_idx]),
        # "x_t_max": float(_S_FINE_2000[t_idx]),
        # "c_max": float(camber[c_idx]),
        # "x_c_max": float(_S_FINE_2000[c_idx]),
        # "le_radius": le_rad,
    # }


# def extract_airfoil_dna(
    # coords: Optional[np.ndarray] = None,
    # coord_file: Optional[str] = None,
    # naca: Optional[str] = None,
    # cst_weights: Optional[Union[list, np.ndarray]] = None,
    # flap_hinge_x: Optional[float] = None,
    # flap_deflection_deg: float = 0.0,
    # flap_hinge_z: Optional[float] = None,
    # flap_blend_zone: float = 0.02,
    # npanel: int = 160,
# ) -> dict:
    # foil_name = "Custom Airfoil"
    # if coord_file is not None:
        # raw_pts = []
        # with open(coord_file, "r") as fh:
            # for line in fh:
                # line_s = line.strip()
                # if not line_s or line_s.startswith("#"):
                    # continue
                # parts = line_s.split()
                # if len(parts) >= 2:
                    # try:
                        # raw_pts.append([float(parts[0]), float(parts[1])])
                    # except ValueError:
                        # pass
        # xpoint_clean = sanitize_coords(np.array(raw_pts).T)
        # foil_name = os.path.splitext(os.path.basename(coord_file))[0]
    # elif coords is not None:
        # xpoint_clean = sanitize_coords(coords)
    # elif cst_weights is not None and len(cst_weights) == 18:
        # xpoint_clean = generate_cst_coords(cst_weights)
        # foil_name = "CST-18 Airfoil"
    # else:
        # naca_str = naca if naca is not None else "2412"
        # xpoint_clean = generate_naca_coords(naca_str)
        # foil_name = f"NACA {naca_str}"

    # panel_x_clean, _, _ = make_curvature_panels(xpoint_clean, npanel=npanel)

    # has_flap = (flap_hinge_x is not None) and (abs(flap_deflection_deg) > 1e-6)
    # if flap_hinge_x is not None:
        # xpoint_active, xzhinge = apply_flap_deflection(
            # xpoint_clean,
            # xh=flap_hinge_x,
            # eta_deg=flap_deflection_deg,
            # zh=flap_hinge_z,
            # blend_zone=flap_blend_zone,
        # )
        # if has_flap:
            # foil_name += f" (Flap x/c={flap_hinge_x:.2f}, def={flap_deflection_deg:+.1f} deg)"
    # else:
        # xpoint_active = xpoint_clean.copy()
        # xzhinge = None

    # panel_x_active, panel_s_active, panel_t_active = make_curvature_panels(xpoint_active, npanel=npanel)

    # x, y = xpoint_active[0, :], xpoint_active[1, :]
    # x_te = 0.5 * (x[0] + x[-1])
    # y_te = 0.5 * (y[0] + y[-1])
    # le_idx = int(np.argmin(x))
    # x_le, y_le = x[le_idx], y[le_idx]

    # dx_c, dy_c = x_te - x_le, y_te - y_le
    # scale_fac = 1.0 / max(np.hypot(dx_c, dy_c), 1e-12)
    # rot_ang_rad = -np.arctan2(dy_c, dx_c)
    # rot_ang_deg = float(np.degrees(rot_ang_rad))

    # x_norm = (x - x_le) * scale_fac
    # y_norm = (y - y_le) * scale_fac
    # cos_r, sin_r = np.cos(rot_ang_rad), np.sin(rot_ang_rad)
    # xn = np.clip(x_norm * cos_r - y_norm * sin_r, 0.0, 1.0)
    # yn = x_norm * sin_r + y_norm * cos_r

    # if cst_weights is not None and not has_flap:
        # weights_18 = np.asarray(cst_weights, dtype=np.float32)
        # geo = analyze_xpoint_geometry(xpoint_clean)
        # rot_ang_deg = 0.0
        # scale_fac = 1.0
    # else:
        # cst_w = _SHARED_CST.fit_airfoil(xn, yn)
        # weights_18 = np.array(
            # cst_w["weights_lower"]
            # + cst_w["weights_upper"]
            # + [cst_w["leading_edge_weight"], cst_w["TE_thickness"]],
            # dtype=np.float32,
        # )
        # if not has_flap:
            # geo = analyze_xpoint_geometry(xpoint_clean)
        # else:
            # geo = analyze_xpoint_geometry(sanitize_coords(np.vstack((xn, yn))))

    # return {
        # "name": foil_name,
        # "cst_18": weights_18,
        # "geo": geo,
        # "rot_ang_deg": rot_ang_deg if has_flap else 0.0,
        # "scale_fac": scale_fac if has_flap else 1.0,
        # "x_le": float(x_le),
        # "y_le": float(y_le),
        # "panel_x_clean": panel_x_clean,
        # "panel_x": panel_x_active,
        # "panel_s": panel_s_active,
        # "panel_t": panel_t_active,
        # "xzhinge": xzhinge,
        # "has_flap": has_flap,
        # "flap_deflection_deg": flap_deflection_deg if flap_hinge_x is not None else 0.0,
        # "flap_hinge_x": flap_hinge_x,
    # }


def build_55d_features(
    cst_features: np.ndarray, alpha_deg: np.ndarray, Re: np.ndarray, mach: np.ndarray,
    ncrit: np.ndarray, xtr_up: np.ndarray, xtr_lo: np.ndarray, t_c: np.ndarray, x_t_c: np.ndarray,
    cam: np.ndarray, x_cam: np.ndarray, le_rad: np.ndarray, kt_l_squared_denom: bool = False,
) -> np.ndarray:
    a_rad   = np.radians(alpha_deg)
    Re_safe = np.maximum(Re, 1e4)
    re_log  = np.log10(Re_safe)

    flow_geo = np.column_stack([
        np.sin(2.0 * a_rad), np.cos(a_rad), 1.0 - np.cos(a_rad) ** 2,
        mach, re_log, ncrit, xtr_up, xtr_lo,
        t_c, x_t_c, cam, x_cam, le_rad,
    ])

    mach_sq = mach ** 2
    KT_b = np.sqrt(np.maximum(1.0 - mach_sq, 0.01))
    if kt_l_squared_denom:
        KT_l = mach_sq / ((1.0 + KT_b) ** 2)
    else:
        KT_l = mach_sq / (2.0 * (1.0 + KT_b))
    M2_tc, M2_cam = mach_sq * t_c, mach_sq * cam

    t_grad_aft = t_c / (1.0 - x_t_c + 1e-3)
    c_grad_aft = cam / (1.0 - x_cam + 1e-3)
    t_grad_fwd = t_c / (x_t_c + 1e-3)
    c_grad_fwd = cam / (x_cam + 1e-3)

    bluntness = np.log10(le_rad / (t_c ** 2 + 1e-4) + 1e-4)
    le_stall_trigger = np.abs(np.sin(a_rad)) / (np.sqrt(np.maximum(le_rad, 0.0)) + 2e-3)
    eff_camber = np.sin(a_rad) + (2.0 * cam)
    stratford_proxy = t_grad_aft * (Re_safe ** (-0.1667))

    turb_risk = (0.5 * re_log) / np.maximum(ncrit, 1.0)
    turb_len_up = 1.0 - xtr_up
    turb_len_lo = 1.0 - xtr_lo

    smart_features = np.column_stack([
        KT_b, KT_l, M2_tc, M2_cam,
        t_grad_fwd, t_grad_aft, c_grad_fwd, c_grad_aft, bluntness,
        stratford_proxy, le_stall_trigger, eff_camber,
        turb_risk, turb_len_up, turb_len_lo,
    ])

    pg_thick = t_c / KT_b
    pg_camber = cam / KT_b
    turb_friction = 0.455 / (re_log ** 2.58)
    lam_growth = 100.0 / np.sqrt(Re_safe)
    shock_risk = mach / np.maximum(1.0 - t_c - np.abs(cam), 0.15)
    moment_arm = cam * (x_cam - 0.25)
    cla_modifier = (1.0 + 0.77 * t_c) / KT_b
    swbli_risk = shock_risk * turb_len_up
    viscous_decambering = cam / re_log

    expert_features = np.column_stack([
        pg_thick, pg_camber, turb_friction, lam_growth,
        shock_risk, moment_arm, cla_modifier,
        swbli_risk, viscous_decambering,
    ])

    return np.hstack([cst_features, flow_geo, smart_features, expert_features]).astype(np.float32)


# ==============================================================================
# 2. PURE NUMPY NEURAL NETWORK ENGINE (UnifiedAeroMoE_NetNP)
# ==============================================================================
def _silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


def _softmax(x: np.ndarray) -> np.ndarray:
    xs = x - np.max(x, axis=-1, keepdims=True)
    ex = np.exp(xs)
    return ex / np.sum(ex, axis=-1, keepdims=True)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


def _layer_norm(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mean = np.mean(x, axis=-1, keepdims=True)
    var = np.var(x, axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps) * w + b


def _group_norm(x: np.ndarray, w: np.ndarray, b: np.ndarray, num_groups: int = 8, eps: float = 1e-5) -> np.ndarray:
    B, C, L = x.shape
    xg = x.reshape(B, num_groups, C // num_groups, L)
    mean = np.mean(xg, axis=(2, 3), keepdims=True)
    var = np.var(xg, axis=(2, 3), keepdims=True)
    xn = ((xg - mean) / np.sqrt(var + eps)).reshape(B, C, L)
    return xn * w[None, :, None] + b[None, :, None]


class UnifiedAeroMoE_NetNP:
    """
    Pure NumPy forward pass for UnifiedAeroMoE_Net (d_model = 128, 256, 512).
    Auto-detects both (c - 2) and (c - 4) spatial_proj .npz archives.
    """

    def __init__(
        self,
        weights_dict: Dict[str, np.ndarray],
        d_model: int = 512,
        num_experts: int = 4,
        num_moe_blocks: int = 3,
        conv_channels: int = 32,
        mask_slope: float = 14.0,
    ):
        self.w = {k: np.asarray(v, dtype=np.float32) for k, v in weights_dict.items()}
        self.d_model = d_model
        self.num_experts = num_experts
        self.num_moe_blocks = num_moe_blocks
        self.conv_channels = conv_channels
        self.mask_slope = mask_slope

        sp_rows = self.w["spatial_proj_weight"].shape[0]
        self.use_xtr_grid_mask = (sp_rows == (conv_channels - 4) * SEQ_LEN)

        self.xtr_m_u = 0.5
        self.xtr_s_u = 0.35
        self.xtr_m_l = 0.5
        self.xtr_s_l = 0.35

    def _coord_conv_block(self, x: np.ndarray, idx: int) -> np.ndarray:
        p = f"spatial_conv_{idx}"
        h = _group_norm(x, self.w[f"{p}_norm_weight"], self.w[f"{p}_norm_bias"])

        dw_w = self.w[f"{p}_dw_conv_weight"][:, 0, :]
        dw_b = self.w[f"{p}_dw_conv_bias"]
        hp = np.pad(h, ((0, 0), (0, 0), (2, 2)), mode="constant", constant_values=0.0)
        h = (
            hp[:, :, 0:-4] * dw_w[None, :, 0:1]
            + hp[:, :, 1:-3] * dw_w[None, :, 1:2]
            + hp[:, :, 2:-2] * dw_w[None, :, 2:3]
            + hp[:, :, 3:-1] * dw_w[None, :, 3:4]
            + hp[:, :, 4:]   * dw_w[None, :, 4:5]
            + dw_b[None, :, None]
        )

        w1 = self.w[f"{p}_pw_conv1_weight"][:, :, 0]
        b1 = self.w[f"{p}_pw_conv1_bias"][None, :, None]
        h = _silu(np.einsum("oi,bil->bol", w1, h) + b1)

        w2 = self.w[f"{p}_pw_conv2_weight"][:, :, 0]
        b2 = self.w[f"{p}_pw_conv2_bias"][None, :, None]
        return x + (np.einsum("oi,bil->bol", w2, h) + b2)

    def forward(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        x = np.asarray(x, dtype=np.float32)
        B = x.shape[0]

        h = _silu(x @ self.w["stem_0_weight"].T + self.w["stem_0_bias"])

        gate_probs_list = []
        for idx in range(self.num_moe_blocks):
            p = f"moe_blocks_{idx}"
            g1 = _silu(x @ self.w[f"{p}_gate_0_weight"].T + self.w[f"{p}_gate_0_bias"])
            gw = _softmax(g1 @ self.w[f"{p}_gate_2_weight"].T + self.w[f"{p}_gate_2_bias"])
            gate_probs_list.append(gw)

            hn = _layer_norm(h, self.w[f"{p}_norm_weight"], self.w[f"{p}_norm_bias"])
            u = _silu(hn @ self.w[f"{p}_fc1_weight"].T + self.w[f"{p}_fc1_bias"])
            u_gated = (
                u.reshape(B, self.num_experts, self.d_model) * gw[:, :, None]
            ).reshape(B, self.num_experts * self.d_model)
            h = h + (u_gated @ self.w[f"{p}_fc2_weight"].T + self.w[f"{p}_fc2_bias"])

        h = _layer_norm(h, self.w["trunk_norm_weight"], self.w["trunk_norm_bias"])

        sc_h = _silu(h @ self.w["scalar_head_0_weight"].T + self.w["scalar_head_0_bias"])
        sc_raw = sc_h @ self.w["scalar_head_2_weight"].T + self.w["scalar_head_2_bias"]
        pred_sca = sc_raw[:, :6]
        log_var_sca = np.clip(sc_raw[:, 6:], -6.0, 3.0)

        base_arr = h @ self.w["spatial_global_base_weight"].T + self.w["spatial_global_base_bias"]
        grid_base = np.broadcast_to(_COSINE_GRID_NP, (B, 2, SEQ_LEN)).copy()

        if self.use_xtr_grid_mask:
            xtr_up_phys = np.clip(pred_sca[:, 4] * self.xtr_s_u + self.xtr_m_u, 0.0, 1.0)[:, None, None]
            xtr_lo_phys = np.clip(pred_sca[:, 5] * self.xtr_s_l + self.xtr_m_l, 0.0, 1.0)[:, None, None]
            mask_up = _sigmoid((grid_base[:, 0:1, :] - xtr_up_phys) * self.mask_slope)
            mask_lo = _sigmoid((grid_base[:, 0:1, :] - xtr_lo_phys) * self.mask_slope)
            sp_feat = (h @ self.w["spatial_proj_weight"].T + self.w["spatial_proj_bias"]).reshape(
                B, self.conv_channels - 4, SEQ_LEN
            )
            sp_in = np.concatenate([sp_feat, grid_base, mask_up, mask_lo], axis=1)
        else:
            sp_feat = (h @ self.w["spatial_proj_weight"].T + self.w["spatial_proj_bias"]).reshape(
                B, self.conv_channels - 2, SEQ_LEN
            )
            sp_in = np.concatenate([sp_feat, grid_base], axis=1)

        c = self._coord_conv_block(sp_in, 0)
        c = self._coord_conv_block(c, 1)
        c = _silu(_group_norm(c, self.w["spatial_conv_2_weight"], self.w["spatial_conv_2_bias"]))

        w_out = self.w["spatial_conv_4_weight"]
        b_out = self.w["spatial_conv_4_bias"][None, :, None]
        cp = np.pad(c, ((0, 0), (0, 0), (1, 1)), mode="constant", constant_values=0.0)
        c_out = (
            np.einsum("oi,bil->bol", w_out[:, :, 0], cp[:, :, 0:-2])
            + np.einsum("oi,bil->bol", w_out[:, :, 1], cp[:, :, 1:-1])
            + np.einsum("oi,bil->bol", w_out[:, :, 2], cp[:, :, 2:])
            + b_out
        )
        pred_arr = base_arr + c_out.reshape(B, 6 * SEQ_LEN)

        return pred_sca, log_var_sca, pred_arr, np.stack(gate_probs_list, axis=1)


# ==============================================================================
# 3. SKIN FRICTION & FLAP HINGE MOMENT CALCULATORS
# ==============================================================================
def compute_local_cf_distribution(
    H: np.ndarray, Re_th: np.ndarray, Ue: np.ndarray, Mach: np.ndarray, x_c: np.ndarray, xtr: np.ndarray
) -> np.ndarray:
    M2 = (Mach[:, None] ** 2) * (Ue ** 2)
    Hk = np.maximum((H - 0.29 * M2) / (1.0 + 0.113 * M2), 1.05)
    Ret = np.maximum(Re_th, 20.0)

    num_lam = np.where(
        Hk < 5.5,
        0.0727 * ((5.5 - Hk) ** 3) / (Hk + 1.0) - 0.07,
        0.015 * ((1.0 - 1.0 / np.maximum(Hk - 4.5, 0.1)) ** 2) - 0.07,
    )
    cf_lam = num_lam / Ret

    Fc = np.sqrt(1.0 + 0.2 * M2)
    aa = -1.33 * Hk
    aa = np.where(aa < -17.0, -20.0 + 3.0 * np.exp((aa + 17.0) / 3.0), aa)
    bb = np.maximum(np.log(Ret / Fc), 3.0) / np.log(10.0)
    cc = -1.74 - 0.31 * Hk
    dd = np.tanh(4.0 - Hk / 0.875)
    cf0 = 0.3 * np.exp(aa) * (bb ** cc)
    cf_turb = (cf0 + 1.1e-4 * (dd - 1.0)) / Fc

    w_turb = 1.0 / (1.0 + np.exp(-40.0 * (x_c[None, :] - xtr[:, None])))
    cf_local = (1.0 - w_turb) * cf_lam + w_turb * cf_turb
    return cf_local * (Ue ** 2)


def compute_flap_hinge_moment(
    panel_x: np.ndarray, xzhinge: Optional[np.ndarray], cp_upper: np.ndarray, cp_lower: np.ndarray
) -> np.ndarray:
    n_batch = cp_upper.shape[0]
    if xzhinge is None:
        return np.zeros(n_batch, dtype=np.float32)

    N = panel_x.shape[1]
    le_idx = int(np.argmin(panel_x[0, :]))
    xh = float(xzhinge[0])

    x_pan_lo = panel_x[0, : le_idx + 1]
    x_pan_up = panel_x[0, le_idx + 1 :]

    cp_pan = np.zeros((n_batch, N), dtype=np.float64)
    for b in range(n_batch):
        cp_pan[b, : le_idx + 1] = np.interp(x_pan_lo, _XN_64, cp_lower[b])
        cp_pan[b, le_idx + 1 :] = np.interp(x_pan_up, _XN_64, cp_upper[b])

    ch_arr = np.zeros(n_batch, dtype=np.float32)
    for i0 in range(1, N):
        ip, i = i0 - 1, i0
        x1, x2 = panel_x[:, ip], panel_x[:, i]
        x_mid = 0.5 * (x1[0] + x2[0])
        if x_mid > xh:
            dxv = x2 - x1
            dh1 = x1 - xzhinge
            dh2 = x2 - xzhinge
            dh1nds = dxv[0] * dh1[0] + dxv[1] * dh1[1]
            dh2nds = dxv[0] * dh2[0] + dxv[1] * dh2[1]
            cp1, cp2 = cp_pan[:, ip], cp_pan[:, i]
            ch_arr += (cp1 * dh1nds / 3.0 + cp1 * dh2nds / 6.0 + cp2 * dh1nds / 6.0 + cp2 * dh2nds / 3.0).astype(np.float32)

    return ch_arr


# ==============================================================================
# 4. PURE-NUMPY AEROMOE_NET PREDICTOR ENGINE
# ==============================================================================
class AeroMoE_NetPredictor:
    """
    100% Pure-NumPy AeroMoE_Net Predictor (zero PyTorch dependency).
    Loads .npz archives directly from Models/.
    """

    def __init__(
        self,
        model_type: Union[int, str] = 512,
        models_dir: str = DEFAULT_MODELS_DIR,
        device: str = "cpu",
    ):
        self.models_dir = models_dir
        self.device = device
        self.model_type = validate_model_spec(model_type)

        scaler_path = os.path.join(self.models_dir, "AeroMoE_Net_unified_scalers.npz")
        if not os.path.exists(scaler_path):
            scaler_path = "AeroMoE_Net_unified_scalers.npz"
        if not os.path.exists(scaler_path):
            raise FileNotFoundError(f"Cannot locate 'AeroMoE_Net_unified_scalers.npz' in '{self.models_dir}'.")

        sc = np.load(scaler_path)
        self.X_mean     = sc["X_mean"].astype(np.float32)
        self.X_std      = sc["X_std"].astype(np.float32)
        self.Y_sca_mean = sc["Y_sca_mean"].astype(np.float32)
        self.Y_sca_std  = sc["Y_sca_std"].astype(np.float32)
        self.Y_arr_mean = sc["Y_arr_mean"].astype(np.float32).reshape(6, SEQ_LEN)
        self.Y_arr_std  = sc["Y_arr_std"].astype(np.float32).reshape(6, SEQ_LEN)

        self.models: List[Tuple[int, UnifiedAeroMoE_NetNP, float]] = []
        if self.model_type == "ensemble":
            for d_val, w_ens in [(512, 0.50), (256, 0.30), (128, 0.20)]:
                net = self._load_single_model(d_val)
                self.models.append((d_val, net, w_ens))
        else:
            d_val = int(self.model_type)
            net = self._load_single_model(d_val)
            self.models.append((d_val, net, 1.0))

    def _resolve_model_file(self, d_val: int) -> str:
        fname = f"export_AeroMoE_Net_master_{d_val}.npz"
        full_p = os.path.join(self.models_dir, fname)
        if os.path.exists(full_p):
            return full_p
        if os.path.exists(fname):
            return fname
        raise FileNotFoundError(
            f"Missing '{fname}' for d_model={d_val} in '{self.models_dir}'."
        )

    def _load_single_model(self, d_val: int) -> UnifiedAeroMoE_NetNP:
        fpath = self._resolve_model_file(d_val)
        raw_npz = np.load(fpath)
        w_dict = {k: raw_npz[k] for k in raw_npz.files}
        net = UnifiedAeroMoE_NetNP(w_dict, d_model=d_val)
        net.xtr_m_u = float(self.Y_sca_mean[4])
        net.xtr_s_u = float(self.Y_sca_std[4])
        net.xtr_m_l = float(self.Y_sca_mean[5])
        net.xtr_s_l = float(self.Y_sca_std[5])
        return net

    def predict_raw_55d(self, X_55d: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        X_norm = np.tanh(((X_55d - self.X_mean) / self.X_std) / 12.0) * 12.0

        B = len(X_55d)
        p_sca_acc = np.zeros((B, 6), dtype=np.float32)
        var_acc   = np.zeros((B, 6), dtype=np.float32)
        p_arr_acc = np.zeros((B, 6 * SEQ_LEN), dtype=np.float32)
        gate_acc  = np.zeros((B, 3, 4), dtype=np.float32)

        for _, net, w in self.models:
            p_s, lv_s, p_a, g_st = net.forward(X_norm)
            p_sca_acc += w * p_s
            var_acc   += w * np.exp(lv_s)
            p_arr_acc += w * p_a
            gate_acc  += w * g_st

        pred_sca_phys = p_sca_acc * self.Y_sca_std + self.Y_sca_mean
        std_sca_phys  = np.sqrt(var_acc) * self.Y_sca_std
        pred_arr_phys = (
            p_arr_acc.reshape(B, 6, SEQ_LEN) * self.Y_arr_std[None, :, :]
            + self.Y_arr_mean[None, :, :]
        )
        return pred_sca_phys, std_sca_phys, pred_arr_phys, gate_acc

    @staticmethod
    def _build_batch_55d(cst_18, alpha_vec, Re_val, Mach_val, Ncrit_val, xtr_u, xtr_l, geo):
        n = len(alpha_vec)
        return build_55d_features(
            np.tile(cst_18, (n, 1)),
            alpha_vec,
            np.full(n, Re_val, dtype=np.float32),
            np.full(n, Mach_val, dtype=np.float32),
            np.full(n, Ncrit_val, dtype=np.float32),
            np.full(n, xtr_u, dtype=np.float32),
            np.full(n, xtr_l, dtype=np.float32),
            np.full(n, geo["t_max"], dtype=np.float32),
            np.full(n, geo["x_t_max"], dtype=np.float32),
            np.full(n, geo["c_max"], dtype=np.float32),
            np.full(n, geo["x_c_max"], dtype=np.float32),
            np.full(n, geo["le_radius"], dtype=np.float32),
        )

    def solve(
        self,
        alpha: Union[float, List[float], np.ndarray] = 4.0,
        Re: float = 1.0e6,
        Mach: float = 0.15,
        Ncrit: float = 9.0,
        xtr_up: float = 1.0,
        xtr_lo: float = 1.0,
        coords: Optional[np.ndarray] = None,
        coord_file: Optional[str] = None,
        naca: Optional[str] = None,
        cst_weights: Optional[Union[list, np.ndarray]] = None,
        flap_hinge_x: Optional[float] = None,
        flap_deflection_deg: float = 0.0,
        flap_hinge_z: Optional[float] = None,
        flap_blend_zone: float = 0.02,
        enforce_symmetry: bool = True,
        include_360_deg_effects: bool = False,
        include_transonic_wave_drag: bool = True,
    ) -> dict:
        t0 = time.perf_counter()
        alpha_raw, Re, Mach, Ncrit, xtr_up, xtr_lo = validate_flow_conditions(
            alpha, Re, Mach, Ncrit, xtr_up, xtr_lo
        )
        dna = extract_airfoil_dna(
            coords=coords,
            coord_file=coord_file,
            naca=naca,
            cst_weights=cst_weights,
            flap_hinge_x=flap_hinge_x,
            flap_deflection_deg=flap_deflection_deg,
            flap_hinge_z=flap_hinge_z,
            flap_blend_zone=flap_blend_zone,
        )

        alpha_vec = ((alpha_raw + 180.0) % 360.0) - 180.0
        n_pts = len(alpha_vec)

        eff_alpha = alpha_vec + dna["rot_ang_deg"]
        core_alpha = np.clip(eff_alpha, -25.0, 25.0)
        Re_eff = float(Re) / max(dna["scale_fac"], 1e-6)
        Mach_core = min(float(Mach), 0.70)

        cst_orig = dna["cst_18"].copy()
        geo = dna["geo"]

        X_pos = self._build_batch_55d(
            cst_orig, core_alpha, Re_eff, Mach_core, Ncrit, xtr_up, xtr_lo, geo
        )

        if enforce_symmetry and abs(geo["c_max"]) < 0.004:
            cst_flip = np.empty_like(cst_orig)
            cst_flip[:8]   = -cst_orig[8:16]
            cst_flip[8:16] = -cst_orig[:8]
            cst_flip[16]   = -cst_orig[16]
            cst_flip[17]   =  cst_orig[17]

            geo_flip = dict(geo)
            geo_flip["c_max"] = -geo["c_max"]

            X_neg = self._build_batch_55d(
                cst_flip, -core_alpha, Re_eff, Mach_core, Ncrit, xtr_lo, xtr_up, geo_flip
            )

            X_both = np.vstack([X_pos, X_neg])
            sca_both, std_both, arr_both, gate_both = self.predict_raw_55d(X_both)

            sca_pos, sca_neg = sca_both[:n_pts], sca_both[n_pts:]
            std_pos, std_neg = std_both[:n_pts], std_both[n_pts:]
            arr_pos, arr_neg = arr_both[:n_pts], arr_both[n_pts:]

            sca_unflip = sca_neg.copy()
            sca_unflip[:, 0] = -sca_neg[:, 0]
            sca_unflip[:, 1] = -sca_neg[:, 1]
            sca_unflip[:, 2] =  sca_neg[:, 2]
            sca_unflip[:, 3] = -sca_neg[:, 3]
            sca_unflip[:, 4] =  sca_neg[:, 5]
            sca_unflip[:, 5] =  sca_neg[:, 4]

            arr_unflip = arr_neg.copy()
            arr_unflip[:, 0:2, :] =  arr_neg[:, 3:5, :]
            arr_unflip[:, 3:5, :] =  arr_neg[:, 0:2, :]
            arr_unflip[:, 2, :]   = -arr_neg[:, 5, :]
            arr_unflip[:, 5, :]   = -arr_neg[:, 2, :]

            w_pos = float(0.5 * (1.0 + np.tanh(float(geo["c_max"]) / 0.0012)))
            w_neg = 1.0 - w_pos

            pred_sca   = w_pos * sca_pos + w_neg * sca_unflip
            std_sca    = w_pos * std_pos + w_neg * std_neg
            pred_arr   = w_pos * arr_pos + w_neg * arr_unflip
            gate_probs = w_pos * gate_both[:n_pts] + w_neg * gate_both[n_pts:]
        else:
            pred_sca, std_sca, pred_arr, gate_probs = self.predict_raw_55d(X_pos)

        Cl     = pred_sca[:, 1].copy()
        log_Cd = pred_sca[:, 2].copy()
        Cd     = (10.0 ** np.clip(log_Cd, -4.5, 0.5)).astype(np.float32)
        Cm     = pred_sca[:, 3].copy()
        Xtr_u  = np.clip(pred_sca[:, 4], 0.0, float(xtr_up))
        Xtr_l  = np.clip(pred_sca[:, 5], 0.0, float(xtr_lo))

        # Pure 64-node neural network predictions (zero inference smoothing or TE overrides)
        log_reth_up = pred_arr[:, 3, :]
        H_upper     = np.clip(pred_arr[:, 4, :], 1.02, 180.0)
        ue_upper    = np.abs(pred_arr[:, 5, :])

        log_reth_lo = pred_arr[:, 0, :]
        H_lower     = np.clip(pred_arr[:, 1, :], 1.02, 180.0)
        ue_lower    = np.abs(pred_arr[:, 2, :])

        z_core = (X_pos[:, :24] - self.X_mean[:24]) / self.X_std[:24]
        z_excess   = np.maximum(0.0, np.mean(z_core ** 2, axis=1) - 1.2)
        alpha_ood  = np.maximum(0.0, (np.abs(eff_alpha) - 22.0) / 5.0) ** 2
        re_ood     = np.maximum(0.0, (np.abs(np.log10(max(Re_eff, 1.0)) - 5.8) - 1.8) / 0.8) ** 2
        unc_excess = np.maximum(0.0, (std_sca[:, 1] - 0.025) / 0.04) ** 2

        te_idx = -4
        re_log_val = np.log10(max(Re_eff, 1e4))
        log_ue_u_te = np.log10(np.clip(ue_upper[:, te_idx], 0.5, 2.5))
        log_ue_l_te = np.log10(np.clip(ue_lower[:, te_idx], 0.5, 2.5))
        log_cd_u = 0.30103 + np.clip(log_reth_up[:, te_idx], 0, 6.5) - re_log_val + 0.5 * (np.clip(H_upper[:, te_idx], 1.05, 6.0) + 3.0) * log_ue_u_te
        log_cd_l = 0.30103 + np.clip(log_reth_lo[:, te_idx], 0, 6.5) - re_log_val + 0.5 * (np.clip(H_lower[:, te_idx], 1.05, 6.0) + 3.0) * log_ue_l_te
        log_cd_sy = np.log10(10.0 ** log_cd_u + 10.0 ** log_cd_l)
        sy_excess = np.maximum(0.0, np.abs(log_Cd - log_cd_sy) - 0.04) / 0.15

        conf_logit = 4.2 - 0.45 * z_excess - 0.40 * unc_excess - 0.60 * sy_excess - 2.2 * alpha_ood - 1.5 * re_ood
        analysis_confidence = 1.0 / (1.0 + np.exp(-np.clip(conf_logit, -15.0, 15.0)))

        u_peak_m = np.maximum(np.max(ue_upper[:, 4:60], axis=1), np.max(ue_lower[:, 4:60], axis=1))
        cp_m_min = 1.0 - u_peak_m ** 2
        beta_core = np.sqrt(max(1.0 - Mach_core ** 2, 0.04))
        kt_lam_core = (Mach_core ** 2) / (2.0 * (1.0 + beta_core))
        cp0_min = np.minimum((cp_m_min * beta_core) / np.maximum(1.0 - kt_lam_core * cp_m_min, 0.25), -0.05)

        mach_crit  = (1.011571 - cp0_min + 0.658243 * ((-cp0_min) ** 0.672479)) ** (-0.550468)
        delta_m_dd = (0.1 / 80.0) ** (1.0 / 3.0)
        mach_dd    = mach_crit + delta_m_dd

        if include_transonic_wave_drag and Mach > 0.0:
            t_c = geo["t_max"]
            m_val = float(Mach)
            if m_val > Mach_core:
                beta_m = np.sqrt(max(1.0 - m_val ** 2, 0.08))
                pg_ratio = float(beta_core / beta_m)
                Cl = Cl * pg_ratio
                Cm = Cm * pg_ratio

            cd_at_mdd = 20.0 * (delta_m_dd ** 4)
            cd_wave = np.where(
                m_val < mach_crit,
                0.0,
                np.where(
                    m_val < mach_dd,
                    20.0 * ((m_val - mach_crit) ** 4),
                    cd_at_mdd + 0.10 * (m_val - mach_dd) + 1.8 * t_c * ((m_val - mach_dd) ** 2),
                ),
            )
            Cd = Cd + cd_wave.astype(np.float32)

        if include_360_deg_effects or np.any(np.abs(eff_alpha) > 22.0):
            a_rad = np.radians(eff_alpha)
            cl_sep = 1.98 * np.sin(a_rad) * np.cos(a_rad) + 0.3 * geo["c_max"] * (np.cos(a_rad) ** 2)
            cd_90  = 1.98 - 0.3 * geo["t_max"]
            cd_sep = 0.015 + cd_90 * (np.sin(a_rad) ** 2)
            cm_sep = -0.25 * (1.0 + 0.2 * np.abs(np.sin(a_rad))) * np.sin(a_rad)

            stall_excess = np.maximum(np.abs(eff_alpha) - 21.5, 0.0)
            w_sep = np.tanh((stall_excess / 6.0) ** 2).astype(np.float32)

            Cl = (1.0 - w_sep) * Cl + w_sep * cl_sep.astype(np.float32)
            Cd = np.exp((1.0 - w_sep) * np.log(np.maximum(Cd, 1e-5)) + w_sep * np.log(np.maximum(cd_sep, 1e-4))).astype(np.float32)
            Cm = (1.0 - w_sep) * Cm + w_sep * cm_sep.astype(np.float32)
        
        if dna["has_flap"] or abs(dna["rot_ang_deg"]) > 0.05:
        #if dna["has_flap"]:
            rot_rad = np.radians(dna["rot_ang_deg"])
            scale_f = dna["scale_fac"]
            x_trans_qc = -dna["x_le"] + 0.25 * (1.0 / scale_f * np.cos(rot_rad)) - 0.25
            y_trans_qc = -dna["y_le"] + 0.25 * (1.0 / scale_f * np.sin(-rot_rad))
            Cm = Cm - Cl * x_trans_qc + Cd * y_trans_qc

        Y0_eff = Cl / np.sqrt(Cd ** 2 + 0.005 ** 2)
        L_D    = Cl / np.maximum(Cd, 1e-6)

        Cl_std  = std_sca[:, 1]
        Cd_std  = Cd * np.log(10.0) * std_sca[:, 2]
        Cm_std  = std_sca[:, 3]
        Xtu_std = std_sca[:, 4]
        Xtl_std = std_sca[:, 5]

        Re_arr   = np.full(n_pts, Re_eff, dtype=np.float32)
        Mach_arr = np.full(n_pts, float(Mach), dtype=np.float32)

        Re_th_upper = np.maximum(10.0 ** np.clip(log_reth_up, 0.0, 6.5) - 0.1, 1.0)
        Re_th_lower = np.maximum(10.0 ** np.clip(log_reth_lo, 0.0, 6.5) - 0.1, 1.0)

        theta_upper = Re_th_upper / (Re_arr[:, None] * np.maximum(ue_upper, 0.05))
        theta_lower = Re_th_lower / (Re_arr[:, None] * np.maximum(ue_lower, 0.05))

        dstar_upper = H_upper * theta_upper
        dstar_lower = H_lower * theta_lower

        cp_inc_up = 1.0 - ue_upper ** 2
        cp_inc_lo = 1.0 - ue_lower ** 2
        kt_beta = np.sqrt(max(1.0 - float(Mach) ** 2, 0.04))
        kt_lam  = (float(Mach) ** 2) / (2.0 * (1.0 + kt_beta))
        cp_upper = cp_inc_up / np.maximum(kt_beta + kt_lam * cp_inc_up, 0.15)
        cp_lower = cp_inc_lo / np.maximum(kt_beta + kt_lam * cp_inc_lo, 0.15)

        if Mach > 0.05:
            gam = 1.4
            gmi = gam - 1.0
            cp_sonic = float(
                (2.0 / (gam * Mach ** 2))
                * (((1.0 + 0.5 * gmi * Mach ** 2) / (1.0 + 0.5 * gmi)) ** (gam / gmi) - 1.0)
            )
        else:
            cp_sonic = None

        cf_upper = compute_local_cf_distribution(H_upper, Re_th_upper, ue_upper, Mach_arr, _XN_64, Xtr_u)
        cf_lower = compute_local_cf_distribution(H_lower, Re_th_lower, ue_lower, Mach_arr, _XN_64, Xtr_l)
        cos_a = np.cos(np.radians(alpha_vec))
        Cdf = np.clip(((np.maximum(cf_upper, 0.0) + np.maximum(cf_lower, 0.0)) @ _TRAPZ_W) * cos_a, 0.0, Cd * 0.98)
        Cdp = Cd - Cdf

        Ch = compute_flap_hinge_moment(dna["panel_x"], dna["xzhinge"], cp_upper, cp_lower)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        return {
            "airfoil_name": dna["name"],
            "model_type": self.model_type.upper(),
            "elapsed_ms": elapsed_ms,
            "Re": float(Re),
            "Mach": float(Mach),
            "Ncrit": float(Ncrit),
            "xtr_trip_up": float(xtr_up),
            "xtr_trip_lo": float(xtr_lo),
            "dna": dna,
            "alpha": alpha_raw,
            "analysis_confidence": analysis_confidence.astype(np.float32),
            "mach_crit": mach_crit.astype(np.float32),
            "mach_dd": mach_dd.astype(np.float32),
            "Cpmin_0": cp0_min.astype(np.float32),
            "Cpmin": np.minimum(np.min(cp_upper, axis=1), np.min(cp_lower, axis=1)),
            "Cl": Cl,
            "Cl_std": Cl_std,
            "Cd": Cd,
            "Cd_counts": Cd * 1e4,
            "Cd_std": Cd_std,
            "Cdf": Cdf,
            "Cdp": Cdp,
            "Cm": Cm,
            "Cm_std": Cm_std,
            "Ch": Ch,
            "L_D": L_D,
            "Y0_eff": Y0_eff,
            "Xtr_up": Xtr_u,
            "Xtr_up_std": Xtu_std,
            "Xtr_lo": Xtr_l,
            "Xtr_lo_std": Xtl_std,
            "x_c": _XN_64,
            "ue_upper": ue_upper,
            "ue_lower": ue_lower,
            "cp_upper": cp_upper,
            "cp_lower": cp_lower,
            "cp_sonic": cp_sonic,
            "theta_upper": theta_upper,
            "theta_lower": theta_lower,
            "dstar_upper": dstar_upper,
            "dstar_lower": dstar_lower,
            "H_upper": H_upper,
            "H_lower": H_lower,
            "Re_theta_upper": Re_th_upper,
            "Re_theta_lower": Re_th_lower,
            "cf_upper": cf_upper,
            "cf_lower": cf_lower,
            "gate_probs": gate_probs,
            "raw_pred_sca": pred_sca,
            "raw_pred_arr": pred_arr,
        }

    solve_super = solve


# ==============================================================================
# 5. REPORTING, EXPORT & MULTI-PANEL VISUALIZATION
# ==============================================================================
def print_solution_report(res: dict) -> None:
    dna = res["dna"]
    geo = dna["geo"]
    n_pts = len(res["alpha"])

    print("\n" + "=" * 96)
    print(f" AEROMOE_NET DEEP AERODYNAMIC SOLVER | MODEL: d_model={res['model_type']} | {res['elapsed_ms']:.2f} ms")
    print("=" * 96)
    print(f"  Airfoil Geometry : {res['airfoil_name']}")
    print(f"  Max Thickness    : {geo['t_max']*100:.2f}% c @ x/c = {geo['x_t_max']:.3f}   | LE Radius: {geo['le_radius']:.5f} c")
    print(f"  Max Camber       : {geo['c_max']*100:.2f}% c @ x/c = {geo['x_c_max']:.3f}   | CST[0]   : {dna['cst_18'][0]:+.5f}")
    if dna["has_flap"]:
        xh, zh = dna["xzhinge"]
        print(f"  Flap Kinematics  : ACTIVE -> Hinge (x/c={xh:.3f}, z/c={zh:+.4f}) | Deflection = {dna['flap_deflection_deg']:+.2f} deg")
    print(f"  Flow Conditions  : Re = {res['Re']:.2e} | Mach = {res['Mach']:.3f} | Ncrit = {res['Ncrit']:.1f} | Trip (U/L) = ({res['xtr_trip_up']:.2f}, {res['xtr_trip_lo']:.2f})")
    print("-" * 96)

    if n_pts == 1:
        i = 0
        print(f"  Angle of Attack (alpha) : {res['alpha'][i]:+8.3f} deg")
        print(f"  Lift Coefficient (Cl)   : {res['Cl'][i]:+8.4f}  (+/- {res['Cl_std'][i]:.4f})")
        print(f"  Drag Coefficient (Cd)   : {res['Cd'][i]:8.5f}  ({res['Cd_counts'][i]:6.1f} counts | +/- {res['Cd_std'][i]:.5f})")
        print(f"    ├─ Pressure Drag (Cdp): {res['Cdp'][i]:8.5f}  ({res['Cdp'][i]/res['Cd'][i]*100:5.1f}%)")
        print(f"    └─ Friction Drag (Cdf): {res['Cdf'][i]:8.5f}  ({res['Cdf'][i]/res['Cd'][i]*100:5.1f}%)")
        print(f"  Pitching Moment (Cm)    : {res['Cm'][i]:+8.4f}  (+/- {res['Cm_std'][i]:.4f})")
        if dna["has_flap"] or dna["xzhinge"] is not None:
            print(f"  Flap Hinge Moment (Ch)  : {res['Ch'][i]:+8.5f}")
        print(f"  Lift-to-Drag (L/D)      : {res['L_D'][i]:+8.2f}  (Reg. Efficiency Y0 = {res['Y0_eff'][i]:+.2f})")
        print(f"  Transition Upper (Xtr_U): {res['Xtr_up'][i]:8.4f} x/c  | Lower (Xtr_L): {res['Xtr_lo'][i]:8.4f} x/c")
        print(f"  Critical Mach (M_crit)  : {res['mach_crit'][i]:8.3f}      | M_dd         : {res['mach_dd'][i]:8.3f} | Confidence: {res['analysis_confidence'][i]*100:5.1f}%")
    else:
        hdr = f"{'Alpha':>7} | {'Cl':>8} | {'Cd':>8} | {'Counts':>6} | {'Cdp':>7} | {'Cdf':>7} | {'Cm':>8} | {'L/D':>7} | {'Xtr_U':>6} | {'Xtr_L':>6}"
        if dna["has_flap"] or dna["xzhinge"] is not None:
            hdr += f" | {'Ch_Flap':>8}"
        print(hdr)
        print("-" * len(hdr))
        for i in range(n_pts):
            row = (
                f"{res['alpha'][i]:7.2f} | {res['Cl'][i]:8.4f} | {res['Cd'][i]:8.5f} | "
                f"{res['Cd_counts'][i]:6.1f} | {res['Cdp'][i]:7.5f} | {res['Cdf'][i]:7.5f} | "
                f"{res['Cm'][i]:8.4f} | {res['L_D'][i]:7.2f} | {res['Xtr_up'][i]:6.3f} | {res['Xtr_lo'][i]:6.3f}"
            )
            if dna["has_flap"] or dna["xzhinge"] is not None:
                row += f" | {res['Ch'][i]:8.5f}"
            print(row)
    print("=" * 96)


def export_solution(res: dict, filepath: str) -> None:
    ext = os.path.splitext(filepath)[1].lower()
    n_pts = len(res["alpha"])

    if ext == ".json":
        payload = {
            "airfoil": res["airfoil_name"],
            "model": f"d_model={res['model_type']}",
            "Re": res["Re"],
            "Mach": res["Mach"],
            "Ncrit": res["Ncrit"],
            "alpha": res["alpha"].tolist(),
            "Cl": res["Cl"].tolist(),
            "Cd": res["Cd"].tolist(),
            "Cm": res["Cm"].tolist(),
            "Ch": res["Ch"].tolist(),
            "L_D": res["L_D"].tolist(),
            "Xtr_up": res["Xtr_up"].tolist(),
            "Xtr_lo": res["Xtr_lo"].tolist(),
        }
        with open(filepath, "w") as f:
            json.dump(payload, f, indent=2)
    else:
        with open(filepath, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([f"# AeroMoE_Net Deep Solver Export | {res['airfoil_name']} | Re={res['Re']:.2e} | Mach={res['Mach']:.3f}"])
            if n_pts == 1:
                writer.writerow(["x_c", "Cp_up", "Cp_lo", "Ue_up", "Ue_lo", "Theta_up", "Theta_lo", "Dstar_up", "Dstar_lo", "H_up", "H_lo", "Cf_up", "Cf_lo"])
                for k in range(SEQ_LEN):
                    writer.writerow([
                        f"{res['x_c'][k]:.6f}",
                        f"{res['cp_upper'][0, k]:.6f}", f"{res['cp_lower'][0, k]:.6f}",
                        f"{res['ue_upper'][0, k]:.6f}", f"{res['ue_lower'][0, k]:.6f}",
                        f"{res['theta_upper'][0, k]:.6e}", f"{res['theta_lower'][0, k]:.6e}",
                        f"{res['dstar_upper'][0, k]:.6e}", f"{res['dstar_lower'][0, k]:.6e}",
                        f"{res['H_upper'][0, k]:.4f}", f"{res['H_lower'][0, k]:.4f}",
                        f"{res['cf_upper'][0, k]:.6e}", f"{res['cf_lower'][0, k]:.6e}",
                    ])
            else:
                writer.writerow(["alpha", "Cl", "Cd", "Cd_counts", "Cdp", "Cdf", "Cm", "Ch", "L_D", "Xtr_up", "Xtr_lo"])
                for i in range(n_pts):
                    writer.writerow([
                        f"{res['alpha'][i]:.3f}", f"{res['Cl'][i]:.5f}", f"{res['Cd'][i]:.6f}",
                        f"{res['Cd_counts'][i]:.2f}", f"{res['Cdp'][i]:.6f}", f"{res['Cdf'][i]:.6f}",
                        f"{res['Cm'][i]:.5f}", f"{res['Ch'][i]:.6f}", f"{res['L_D'][i]:.3f}",
                        f"{res['Xtr_up'][i]:.4f}", f"{res['Xtr_lo'][i]:.4f}",
                    ])
    print(f"[*] Exported solution data -> {os.path.abspath(filepath)}")


def plot_solution(res: dict, idx: Optional[int] = 0, save_path: Optional[str] = None, show: bool = True) -> None:
    if len(res["alpha"]) > 1 and idx is None:
        plot_polar_dashboard(res, save_path=save_path, show=show)
    else:
        plot_single_point_dashboard(res, idx=(0 if idx is None else idx), save_path=save_path, show=show)


def plot_single_point_dashboard(res: dict, idx: int = 0, save_path: Optional[str] = None, show: bool = True) -> None:
    dna = res["dna"]
    xc = res["x_c"]
    a_val = res["alpha"][idx]

    fig = plt.figure(figsize=(16, 10), dpi=120)
    gs = gridspec.GridSpec(3, 2, height_ratios=[1.35, 1.0, 1.0], hspace=0.35, wspace=0.22)

    title_str = (
        f"AeroMoE_Net Deep Solver (d_model={res['model_type']}) — {res['airfoil_name']}\n"
        f"$\\alpha = {a_val:.2f}^\\circ$ | $Re = {res['Re']:.2e}$ | $M = {res['Mach']:.3f}$ | "
        f"$C_l = {res['Cl'][idx]:.4f}$ | $C_d = {res['Cd'][idx]:.5f}$ ({res['Cd_counts'][idx]:.1f} cnt) | "
        f"$C_m = {res['Cm'][idx]:.4f}$ | $L/D = {res['L_D'][idx]:.1f}$"
    )
    if dna["has_flap"]:
        title_str += f" | $C_h = {res['Ch'][idx]:+.4f}$"
    fig.suptitle(title_str, fontsize=12.5, fontweight="bold", y=0.98)

    ax_cp = fig.add_subplot(gs[0, 0])
    cp_u, cp_l = res["cp_upper"][idx], res["cp_lower"][idx]
    ax_cp.plot(xc, cp_u, "b-o", markersize=3, lw=1.8, label="Upper Surface ($C_{p,u}$)")
    ax_cp.plot(xc, cp_l, "r-s", markersize=3, lw=1.8, label="Lower Surface ($C_{p,l}$)")
    ax_cp.fill_between(xc, cp_u, cp_l, color="dodgerblue", alpha=0.10)

    xtu, xtl = res["Xtr_up"][idx], res["Xtr_lo"][idx]
    ax_cp.plot(xtu, np.interp(xtu, xc, cp_u), "k*", markersize=10, label=f"$X_{{tr,u}} = {xtu:.3f}$")
    ax_cp.plot(xtl, np.interp(xtl, xc, cp_l), "g*", markersize=10, label=f"$X_{{tr,l}} = {xtl:.3f}$")
    if res["cp_sonic"] is not None and res["cp_sonic"] > min(cp_u.min(), cp_l.min()) - 0.5:
        ax_cp.axhline(res["cp_sonic"], color="purple", ls="--", lw=1.2, label=f"Sonic $C_p = {res['cp_sonic']:.2f}$")
    if dna["has_flap"]:
        ax_cp.axvline(dna["flap_hinge_x"], color="darkorange", ls=":", lw=1.4, label=f"Hinge $x_h/c={dna['flap_hinge_x']:.2f}$")

    ax_cp.invert_yaxis()
    ax_cp.set_title("Compressible Surface Pressure Coefficient $C_p(x/c)$", fontsize=11, fontweight="bold")
    ax_cp.set_xlabel("$x / c$"); ax_cp.set_ylabel("$C_p$")
    ax_cp.grid(True, alpha=0.3); ax_cp.legend(loc="best", fontsize=8.5, ncol=2)

    ax_geo = fig.add_subplot(gs[0, 1])
    px = dna["panel_x"]
    if dna["has_flap"]:
        px_clean = dna["panel_x_clean"]
        ax_geo.plot(px_clean[0, :], px_clean[1, :], color="gray", ls="--", lw=1.1, label="Clean Baseline")
        xh, zh = dna["xzhinge"]
        ax_geo.plot(xh, zh, "ko", markersize=6, label=f"Flap Hinge ({dna['flap_deflection_deg']:+.1f}°)")

    ax_geo.plot(px[0, :], px[1, :], "k-", lw=2.0, label="Airfoil Surface")
    ax_geo.fill(px[0, :], px[1, :], color="lightgray", alpha=0.45)

    le_i = int(np.argmin(px[0, :]))
    xu_p, zu_p = px[0, le_i:], px[1, le_i:]
    xl_p, zl_p = px[0, : le_i + 1][::-1], px[1, : le_i + 1][::-1]
    ds_u_p = np.interp(xu_p, xc, res["dstar_upper"][idx])
    ds_l_p = np.interp(xl_p, xc, res["dstar_lower"][idx])
    vis_scale = 5.0
    ax_geo.plot(xu_p, zu_p + vis_scale * ds_u_p, "b--", lw=1.4, label=f"Upper $\\delta^* \\times {vis_scale:.0f}$")
    ax_geo.plot(xl_p, zl_p - vis_scale * ds_l_p, "r--", lw=1.4, label=f"Lower $\\delta^* \\times {vis_scale:.0f}$")
    ax_geo.set_aspect("equal", adjustable="datalim")
    ax_geo.set_title("Airfoil Profile, Flap Kinematics & Boundary-Layer $\\delta^*$ Envelope", fontsize=11, fontweight="bold")
    ax_geo.set_xlabel("$x / c$"); ax_geo.set_ylabel("$z / c$")
    ax_geo.grid(True, alpha=0.3); ax_geo.legend(loc="best", fontsize=8.5, ncol=2)

    ax_h = fig.add_subplot(gs[1, 0])
    ax_h.plot(xc, res["H_upper"][idx], "b-", lw=1.8, label="Upper $H_u(x/c)$")
    ax_h.plot(xc, res["H_lower"][idx], "r-", lw=1.8, label="Lower $H_l(x/c)$")
    ax_h.axhline(3.5, color="crimson", ls="--", lw=1.2, label="Separation Threshold ($H = 3.5$)")
    ax_h.set_ylim(1.0, min(max(res["H_upper"][idx].max(), res["H_lower"][idx].max()) * 1.15, 12.0))
    ax_h.set_title("Boundary-Layer Shape Parameter $H(x/c) = \\delta^* / \\theta$", fontsize=11, fontweight="bold")
    ax_h.set_xlabel("$x / c$"); ax_h.set_ylabel("$H$")
    ax_h.grid(True, alpha=0.3); ax_h.legend(loc="best", fontsize=8.5)

    ax_th = fig.add_subplot(gs[1, 1])
    ax_th.plot(xc, res["theta_upper"][idx] * 100.0, "b-", lw=1.8, label="Upper $\\theta_u$ (% c)")
    ax_th.plot(xc, res["theta_lower"][idx] * 100.0, "r-", lw=1.8, label="Lower $\\theta_l$ (% c)")
    ax_th.plot(xc, res["dstar_upper"][idx] * 100.0, "b--", lw=1.4, label="Upper $\\delta^*_u$ (% c)")
    ax_th.plot(xc, res["dstar_lower"][idx] * 100.0, "r--", lw=1.4, label="Lower $\\delta^*_l$ (% c)")
    ax_th.set_title("Boundary-Layer Momentum ($\\theta$) & Displacement ($\\delta^*$) Thickness", fontsize=11, fontweight="bold")
    ax_th.set_xlabel("$x / c$"); ax_th.set_ylabel("Thickness (% Chord)")
    ax_th.grid(True, alpha=0.3); ax_th.legend(loc="best", fontsize=8.5, ncol=2)

    ax_cf = fig.add_subplot(gs[2, 0])
    ax_cf.plot(xc, res["cf_upper"][idx] * 1e3, "b-", lw=1.8, label="Upper $C_{f,u} \\times 10^3$")
    ax_cf.plot(xc, res["cf_lower"][idx] * 1e3, "r-", lw=1.8, label="Lower $C_{f,l} \\times 10^3$")
    ax_cf.axhline(0.0, color="k", ls="--", lw=1.0)
    ax_cf.set_title("Local Skin Friction Coefficient $C_f(x/c) \\times 10^3$", fontsize=11, fontweight="bold")
    ax_cf.set_xlabel("$x / c$"); ax_cf.set_ylabel("$C_f \\times 10^3$")
    ax_cf.grid(True, alpha=0.3); ax_cf.legend(loc="best", fontsize=8.5)

    ax_moe = fig.add_subplot(gs[2, 1])
    g_mat = res["gate_probs"][idx]
    x_exp = np.arange(4)
    width = 0.25
    ax_moe.bar(x_exp - width, g_mat[0] * 100.0, width, label="MoE Block 1", color="#1f77b4")
    ax_moe.bar(x_exp,         g_mat[1] * 100.0, width, label="MoE Block 2", color="#ff7f0e")
    ax_moe.bar(x_exp + width, g_mat[2] * 100.0, width, label="MoE Block 3", color="#2ca02c")
    ax_moe.axhline(25.0, color="gray", ls="--", lw=1.0, label="Uniform (25%)")
    ax_moe.set_xticks(x_exp); ax_moe.set_xticklabels(["Expert 1", "Expert 2", "Expert 3", "Expert 4"])
    ax_moe.set_ylim(0, 100)
    ax_moe.set_title("Physics-Gated MoE Expert Routing Utilization (%)", fontsize=11, fontweight="bold")
    ax_moe.set_ylabel("Gate Weight (%)")
    ax_moe.grid(True, axis="y", alpha=0.3); ax_moe.legend(loc="best", fontsize=8.5, ncol=2)

    if save_path:
        plt.savefig(save_path, bbox_inches="tight", dpi=150)
        print(f"[*] Saved Single-Point Aerodynamic Dashboard -> {os.path.abspath(save_path)}")
    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_polar_dashboard(res: dict, save_path: Optional[str] = None, show: bool = True) -> None:
    alphas = res["alpha"]
    dna = res["dna"]

    fig = plt.figure(figsize=(16, 10), dpi=120)
    gs = gridspec.GridSpec(2, 3, hspace=0.30, wspace=0.25)

    fig.suptitle(
        f"AeroMoE_Net Polar Sweep Dashboard (d_model={res['model_type']}) — {res['airfoil_name']}\n"
        f"$Re = {res['Re']:.2e}$ | $Mach = {res['Mach']:.3f}$ | $N_{{crit}} = {res['Ncrit']:.1f}$ | "
        f"Max $L/D = {res['L_D'].max():.1f}$ @ $\\alpha = {alphas[np.argmax(res['L_D'])]:.2f}^\\circ$",
        fontsize=13, fontweight="bold", y=0.98,
    )

    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(alphas, res["Cl"], "b-o", markersize=4, lw=2.0, label="$C_l$")
    ax1.fill_between(alphas, res["Cl"] - res["Cl_std"], res["Cl"] + res["Cl_std"], color="blue", alpha=0.18, label="$\\pm 1\\sigma$ Epistemic")
    ax1.axhline(0, color="k", lw=0.8, alpha=0.5); ax1.axvline(0, color="k", lw=0.8, alpha=0.5)
    ax1.set_title("Lift Curve $C_l(\\alpha)$", fontweight="bold")
    ax1.set_xlabel("$\\alpha$ (deg)"); ax1.set_ylabel("$C_l$")
    ax1.grid(True, alpha=0.3); ax1.legend(loc="best", fontsize=8.5)

    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(res["Cd_counts"], res["Cl"], "r-o", markersize=4, lw=2.0, label="Total $C_d$")
    ax2.plot(res["Cdf"] * 1e4, res["Cl"], "g--", lw=1.4, label="Skin Friction $C_{df}$")
    ax2.plot(res["Cdp"] * 1e4, res["Cl"], "m:", lw=1.4, label="Pressure $C_{dp}$")
    ax2.set_title("Drag Polar $C_l$ vs. $C_d$ (Counts)", fontweight="bold")
    ax2.set_xlabel("$C_d$ (Drag Counts, $10^{-4}$)"); ax2.set_ylabel("$C_l$")
    ax2.grid(True, alpha=0.3); ax2.legend(loc="best", fontsize=8.5)

    ax3 = fig.add_subplot(gs[0, 2])
    ax3.plot(alphas, res["L_D"], "g-o", markersize=4, lw=2.0, label="$L / D$")
    best_i = int(np.argmax(res["L_D"]))
    ax3.plot(alphas[best_i], res["L_D"][best_i], "k*", markersize=11, label=f"Peak {res['L_D'][best_i]:.1f} @ {alphas[best_i]:.1f}°")
    ax3.axhline(0, color="k", lw=0.8, alpha=0.5)
    ax3.set_title("Aerodynamic Efficiency $L/D(\\alpha)$", fontweight="bold")
    ax3.set_xlabel("$\\alpha$ (deg)"); ax3.set_ylabel("$L / D$")
    ax3.grid(True, alpha=0.3); ax3.legend(loc="best", fontsize=8.5)

    ax4 = fig.add_subplot(gs[1, 0])
    ax4.plot(alphas, res["Cm"], "purple", marker="o", markersize=4, lw=2.0, label="$C_{m,c/4}$")
    ax4.fill_between(alphas, res["Cm"] - res["Cm_std"], res["Cm"] + res["Cm_std"], color="purple", alpha=0.15)
    if dna["has_flap"] or dna["xzhinge"] is not None:
        ax4.plot(alphas, res["Ch"], "darkorange", marker="s", markersize=4, lw=1.8, label="Flap Hinge $C_h$")
    ax4.axhline(0, color="k", lw=0.8, alpha=0.5)
    ax4.set_title("Pitching Moment $C_m(\\alpha)$ & Hinge Moment $C_h$", fontweight="bold")
    ax4.set_xlabel("$\\alpha$ (deg)"); ax4.set_ylabel("Moment Coefficient")
    ax4.grid(True, alpha=0.3); ax4.legend(loc="best", fontsize=8.5)

    ax5 = fig.add_subplot(gs[1, 1])
    ax5.plot(alphas, res["Xtr_up"], "b-o", markersize=4, lw=1.8, label="Upper $X_{tr,u}$")
    ax5.plot(alphas, res["Xtr_lo"], "r-s", markersize=4, lw=1.8, label="Lower $X_{tr,l}$")
    ax5.set_ylim(-0.02, 1.05)
    ax5.set_title("Boundary-Layer Transition Movement $X_{tr}(\\alpha)$", fontweight="bold")
    ax5.set_xlabel("$\\alpha$ (deg)"); ax5.set_ylabel("Transition Location ($x / c$)")
    ax5.grid(True, alpha=0.3); ax5.legend(loc="best", fontsize=8.5)

    ax6 = fig.add_subplot(gs[1, 2])
    cmap = plt.cm.coolwarm(np.linspace(0, 1, len(alphas)))
    step_plot = max(1, len(alphas) // 7)
    for i in range(0, len(alphas), step_plot):
        ax6.plot(res["x_c"], res["cp_upper"][i], color=cmap[i], lw=1.5, label=f"$\\alpha={alphas[i]:.1f}^\\circ$")
    ax6.invert_yaxis()
    ax6.set_title("Upper Surface $C_p(x/c)$ Envelope Across Sweep", fontweight="bold")
    ax6.set_xlabel("$x / c$"); ax6.set_ylabel("$C_{p,u}$")
    ax6.grid(True, alpha=0.3); ax6.legend(loc="best", fontsize=8, ncol=2)

    if save_path:
        plt.savefig(save_path, bbox_inches="tight", dpi=150)
        print(f"[*] Saved Polar Sweep Dashboard -> {os.path.abspath(save_path)}")
    if show:
        plt.show()
    else:
        plt.close(fig)


def main():
    warnings.filterwarnings("ignore")
    parser = argparse.ArgumentParser(description="AeroMoE_Net Deep Solver — Pure-NumPy Multi-Model Inference & Flap Engine")
    parser.add_argument("-m", "--model", type=str, default="512", choices=["128", "256", "512", "ensemble"])
    parser.add_argument("--models-dir", type=str, default=DEFAULT_MODELS_DIR)
    parser.add_argument("-n", "--naca", type=str, default="2412")
    parser.add_argument("-f", "--file", type=str, default=None)
    parser.add_argument("--flap", nargs=2, type=float, metavar=("X_HINGE", "DEF_DEG"), default=None)
    parser.add_argument("--flap-blend", type=float, default=0.02)
    parser.add_argument("-a", "--alpha", type=float, default=4.0)
    parser.add_argument("--aseq", nargs=3, type=float, metavar=("START", "END", "STEP"), default=None)
    parser.add_argument("-r", "--re", type=float, default=1.0e6)
    parser.add_argument("--mach", type=float, default=0.15)
    parser.add_argument("--ncrit", type=float, default=9.0)
    parser.add_argument("--xtr", nargs=2, type=float, default=[1.0, 1.0], metavar=("UP", "LO"))
    parser.add_argument("--export", type=str, default=None)
    parser.add_argument("--save-plot", type=str, default=None)
    parser.add_argument("--no-plot", action="store_true")
    parser.add_argument("--config", type=str, default=None, help="Path to JSON run configuration file.")
    parser.add_argument("--interactive", action="store_true", help="Launch interactive validated input wizard.")

    args = parser.parse_args()
    if args.interactive:
        cfg = prompt_interactive_config(args.models_dir)
        predictor = AeroMoE_NetPredictor(
            model_type=cfg["model"], models_dir=cfg["models_dir"]
        )
        res = predictor.solve(
            alpha=cfg["alpha"], Re=cfg["Re"], Mach=cfg["Mach"], Ncrit=cfg["Ncrit"],
            xtr_up=cfg["xtr_up"], xtr_lo=cfg["xtr_lo"], coord_file=cfg["coord_file"],
            naca=cfg["naca"], flap_hinge_x=cfg["flap_hinge_x"],
            flap_deflection_deg=cfg["flap_deflection_deg"], flap_blend_zone=cfg["flap_blend_zone"],
        )
    elif args.config:
        with open(args.config, "r", encoding="utf-8") as fh:
            cfg = validate_run_config(json.load(fh))
        predictor = AeroMoE_NetPredictor(
            model_type=cfg["model"], models_dir=args.models_dir
        )
        res = predictor.solve(
            alpha=cfg["alpha"], Re=cfg["Re"], Mach=cfg["Mach"], Ncrit=cfg["Ncrit"],
            xtr_up=cfg["xtr_up"], xtr_lo=cfg["xtr_lo"], coord_file=cfg["coord_file"],
            coords=cfg["coords"], naca=cfg["naca"], cst_weights=cfg["cst_weights"],
            flap_hinge_x=cfg["flap_hinge_x"], flap_deflection_deg=cfg["flap_deflection_deg"],
            flap_hinge_z=cfg["flap_hinge_z"], flap_blend_zone=cfg["flap_blend_zone"],
        )
    else:
        predictor = AeroMoE_NetPredictor(model_type=args.model, models_dir=args.models_dir)
        alphas = np.arange(args.aseq[0], args.aseq[1] + args.aseq[2] * 0.001, args.aseq[2], dtype=np.float32) if args.aseq else args.alpha
        flap_xh = args.flap[0] if args.flap is not None else None
        flap_def = args.flap[1] if args.flap is not None else 0.0

        res = predictor.solve(
            alpha=alphas, Re=args.re, Mach=args.mach, Ncrit=args.ncrit,
            xtr_up=args.xtr[0], xtr_lo=args.xtr[1], coord_file=args.file,
            naca=None if args.file else args.naca, flap_hinge_x=flap_xh,
            flap_deflection_deg=flap_def, flap_blend_zone=args.flap_blend,
        )
    print_solution_report(res)
    if args.export:
        export_solution(res, args.export)
    if not args.no_plot or args.save_plot:
        plot_solution(res, idx=None, save_path=args.save_plot, show=(not args.no_plot))


if __name__ == "__main__":
    main()
