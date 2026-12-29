#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
==============================================================================
FILE: AeroMoE_Net_super_engine_np.py
PROJECT: AeroMoE_Net Next-Gen Physics-Informed Aerodynamic Engine (Pure NumPy)
DEVELOPER: Gamil Abdullah Al-Sharif & Yahya Abdullah Al-Wazir
DEPARTMENT: Mechanical Engineering, Sana'a, Yemen
CONTACT: mely104haja@gmail.com
DESCRIPTION: 100% PyTorch-Free (NumPy + SciPy Only) implementation of:
  1. Two-Stage Orthogonal CST Fitting + Curvature-Clustered Paneling.
  2. Vectorized NumPy UnifiedAeroMoE_NetNP (supports d_model = 128, 256, 512,
     Ensemble, and both c-2 and c-4 spatial grid checkpoints from .npz).
  3. Three-Regime Camber-Canonical Symmetry Involution, Tri-Source Confidence,
     Laitone M_crit / Korn M_dd Transonic Wave Drag, & 360-Deg Post-Stall.
  4. Vectorized Float64 Central-Difference Airfoil Shape Optimizer (exact
     gradient parity with PyTorch autograd, zero PyTorch dependency).
==============================================================================
"""

import os
import time
from typing import Optional, Union, List, Dict, Tuple, Sequence

import numpy as np
from scipy.special import comb
from scipy.interpolate import CubicSpline, interp1d

from aeromoe_net.resources import get_default_models_dir
from aeromoe_net.validation import (
    validate_coords_array,
    validate_cst_weights,
    validate_dat_file,
    validate_flap_params,
    validate_flow_conditions,
    validate_model_spec,
    validate_naca_code,
    validate_npanel,
    validate_optimizer_config,
)

DEFAULT_MODELS_DIR = get_default_models_dir()

SEQ_LEN = 64
_XN_64 = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, SEQ_LEN, dtype=np.float32)))
_DX_64 = np.gradient(_XN_64).astype(np.float32) * 10.0
_COSINE_GRID_NP = np.stack([_XN_64, _DX_64], axis=0)[None, :, :]  # (1, 2, 64)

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

    panel_x_clean, panel_s_clean, panel_t_clean = make_curvature_panels(xpoint_clean, npanel=npanel)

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
        panel_x_active, panel_s_active, panel_t_active = make_curvature_panels(xpoint_active, npanel=npanel)
    else:
        xpoint_active = xpoint_clean
        xzhinge = None
        panel_x_active, panel_s_active, panel_t_active = panel_x_clean, panel_s_clean, panel_t_clean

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
# 2. PURE NUMPY NEURAL ENGINE (UnifiedAeroMoE_NetNP)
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
    Matches PyTorch UnifiedAeroMoE_Net to < 1e-6 in float32 and < 1e-13 in float64.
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
        self.w32 = {k: np.asarray(v, dtype=np.float32) for k, v in weights_dict.items()}
        self.w64 = None  # Lazily cached only when float64 optimization gradients are requested
        self.d_model = d_model
        self.num_experts = num_experts
        self.num_moe_blocks = num_moe_blocks
        self.conv_channels = conv_channels
        self.mask_slope = mask_slope

        sp_rows = self.w32["spatial_proj_weight"].shape[0]
        self.use_xtr_grid_mask = (sp_rows == (conv_channels - 4) * SEQ_LEN)

        self.xtr_m_u = 0.5
        self.xtr_s_u = 0.35
        self.xtr_m_l = 0.5
        self.xtr_s_l = 0.35

    def _get_weights(self, use_float64: bool) -> Dict[str, np.ndarray]:
        if not use_float64:
            return self.w32
        if self.w64 is None:
            self.w64 = {k: v.astype(np.float64) for k, v in self.w32.items()}
        return self.w64

    @staticmethod
    def _coord_conv_block(x: np.ndarray, w: Dict[str, np.ndarray], idx: int) -> np.ndarray:
        p = f"spatial_conv_{idx}"
        h = _group_norm(x, w[f"{p}_norm_weight"], w[f"{p}_norm_bias"])

        dw_w = w[f"{p}_dw_conv_weight"][:, 0, :]  # (32, 5)
        dw_b = w[f"{p}_dw_conv_bias"]             # (32,)
        hp = np.pad(h, ((0, 0), (0, 0), (2, 2)), mode="constant", constant_values=0.0)
        h = (
            hp[:, :, 0:-4] * dw_w[None, :, 0:1]
            + hp[:, :, 1:-3] * dw_w[None, :, 1:2]
            + hp[:, :, 2:-2] * dw_w[None, :, 2:3]
            + hp[:, :, 3:-1] * dw_w[None, :, 3:4]
            + hp[:, :, 4:]   * dw_w[None, :, 4:5]
            + dw_b[None, :, None]
        )

        w1 = w[f"{p}_pw_conv1_weight"][:, :, 0]
        b1 = w[f"{p}_pw_conv1_bias"][None, :, None]
        h = _silu(np.einsum("oi,bil->bol", w1, h) + b1)

        w2 = w[f"{p}_pw_conv2_weight"][:, :, 0]
        b2 = w[f"{p}_pw_conv2_bias"][None, :, None]
        return x + (np.einsum("oi,bil->bol", w2, h) + b2)

    def forward(
        self, x: np.ndarray, use_float64: bool = False
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        dtype = np.float64 if use_float64 else np.float32
        x = np.asarray(x, dtype=dtype)
        w = self._get_weights(use_float64)
        B = x.shape[0]

        h = _silu(x @ w["stem_0_weight"].T + w["stem_0_bias"])

        gate_probs_list = []
        for idx in range(self.num_moe_blocks):
            p = f"moe_blocks_{idx}"
            g1 = _silu(x @ w[f"{p}_gate_0_weight"].T + w[f"{p}_gate_0_bias"])
            gw = _softmax(g1 @ w[f"{p}_gate_2_weight"].T + w[f"{p}_gate_2_bias"])
            gate_probs_list.append(gw)

            hn = _layer_norm(h, w[f"{p}_norm_weight"], w[f"{p}_norm_bias"])
            u = _silu(hn @ w[f"{p}_fc1_weight"].T + w[f"{p}_fc1_bias"])
            u_gated = (
                u.reshape(B, self.num_experts, self.d_model) * gw[:, :, None]
            ).reshape(B, self.num_experts * self.d_model)
            h = h + (u_gated @ w[f"{p}_fc2_weight"].T + w[f"{p}_fc2_bias"])

        h = _layer_norm(h, w["trunk_norm_weight"], w["trunk_norm_bias"])

        sc_h = _silu(h @ w["scalar_head_0_weight"].T + w["scalar_head_0_bias"])
        sc_raw = sc_h @ w["scalar_head_2_weight"].T + w["scalar_head_2_bias"]
        pred_sca = sc_raw[:, :6]
        log_var_sca = np.clip(sc_raw[:, 6:], -6.0, 3.0)

        base_arr = h @ w["spatial_global_base_weight"].T + w["spatial_global_base_bias"]
        grid_base = np.broadcast_to(_COSINE_GRID_NP.astype(dtype), (B, 2, SEQ_LEN)).copy()

        if self.use_xtr_grid_mask:
            xtr_up_phys = np.clip(pred_sca[:, 4] * self.xtr_s_u + self.xtr_m_u, 0.0, 1.0)[:, None, None]
            xtr_lo_phys = np.clip(pred_sca[:, 5] * self.xtr_s_l + self.xtr_m_l, 0.0, 1.0)[:, None, None]
            mask_up = _sigmoid((grid_base[:, 0:1, :] - xtr_up_phys) * self.mask_slope)
            mask_lo = _sigmoid((grid_base[:, 0:1, :] - xtr_lo_phys) * self.mask_slope)
            sp_feat = (h @ w["spatial_proj_weight"].T + w["spatial_proj_bias"]).reshape(
                B, self.conv_channels - 4, SEQ_LEN
            )
            sp_in = np.concatenate([sp_feat, grid_base, mask_up, mask_lo], axis=1)
        else:
            sp_feat = (h @ w["spatial_proj_weight"].T + w["spatial_proj_bias"]).reshape(
                B, self.conv_channels - 2, SEQ_LEN
            )
            sp_in = np.concatenate([sp_feat, grid_base], axis=1)

        c = self._coord_conv_block(sp_in, w, 0)
        c = self._coord_conv_block(c, w, 1)
        c = _silu(_group_norm(c, w["spatial_conv_2_weight"], w["spatial_conv_2_bias"]))

        w_out = w["spatial_conv_4_weight"]
        b_out = w["spatial_conv_4_bias"][None, :, None]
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
# 3. PYTORCH-FREE AEROMOE_NET SUPER-PREDICTOR (NPZ LOADER)
# ==============================================================================
class AeroMoE_NetSuperPredictorNP:
    """
    100% Pure NumPy AeroMoE_Net Super-Predictor.
    Loads .npz archives directly without importing PyTorch.
    """

    def __init__(
        self,
        model_type: Union[int, str] = 512,
        models_dir: str = DEFAULT_MODELS_DIR,
    ):
        self.models_dir = models_dir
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
                net = self._load_single_npz(d_val)
                self.models.append((d_val, net, w_ens))
        else:
            d_val = int(self.model_type)
            net = self._load_single_npz(d_val)
            self.models.append((d_val, net, 1.0))

    def _resolve_npz_file(self, d_val: int) -> str:
        fname = f"export_AeroMoE_Net_master_{d_val}.npz"
        full_p = os.path.join(self.models_dir, fname)
        if os.path.exists(full_p):
            return full_p
        if os.path.exists(fname):
            return fname
        raise FileNotFoundError(
            f"Missing '{fname}' for d_model={d_val} in '{self.models_dir}'."
        )

    def _load_single_npz(self, d_val: int) -> UnifiedAeroMoE_NetNP:
        fpath = self._resolve_npz_file(d_val)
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
            p_s, lv_s, p_a, g_st = net.forward(X_norm, use_float64=False)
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

    def solve_super(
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
        include_360_deg_effects: bool = True,
        include_transonic_wave_drag: bool = True,
        dna: Optional[dict] = None,
    ) -> dict:
        t0 = time.perf_counter()
        alpha_raw, Re, Mach, Ncrit, xtr_up, xtr_lo = validate_flow_conditions(
            alpha, Re, Mach, Ncrit, xtr_up, xtr_lo
        )

        if dna is None:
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
        cam_val = float(geo["c_max"])

        X_pos = self._build_batch_55d(
            cst_orig, core_alpha, Re_eff, Mach_core, Ncrit, xtr_up, xtr_lo, geo
        )

        if enforce_symmetry and abs(cam_val) < 0.004:
            cst_flip = np.empty_like(cst_orig)
            cst_flip[:8]   = -cst_orig[8:16]
            cst_flip[8:16] = -cst_orig[:8]
            cst_flip[16]   = -cst_orig[16]
            cst_flip[17]   =  cst_orig[17]

            geo_flip = dict(geo)
            geo_flip["c_max"] = -cam_val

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

            w_pos = float(0.5 * (1.0 + np.tanh(cam_val / 0.0012)))
            w_neg = 1.0 - w_pos

            pred_sca   = w_pos * sca_pos + w_neg * sca_unflip
            std_sca    = w_pos * std_pos + w_neg * std_neg
            pred_arr   = w_pos * arr_pos + w_neg * arr_unflip
            gate_probs = w_pos * gate_both[:n_pts] + w_neg * gate_both[n_pts:]
        elif enforce_symmetry and cam_val <= -0.004:
            cst_flip = np.empty_like(cst_orig)
            cst_flip[:8]   = -cst_orig[8:16]
            cst_flip[8:16] = -cst_orig[:8]
            cst_flip[16]   = -cst_orig[16]
            cst_flip[17]   =  cst_orig[17]

            geo_flip = dict(geo)
            geo_flip["c_max"] = -cam_val

            X_neg = self._build_batch_55d(
                cst_flip, -core_alpha, Re_eff, Mach_core, Ncrit, xtr_lo, xtr_up, geo_flip
            )
            sca_neg, std_sca, arr_neg, gate_probs = self.predict_raw_55d(X_neg)

            pred_sca = sca_neg.copy()
            pred_sca[:, 0] = -sca_neg[:, 0]
            pred_sca[:, 1] = -sca_neg[:, 1]
            pred_sca[:, 2] =  sca_neg[:, 2]
            pred_sca[:, 3] = -sca_neg[:, 3]
            pred_sca[:, 4] =  sca_neg[:, 5]
            pred_sca[:, 5] =  sca_neg[:, 4]

            pred_arr = arr_neg.copy()
            pred_arr[:, 0:2, :] =  arr_neg[:, 3:5, :]
            pred_arr[:, 3:5, :] =  arr_neg[:, 0:2, :]
            pred_arr[:, 2, :]   = -arr_neg[:, 5, :]
            pred_arr[:, 5, :]   = -arr_neg[:, 2, :]
        else:
            pred_sca, std_sca, pred_arr, gate_probs = self.predict_raw_55d(X_pos)

        Cl     = pred_sca[:, 1].copy()
        log_Cd = pred_sca[:, 2].copy()
        Cd     = (10.0 ** np.clip(log_Cd, -4.5, 0.5)).astype(np.float32)
        Cm     = pred_sca[:, 3].copy()
        Xtr_u  = np.clip(pred_sca[:, 4], 0.0, float(xtr_up))
        Xtr_l  = np.clip(pred_sca[:, 5], 0.0, float(xtr_lo))

        log_reth_up = pred_arr[:, 3, :]
        H_upper     = np.clip(pred_arr[:, 4, :], 1.02, 180.0)
        ue_upper    = np.abs(pred_arr[:, 5, :])

        log_reth_lo = pred_arr[:, 0, :]
        H_lower     = np.clip(pred_arr[:, 1, :], 1.02, 180.0)
        ue_lower    = np.abs(pred_arr[:, 2, :])

        # --- CALIBRATED TRI-SOURCE PHYSICS-VERIFIED ANALYSIS CONFIDENCE ---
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

        # --- CRITICAL MACH (M_crit), DRAG DIVERGENCE (M_dd) & TRANSONIC WAVE DRAG ---
        u_peak_m = np.maximum(np.max(ue_upper[:, 4:60], axis=1), np.max(ue_lower[:, 4:60], axis=1))
        cp_m_min = 1.0 - u_peak_m ** 2
        beta_core = np.sqrt(max(1.0 - Mach_core ** 2, 0.04))
        kt_lam_core = (Mach_core ** 2) / (2.0 * (1.0 + beta_core))
        cp0_min = np.minimum((cp_m_min * beta_core) / np.maximum(1.0 - kt_lam_core * cp_m_min, 0.25), -0.05)

        mach_crit = (1.011571 - cp0_min + 0.658243 * ((-cp0_min) ** 0.672479)) ** (-0.550468)
        delta_m_dd = (0.1 / 80.0) ** (1.0 / 3.0)
        mach_dd = mach_crit + delta_m_dd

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

            buffet_knock = 1.0 - 0.30 / (1.0 + np.exp(-35.0 * (m_val - (mach_dd + 0.04))))
            Cl = Cl * buffet_knock.astype(np.float32)
            mach_tuck = 1.0 / (1.0 + np.exp(-30.0 * (m_val - (mach_dd + 0.04))))
            Cm = Cm - mach_tuck.astype(np.float32) * 0.22 * Cl * np.cos(np.radians(eff_alpha))

            transonic_pen = 1.0 / (1.0 + np.exp(25.0 * (m_val - mach_dd)))
            analysis_confidence = analysis_confidence * (0.25 + 0.75 * transonic_pen)

        # --- SMOOTH 360-DEGREE POST-STALL ANALYTICAL FUSION (TRUONG / HOERNER) ---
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

        Re_arr = np.full(n_pts, Re_eff, dtype=np.float32)
        Mach_arr = np.full(n_pts, float(Mach), dtype=np.float32)

        Re_th_upper = np.maximum(10.0 ** np.clip(log_reth_up, 0.0, 6.5) - 0.1, 1.0)
        Re_th_lower = np.maximum(10.0 ** np.clip(log_reth_lo, 0.0, 6.5) - 0.1, 1.0)
        theta_upper = Re_th_upper / (Re_arr[:, None] * np.maximum(ue_upper, 0.05))
        theta_lower = Re_th_lower / (Re_arr[:, None] * np.maximum(ue_lower, 0.05))
        dstar_upper = H_upper * theta_upper
        dstar_lower = H_lower * theta_lower

        cp_inc_up = 1.0 - ue_upper ** 2
        cp_inc_lo = 1.0 - ue_lower ** 2
        if Mach > 0.0:
            m2 = float(Mach) ** 2
            beta = np.sqrt(max(1.0 - m2, 0.04))
            laitone_fac = (m2 / beta) * 0.5 * (1.0 + 0.2 * m2)
            cp_upper = cp_inc_up / np.maximum(beta + laitone_fac * cp_inc_up, 0.15)
            cp_lower = cp_inc_lo / np.maximum(beta + laitone_fac * cp_inc_lo, 0.15)
            cp_sonic = float((2.0 / (1.4 * m2)) * (((1.0 + 0.2 * m2) / 1.2) ** 3.5 - 1.0)) if Mach > 0.05 else None
        else:
            cp_upper, cp_lower, cp_sonic = cp_inc_up, cp_inc_lo, None

        cf_upper = compute_local_cf_distribution(H_upper, Re_th_upper, ue_upper, Mach_arr, _XN_64, Xtr_u)
        cf_lower = compute_local_cf_distribution(H_lower, Re_th_lower, ue_lower, Mach_arr, _XN_64, Xtr_l)
        cos_a = np.cos(np.radians(alpha_vec))
        Cdf = np.clip(((np.maximum(cf_upper, 0.0) + np.maximum(cf_lower, 0.0)) @ _TRAPZ_W) * cos_a, 0.0, Cd * 0.98)
        Cdp = Cd - Cdf
        Ch  = compute_flap_hinge_moment(dna["panel_x"], dna["xzhinge"], cp_upper, cp_lower)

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
            "Cl_std": std_sca[:, 1],
            "Cd": Cd,
            "Cd_counts": Cd * 1e4,
            "Cd_std": Cd * np.log(10.0) * std_sca[:, 2],
            "Cdf": Cdf,
            "Cdp": Cdp,
            "Cm": Cm,
            "Cm_std": std_sca[:, 3],
            "Ch": Ch,
            "L_D": Cl / np.maximum(Cd, 1e-6),
            "Y0_eff": Cl / np.sqrt(Cd ** 2 + 0.005 ** 2),
            "Xtr_up": Xtr_u,
            "Xtr_up_std": std_sca[:, 4],
            "Xtr_lo": Xtr_l,
            "Xtr_lo_std": std_sca[:, 5],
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

    solve = solve_super


# ==============================================================================
# 4. PURE NUMPY VECTORIZED CENTRAL-DIFFERENCE AIRFOIL SHAPE OPTIMIZER
# ==============================================================================
class NumPyAeroMoE_NetOptimizer:
    """
    100% Pure NumPy CST-to-Aerodynamics & 64-Node BL Shape Optimizer.
    Computes exact central finite-difference Jacobians (eps = 1e-6 in float64)
    in a single batched forward pass across all design variables simultaneously,
    matching PyTorch autograd gradients to ~3e-7 relative error.
    """

    def __init__(self, predictor: AeroMoE_NetSuperPredictorNP):
        self.pred = predictor
        self.X_m  = predictor.X_mean.astype(np.float64)
        self.X_s  = predictor.X_std.astype(np.float64)
        self.Ym_s = predictor.Y_sca_mean.astype(np.float64)
        self.Ys_s = predictor.Y_sca_std.astype(np.float64)
        self.Ym_a = predictor.Y_arr_mean.astype(np.float64)
        self.Ys_a = predictor.Y_arr_std.astype(np.float64)

        x_grid = 0.5 * (1.0 - np.cos(np.linspace(0.0005, np.pi - 0.0005, 250, dtype=np.float64)))
        c_cls = (x_grid ** 0.5) * (1.0 - x_grid)
        k_bern = np.array([comb(7, i) for i in range(8)], dtype=np.float64)[:, None]
        i_pow = np.arange(8, dtype=np.float64)[:, None]
        s_mat = k_bern * (x_grid[None, :] ** i_pow) * ((1.0 - x_grid[None, :]) ** (7.0 - i_pow))
        self.B_cst = (c_cls[None, :] * s_mat).T                       # (250, 8)
        self.x_grid = x_grid                                          # (250,)
        self.lem_basis = x_grid * ((1.0 - x_grid) ** 8.5)             # (250,)

        xp = np.array([0.0005], dtype=np.float64)
        cp_cls = (xp ** 0.5) * (1.0 - xp)
        sp_mat = k_bern * (xp[None, :] ** i_pow) * ((1.0 - xp[None, :]) ** (7.0 - i_pow))
        self.B_probe = (cp_cls[None, :] * sp_mat).T                   # (1, 8)
        self.lem_probe = float(0.0005 * ((1.0 - 0.0005) ** 8.5))

    def _batched_eval_64(
        self,
        cst18_batch: np.ndarray,
        alphas_batch: np.ndarray,
        Re_vec: np.ndarray,
        Mach_val: float = 0.10,
        Ncrit_val: float = 9.0,
        xtr_up_val: float = 1.0,
        xtr_lo_val: float = 1.0,
    ) -> dict:
        """
        Evaluates K candidate designs simultaneously across B operating angles
        in float64 precision (total batch size = K * B).
        """
        K, B = alphas_batch.shape
        w_lo = cst18_batch[:, :8]
        w_up = cst18_batch[:, 8:16]
        w_le = cst18_batch[:, 16:17]
        dz_te = np.maximum(cst18_batch[:, 17:18], 0.0)

        lem_term = w_le * self.lem_basis[None, :]
        y_up = w_up @ self.B_cst.T + lem_term + 0.5 * self.x_grid[None, :] * dz_te
        y_lo = w_lo @ self.B_cst.T + lem_term - 0.5 * self.x_grid[None, :] * dz_te

        thick_prof = y_up - y_lo
        camb_prof  = 0.5 * (y_up + y_lo)

        st = thick_prof * 100.0
        st = st - np.max(st, axis=1, keepdims=True)
        w_t = np.exp(st) / np.sum(np.exp(st), axis=1, keepdims=True)
        t_c   = np.sum(w_t * thick_prof, axis=1)
        x_t_c = np.sum(w_t * self.x_grid[None, :], axis=1)

        sc = np.abs(camb_prof) * 100.0
        sc = sc - np.max(sc, axis=1, keepdims=True)
        w_c = np.exp(sc) / np.sum(np.exp(sc), axis=1, keepdims=True)
        cam   = np.sum(w_c * camb_prof, axis=1)
        x_cam = np.sum(w_c * self.x_grid[None, :], axis=1)

        y_up_p = (w_up @ self.B_probe.T)[:, 0] + w_le[:, 0] * self.lem_probe + 0.5 * 0.0005 * dz_te[:, 0]
        y_lo_p = (w_lo @ self.B_probe.T)[:, 0] + w_le[:, 0] * self.lem_probe - 0.5 * 0.0005 * dz_te[:, 0]
        zt_probe = np.maximum(0.5 * (y_up_p - y_lo_p), 1e-5)
        a0_est = zt_probe / (np.sqrt(0.0005) - 0.4244 * 0.0005)
        le_rad = 0.5 * (a0_est ** 2)

        # Broadcast (K,) geometry & (B,) flow into (K*B,)
        cst_rep = np.repeat(cst18_batch, B, axis=0)
        a_flat  = alphas_batch.reshape(K * B)
        re_flat = np.tile(Re_vec, K)

        a_rad   = a_flat * (np.pi / 180.0)
        re_safe = np.maximum(re_flat, 1e4)
        re_log  = np.log10(re_safe)
        mach    = np.full(K * B, float(Mach_val), dtype=np.float64)
        ncrit   = np.full(K * B, float(Ncrit_val), dtype=np.float64)
        xtr_u   = np.full(K * B, float(xtr_up_val), dtype=np.float64)
        xtr_l   = np.full(K * B, float(xtr_lo_val), dtype=np.float64)

        t_c_b   = np.repeat(t_c, B)
        x_t_c_b = np.repeat(x_t_c, B)
        cam_b   = np.repeat(cam, B)
        x_cam_b = np.repeat(x_cam, B)
        le_r_b  = np.repeat(le_rad, B)

        sin_2a = np.sin(2.0 * a_rad)
        cos_a  = np.cos(a_rad)
        sin2_a = 1.0 - cos_a * cos_a

        m_sq = mach * mach
        kt_b = np.sqrt(np.maximum(1.0 - m_sq, 0.01))
        kt_l = m_sq / (2.0 * (1.0 + kt_b))
        m2_tc, m2_cam = m_sq * t_c_b, m_sq * cam_b

        t_grad_aft = t_c_b / (1.0 - x_t_c_b + 1e-3)
        c_grad_aft = cam_b / (1.0 - x_cam_b + 1e-3)
        t_grad_fwd = t_c_b / (x_t_c_b + 1e-3)
        c_grad_fwd = cam_b / (x_cam_b + 1e-3)

        bluntness = np.log10(le_r_b / (t_c_b ** 2 + 1e-4) + 1e-4)
        le_stall  = np.abs(np.sin(a_rad)) / (np.sqrt(le_r_b) + 2e-3)
        eff_cam   = np.sin(a_rad) + 2.0 * cam_b
        stratford = t_grad_aft * (re_safe ** (-0.1667))

        turb_risk  = (0.5 * re_log) / np.maximum(ncrit, 1.0)
        turb_len_u = 1.0 - xtr_u
        turb_len_l = 1.0 - xtr_l

        pg_thick  = t_c_b / kt_b
        pg_cam    = cam_b / kt_b
        turb_fric = 0.455 / (re_log ** 2.58)
        lam_grow  = 100.0 / np.sqrt(re_safe)
        shock_r   = mach / np.maximum(1.0 - t_c_b - np.abs(cam_b), 0.15)
        mom_arm   = cam_b * (x_cam_b - 0.25)
        cla_mod   = (1.0 + 0.77 * t_c_b) / kt_b
        swbli_r   = shock_r * turb_len_u
        visc_dec  = cam_b / re_log

        X_37 = np.column_stack([
            sin_2a, cos_a, sin2_a, mach, re_log, ncrit, xtr_u, xtr_l,
            t_c_b, x_t_c_b, cam_b, x_cam_b, le_r_b,
            kt_b, kt_l, m2_tc, m2_cam, t_grad_fwd, t_grad_aft, c_grad_fwd, c_grad_aft,
            bluntness, stratford, le_stall, eff_cam, turb_risk, turb_len_u, turb_len_l,
            pg_thick, pg_cam, turb_fric, lam_grow, shock_r, mom_arm, cla_mod, swbli_r, visc_dec
        ])

        X_55 = np.hstack([cst_rep, X_37])
        X_norm = np.tanh(((X_55 - self.X_m) / self.X_s) / 12.0) * 12.0

        p_sca_acc = np.zeros((K * B, 6), dtype=np.float64)
        for _, net, w in self.pred.models:
            p_s, _, _, _ = net.forward(X_norm, use_float64=True)
            p_sca_acc += w * p_s

        p_phys = (p_sca_acc * self.Ys_s + self.Ym_s).reshape(K, B, 6)
        Cl = p_phys[:, :, 1]
        Cd = 10.0 ** np.clip(p_phys[:, :, 2], -4.5, 0.5)
        Cm = p_phys[:, :, 3]

        d2_lo = w_lo[:, 2:] - 2.0 * w_lo[:, 1:-1] + w_lo[:, :-2]
        d2_up = w_up[:, 2:] - 2.0 * w_up[:, 1:-1] + w_up[:, :-2]
        wiggliness = np.sum(d2_lo ** 2, axis=1) + np.sum(d2_up ** 2, axis=1)

        z_cst = (cst18_batch[:, :16] - self.X_m[:16]) / self.X_s[:16]
        ood_pen = np.mean(np.maximum(0.0, np.abs(z_cst) - 2.2) ** 2, axis=1)

        return {
            "Cl": Cl,
            "Cd": Cd,
            "Cm": Cm,
            "thick_prof": thick_prof,
            "y_up": y_up,
            "y_lo": y_lo,
            "wiggliness": wiggliness,
            "ood_pen": ood_pen,
        }

    def optimize_airfoil(
        self,
        init_naca: str = "2412",
        target_cls: Sequence[float] = (0.6, 0.8, 1.0, 1.2),
        cl_weights: Sequence[float] = (5.0, 7.0, 9.0, 10.0),
        Re_base: float = 1.0e6,
        Mach: float = 0.10,
        cm_min: float = -0.133,
        main_spar_xc: float = 0.33,
        main_spar_tc: float = 0.120,
        rear_spar_xc: float = 0.90,
        rear_spar_tc: float = 0.014,
        steps: int = 150,
        lr: float = 0.0025,
    ) -> dict:
        t0 = time.perf_counter()
        cfg_opt = validate_optimizer_config(
            init_naca=init_naca,
            target_cls=target_cls,
            cl_weights=cl_weights,
            Re_base=Re_base,
            Mach=Mach,
            cm_min=cm_min,
            main_spar_xc=main_spar_xc,
            main_spar_tc=main_spar_tc,
            rear_spar_xc=rear_spar_xc,
            rear_spar_tc=rear_spar_tc,
            steps=steps,
            lr=lr,
        )
        init_naca = cfg_opt["init_naca"]
        tgt_cl = cfg_opt["target_cls"]
        w_cl = cfg_opt["cl_weights"]
        Re_base = cfg_opt["Re_base"]
        Mach = cfg_opt["Mach"]
        cm_min = cfg_opt["cm_min"]
        main_spar_xc = cfg_opt["main_spar_xc"]
        main_spar_tc = cfg_opt["main_spar_tc"]
        rear_spar_xc = cfg_opt["rear_spar_xc"]
        rear_spar_tc = cfg_opt["rear_spar_tc"]
        steps = cfg_opt["steps"]
        lr = cfg_opt["lr"]

        init_dna = extract_airfoil_dna(naca=init_naca)
        cst_init = init_dna["cst_18"].astype(np.float64)

        n_pts = len(tgt_cl)
        w_cl   = w_cl / np.sum(w_cl)
        Re_vec = Re_base * ((tgt_cl / 1.0) ** (-0.5))

        theta = np.concatenate([cst_init[:16], np.linspace(2.5, 8.5, n_pts, dtype=np.float64)])
        D = len(theta)

        init_eval = self._batched_eval_64(cst_init[None, :], theta[16:][None, :], Re_vec, Mach)
        wiggle_init = float(init_eval["wiggliness"][0])

        idx_main = int(np.argmin(np.abs(self.x_grid - main_spar_xc)))
        idx_rear = int(np.argmin(np.abs(self.x_grid - rear_spar_xc)))
        main_req = main_spar_tc + 0.0003
        rear_req = rear_spar_tc + 0.0002

        def compute_objectives(th_mat: np.ndarray) -> np.ndarray:
            K_sz = len(th_mat)
            cst18_b = np.hstack([th_mat[:, :16], np.tile(cst_init[16:18], (K_sz, 1))])
            out = self._batched_eval_64(cst18_b, th_mat[:, 16:], Re_vec, Mach)

            cd_counts_mean = np.sum(w_cl[None, :] * out["Cd"], axis=1) * 10000.0
            v_cl   = out["Cl"] - tgt_cl[None, :]
            v_cm   = np.maximum(0.0, cm_min - out["Cm"])
            v_main = np.maximum(0.0, main_req - out["thick_prof"][:, idx_main])
            v_rear = np.maximum(0.0, rear_req - out["thick_prof"][:, idx_rear])
            v_pos  = np.maximum(0.0, 0.005 - out["thick_prof"])

            pen_cl   = 2500.0 * np.sum(v_cl ** 2, axis=1)
            pen_cm   = 5000.0 * np.sum(v_cm ** 2, axis=1) + 200.0 * np.sum(v_cm, axis=1)
            pen_main = 50000.0 * (v_main ** 2) + 1200.0 * v_main
            pen_rear = 50000.0 * (v_rear ** 2) + 1200.0 * v_rear
            pen_pos  = 20000.0 * np.mean(v_pos ** 2, axis=1)
            pen_wigg = 40.0 * np.maximum(0.0, out["wiggliness"] - 2.0 * max(wiggle_init, 0.005))
            pen_ood  = 500.0 * out["ood_pen"]

            return cd_counts_mean + pen_cl + pen_cm + pen_main + pen_rear + pen_pos + pen_wigg + pen_ood

        # Adam optimizer state matching PyTorch torch.optim.Adam defaults
        m_adam = np.zeros(D, dtype=np.float64)
        v_adam = np.zeros(D, dtype=np.float64)
        beta1, beta2, eps_adam = 0.9, 0.999, 1e-8
        lr_vec = np.concatenate([np.full(16, lr), np.full(n_pts, lr * 25.0)])
        fd_eps = 1e-6
        eye_eps = np.eye(D, dtype=np.float64) * fd_eps

        for t_step in range(1, steps + 1):
            th_batch = np.vstack([theta[None, :] + eye_eps, theta[None, :] - eye_eps])
            losses = compute_objectives(th_batch)
            grad = (losses[:D] - losses[D:]) / (2.0 * fd_eps)

            # Match torch.nn.utils.clip_grad_norm_([cst_var, alphas_var], 1.0)
            g_norm = float(np.linalg.norm(grad))
            if g_norm > 1.0:
                grad = grad * (1.0 / g_norm)

            m_adam = beta1 * m_adam + (1.0 - beta1) * grad
            v_adam = beta2 * v_adam + (1.0 - beta2) * (grad * grad)
            m_hat = m_adam / (1.0 - (beta1 ** t_step))
            v_hat = v_adam / (1.0 - (beta2 ** t_step))
            theta = theta - lr_vec * m_hat / (np.sqrt(v_hat) + eps_adam)

        cst_opt = np.concatenate([theta[:16], cst_init[16:18]]).astype(np.float32)
        alphas_opt = theta[16:].astype(np.float32)
        elapsed_s = time.perf_counter() - t0

        final_eval = self._batched_eval_64(
            cst_opt.astype(np.float64)[None, :], alphas_opt.astype(np.float64)[None, :], Re_vec, Mach
        )

        return {
            "cst_init": init_dna["cst_18"],
            "cst_opt": cst_opt,
            "alphas_opt": alphas_opt,
            "target_cls": np.array(target_cls, dtype=np.float32),
            "achieved_cls": final_eval["Cl"][0].astype(np.float32),
            "achieved_cds": final_eval["Cd"][0].astype(np.float32),
            "achieved_cms": final_eval["Cm"][0].astype(np.float32),
            "x_grid": self.x_grid.astype(np.float32),
            "y_up_init": init_eval["y_up"][0].astype(np.float32),
            "y_lo_init": init_eval["y_lo"][0].astype(np.float32),
            "y_up_opt": final_eval["y_up"][0].astype(np.float32),
            "y_lo_opt": final_eval["y_lo"][0].astype(np.float32),
            "main_spar_tc": float(final_eval["thick_prof"][0, idx_main]),
            "rear_spar_tc": float(final_eval["thick_prof"][0, idx_rear]),
            "elapsed_s": elapsed_s,
        }


if __name__ == "__main__":
    print("=" * 98)
    print(" AEROMOE_NET PURE-NUMPY SUPER-ENGINE (ZERO PYTORCH DEPENDENCY)")
    print("=" * 98)
    pred_np = AeroMoE_NetSuperPredictorNP(model_type="512", models_dir=DEFAULT_MODELS_DIR)
    rx = pred_np.solve_super(alpha=2.0, Re=6.5e6, Mach=0.10, Ncrit=9.0, naca="2412")
    print(f"NACA 2412 @ alpha=2.0 deg: Cl={rx['Cl'][0]:.4f} | Cd={rx['Cd_counts'][0]:.1f} cnt | Cm={rx['Cm'][0]:+.4f} | Conf={rx['analysis_confidence'][0]*100:.1f}%")
