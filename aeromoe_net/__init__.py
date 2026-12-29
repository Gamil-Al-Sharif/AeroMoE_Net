#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
AeroMoE_Net: 100% Pure-NumPy Physics-Gated Mixture-of-Experts Aerodynamic Solver.

Provides both a high-level NeuralFoil-style functional API:
  - ``get_aero_from_coordinates(...)``
  - ``get_aero_from_naca(...)``
  - ``get_aero_from_dat(...)``

And direct access to the underlying predictor, super-engine, optimizer,
geometry, and validation modules.
"""

from __future__ import annotations

import importlib
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

from aeromoe_net.resources import get_default_models_dir
from aeromoe_net.validation import (
    AeroMoEValidationError,
    prompt_interactive_config,
    validate_coords_array,
    validate_cst_weights,
    validate_dat_file,
    validate_flap_params,
    validate_flow_conditions,
    validate_model_spec,
    validate_naca_code,
    validate_npanel,
    validate_optimizer_config,
    validate_run_config,
)

__version__ = "1.0.0"

DEFAULT_MODELS_DIR = get_default_models_dir()

_INFER_EXPORTS = {
    "AeroMoE_NetPredictor",
    "CST_Engine",
    "UnifiedAeroMoE_NetNP",
    "analyze_xpoint_geometry",
    "apply_flap_deflection",
    "build_55d_features",
    "export_solution",
    "extract_airfoil_dna",
    "generate_cst_coords",
    "generate_naca_coords",
    "make_curvature_panels",
    "plot_polar_dashboard",
    "plot_single_point_dashboard",
    "plot_solution",
    "print_solution_report",
    "sanitize_coords",
}

_SUPER_EXPORTS = {
    "AeroMoE_NetSuperPredictorNP",
    "NumPyAeroMoE_NetOptimizer",
}

_PREDICTOR_CACHE: Dict[Tuple[str, str, str, bool], Any] = {}


def __getattr__(name: str) -> Any:
    if name in _INFER_EXPORTS:
        mod = importlib.import_module("AeroMoE_Net_infer_np")
        return getattr(mod, name)
    if name in _SUPER_EXPORTS:
        mod = importlib.import_module("AeroMoE_Net_super_engine_np")
        return getattr(mod, name)
    raise AttributeError(f"module 'aeromoe_net' has no attribute {name!r}")


def __dir__() -> List[str]:
    return sorted(__all__)


def _get_cached_predictor(
    model_size: Union[int, str],
    models_dir: Optional[str],
    use_super_engine: bool,
) -> Any:
    m_type = validate_model_spec(model_size)
    resolved_dir = models_dir if models_dir is not None else get_default_models_dir()
    key = (m_type, resolved_dir, bool(use_super_engine))
    if key not in _PREDICTOR_CACHE:
        if use_super_engine:
            super_mod = importlib.import_module("AeroMoE_Net_super_engine_np")
            _PREDICTOR_CACHE[key] = super_mod.AeroMoE_NetSuperPredictorNP(
                model_type=m_type, models_dir=resolved_dir
            )
        else:
            infer_mod = importlib.import_module("AeroMoE_Net_infer_np")
            _PREDICTOR_CACHE[key] = infer_mod.AeroMoE_NetPredictor(
                model_type=m_type, models_dir=resolved_dir
            )
    return _PREDICTOR_CACHE[key]


def get_aero_from_coordinates(
    coordinates: np.ndarray,
    alpha: Union[float, List[float], np.ndarray] = 0.0,
    Re: float = 1.0e6,
    Mach: float = 0.0,
    n_crit: float = 9.0,
    xtr_upper: float = 1.0,
    xtr_lower: float = 1.0,
    model_size: Union[int, str] = "ensemble",
    flap_hinge_x: Optional[float] = None,
    flap_deflection_deg: float = 0.0,
    flap_blend_zone: float = 0.02,
    use_super_engine: bool = True,
    enforce_symmetry: bool = True,
    include_360_deg_effects: bool = True,
    include_transonic_wave_drag: bool = True,
    models_dir: Optional[str] = None,
) -> dict:
    """
    Evaluate airfoil aerodynamics and 64-node boundary-layer profiles from raw coordinates.

    Mirrors NeuralFoil's ``get_aero_from_coordinates`` calling style while returning
    AeroMoE_Net's full scalar, uncertainty, and 64-node boundary-layer dictionary.
    """
    coords_valid = validate_coords_array(coordinates)
    predictor = _get_cached_predictor(model_size, models_dir, use_super_engine)
    return predictor.solve(
        alpha=alpha,
        Re=Re,
        Mach=Mach,
        Ncrit=n_crit,
        xtr_up=xtr_upper,
        xtr_lo=xtr_lower,
        coords=coords_valid,
        flap_hinge_x=flap_hinge_x,
        flap_deflection_deg=flap_deflection_deg,
        flap_blend_zone=flap_blend_zone,
        enforce_symmetry=enforce_symmetry,
        include_360_deg_effects=include_360_deg_effects,
        include_transonic_wave_drag=include_transonic_wave_drag,
    )


def get_aero_from_naca(
    naca: str = "2412",
    alpha: Union[float, List[float], np.ndarray] = 0.0,
    Re: float = 1.0e6,
    Mach: float = 0.0,
    n_crit: float = 9.0,
    xtr_upper: float = 1.0,
    xtr_lower: float = 1.0,
    model_size: Union[int, str] = "ensemble",
    flap_hinge_x: Optional[float] = None,
    flap_deflection_deg: float = 0.0,
    flap_blend_zone: float = 0.02,
    use_super_engine: bool = True,
    enforce_symmetry: bool = True,
    include_360_deg_effects: bool = True,
    include_transonic_wave_drag: bool = True,
    models_dir: Optional[str] = None,
) -> dict:
    """Evaluate airfoil aerodynamics and 64-node boundary layer from a 4/5-digit NACA code."""
    naca_clean = validate_naca_code(naca)
    predictor = _get_cached_predictor(model_size, models_dir, use_super_engine)
    return predictor.solve(
        alpha=alpha,
        Re=Re,
        Mach=Mach,
        Ncrit=n_crit,
        xtr_up=xtr_upper,
        xtr_lo=xtr_lower,
        naca=naca_clean,
        flap_hinge_x=flap_hinge_x,
        flap_deflection_deg=flap_deflection_deg,
        flap_blend_zone=flap_blend_zone,
        enforce_symmetry=enforce_symmetry,
        include_360_deg_effects=include_360_deg_effects,
        include_transonic_wave_drag=include_transonic_wave_drag,
    )


def get_aero_from_dat(
    coord_file: str,
    alpha: Union[float, List[float], np.ndarray] = 0.0,
    Re: float = 1.0e6,
    Mach: float = 0.0,
    n_crit: float = 9.0,
    xtr_upper: float = 1.0,
    xtr_lower: float = 1.0,
    model_size: Union[int, str] = "ensemble",
    flap_hinge_x: Optional[float] = None,
    flap_deflection_deg: float = 0.0,
    flap_blend_zone: float = 0.02,
    use_super_engine: bool = True,
    enforce_symmetry: bool = True,
    include_360_deg_effects: bool = True,
    include_transonic_wave_drag: bool = True,
    models_dir: Optional[str] = None,
) -> dict:
    """Evaluate airfoil aerodynamics and 64-node boundary layer from a Selig/Lednicer .dat file."""
    validate_dat_file(coord_file)
    predictor = _get_cached_predictor(model_size, models_dir, use_super_engine)
    return predictor.solve(
        alpha=alpha,
        Re=Re,
        Mach=Mach,
        Ncrit=n_crit,
        xtr_up=xtr_upper,
        xtr_lo=xtr_lower,
        coord_file=coord_file,
        flap_hinge_x=flap_hinge_x,
        flap_deflection_deg=flap_deflection_deg,
        flap_blend_zone=flap_blend_zone,
        enforce_symmetry=enforce_symmetry,
        include_360_deg_effects=include_360_deg_effects,
        include_transonic_wave_drag=include_transonic_wave_drag,
    )


__all__ = [
    "__version__",
    "DEFAULT_MODELS_DIR",
    "AeroMoEValidationError",
    "AeroMoE_NetPredictor",
    "AeroMoE_NetSuperPredictorNP",
    "NumPyAeroMoE_NetOptimizer",
    "UnifiedAeroMoE_NetNP",
    "CST_Engine",
    "get_default_models_dir",
    "get_aero_from_coordinates",
    "get_aero_from_naca",
    "get_aero_from_dat",
    "extract_airfoil_dna",
    "generate_naca_coords",
    "generate_cst_coords",
    "sanitize_coords",
    "analyze_xpoint_geometry",
    "apply_flap_deflection",
    "make_curvature_panels",
    "build_55d_features",
    "print_solution_report",
    "export_solution",
    "plot_solution",
    "plot_single_point_dashboard",
    "plot_polar_dashboard",
    "validate_naca_code",
    "validate_dat_file",
    "validate_coords_array",
    "validate_cst_weights",
    "validate_flap_params",
    "validate_npanel",
    "validate_model_spec",
    "validate_flow_conditions",
    "validate_optimizer_config",
    "validate_run_config",
    "prompt_interactive_config",
]
