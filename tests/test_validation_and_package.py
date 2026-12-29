#!/usr/bin/env python3
"""Tests for the AeroMoE_Net Input Validation Engine and NeuralFoil-style package API."""

from pathlib import Path
import numpy as np
import pytest

import aeromoe_net as am
from aeromoe_net.validation import AeroMoEValidationError


def test_validation_naca_codes() -> None:
    assert am.validate_naca_code(" 2412 ") == "2412"
    assert am.validate_naca_code("23012") == "23012"

    for bad in ("", "241", "123456", "abcd", "20012", "26012", "23112", None, True):
        with pytest.raises(AeroMoEValidationError):
            am.validate_naca_code(bad)
        with pytest.raises(AeroMoEValidationError):
            am.generate_naca_coords(bad)  # type: ignore[arg-type]


def test_validation_dat_files_and_coords_arrays(tmp_path: Path) -> None:
    empty_dat = tmp_path / "empty.dat"
    empty_dat.write_text("Header only\n# comment\n")
    with pytest.raises(AeroMoEValidationError):
        am.extract_airfoil_dna(coord_file=str(empty_dat))

    degenerate_dat = tmp_path / "zero_span.dat"
    degenerate_dat.write_text("Zero span\n0.5 0.1\n0.5 0.2\n0.5 -0.1\n0.5 -0.2\n")
    with pytest.raises(AeroMoEValidationError, match="zero chord span"):
        am.extract_airfoil_dna(coord_file=str(degenerate_dat))

    with pytest.raises(FileNotFoundError):
        am.extract_airfoil_dna(coord_file=str(tmp_path / "missing.dat"))

    with pytest.raises(AeroMoEValidationError):
        am.validate_coords_array(np.array([1.0, 2.0, 3.0]))
    with pytest.raises(AeroMoEValidationError):
        am.validate_coords_array(np.array([[1.0, 0.0, 1.0], [0.0, 0.1, 0.0]]))
    with pytest.raises(AeroMoEValidationError):
        am.validate_coords_array(np.array([[1.0, 0.5, np.nan, 1.0], [0.0, 0.1, -0.1, 0.0]]))


def test_validation_cst_flap_flow_model_and_optimizer() -> None:
    with pytest.raises(AeroMoEValidationError):
        am.validate_cst_weights([0.1, 0.2, 0.3])
    bad_te = np.zeros(18, dtype=np.float32)
    bad_te[17] = -0.05
    with pytest.raises(AeroMoEValidationError):
        am.validate_cst_weights(bad_te)

    with pytest.raises(AeroMoEValidationError):
        am.validate_flap_params(0.0, 5.0, None, 0.02)
    with pytest.raises(AeroMoEValidationError):
        am.validate_flap_params(1.2, 5.0, None, 0.02)
    with pytest.raises(AeroMoEValidationError):
        am.validate_flap_params(0.8, 75.0, None, 0.02)
    with pytest.raises(AeroMoEValidationError):
        am.validate_flap_params(0.8, 5.0, None, -0.1)

    with pytest.raises(AeroMoEValidationError):
        am.validate_model_spec("999")
    with pytest.raises(AeroMoEValidationError):
        am.validate_model_spec(True)

    with pytest.raises(AeroMoEValidationError):
        am.validate_flow_conditions(np.nan, 1e6, 0.15, 9.0, 1.0, 1.0)
    with pytest.raises(AeroMoEValidationError):
        am.validate_flow_conditions(4.0, -100.0, 0.15, 9.0, 1.0, 1.0)
    with pytest.raises(AeroMoEValidationError):
        am.validate_flow_conditions(4.0, 1e6, -0.1, 9.0, 1.0, 1.0)
    with pytest.raises(AeroMoEValidationError):
        am.validate_flow_conditions(4.0, 1e6, 0.15, -1.0, 1.0, 1.0)
    with pytest.raises(AeroMoEValidationError):
        am.validate_flow_conditions(4.0, 1e6, 0.15, 9.0, 1.2, 1.0)

    with pytest.raises(AeroMoEValidationError):
        am.validate_optimizer_config("2412", (0.6, 0.8), (1.0,), 1e6, 0.1, -0.13, 0.33, 0.12, 0.9, 0.014, 10, 0.002)
    with pytest.raises(AeroMoEValidationError):
        am.validate_optimizer_config("2412", (0.6,), (1.0,), 1e6, 1.0, -0.13, 0.33, 0.12, 0.9, 0.014, 10, 0.002)
    with pytest.raises(AeroMoEValidationError):
        am.validate_optimizer_config("2412", (0.6,), (1.0,), 1e6, 0.1, -0.13, 1.1, 0.12, 0.9, 0.014, 10, 0.002)
    with pytest.raises(AeroMoEValidationError):
        am.validate_optimizer_config("2412", (0.6,), (1.0,), 1e6, 0.1, -0.13, 0.33, 0.12, 0.9, 0.014, 0, 0.002)


def test_validate_run_config_and_interactive_wizard(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = am.validate_run_config({
        "model": 128,
        "naca": "4412",
        "alpha": [0.0, 4.0],
        "Re": 2e6,
        "Mach": 0.15,
    })
    assert cfg["model"] == "128"
    assert cfg["naca"] == "4412"
    assert len(cfg["alpha"]) == 2

    responses = iter(["128", "naca", "4412", "2.0", "2e6", "0.15", "9.0", "1.0", "1.0", "none"])
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(responses))
    wiz = am.prompt_interactive_config(am.DEFAULT_MODELS_DIR)
    assert wiz["model"] == "128"
    assert wiz["naca"] == "4412"
    assert wiz["alpha"][0] == pytest.approx(2.0)


def test_neuralfoil_style_top_level_package_api(project_root: Path) -> None:
    coords = am.generate_naca_coords("4412").T  # (N, 2) Selig-style orientation
    r_coords = am.get_aero_from_coordinates(
        coordinates=coords, alpha=[0.0, 4.0], Re=2.0e6, Mach=0.15, model_size="128"
    )
    r_naca = am.get_aero_from_naca(
        naca="4412", alpha=[0.0, 4.0], Re=2.0e6, Mach=0.15, model_size="128"
    )
    np.testing.assert_allclose(r_coords["Cl"], r_naca["Cl"], atol=1e-5)
    np.testing.assert_allclose(r_coords["Cd"], r_naca["Cd"], rtol=1e-5)

    dat_file = project_root / "airfoils" / "SG6040.dat"
    r_dat = am.get_aero_from_dat(
        coord_file=str(dat_file), alpha=4.0, Re=2.0e6, Mach=0.15, model_size="128"
    )
    assert 0.7 < r_dat["Cl"][0] < 1.1
    assert r_dat["Cd_counts"][0] > 20.0
