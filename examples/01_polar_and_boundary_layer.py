#!/usr/bin/env python3
"""Example 1: Single-point boundary-layer prediction and polar sweep in pure NumPy."""

from pathlib import Path
import sys

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from AeroMoE_Net_infer_np import AeroMoE_NetPredictor, print_solution_report


def main() -> None:
    predictor = AeroMoE_NetPredictor(
        model_type="ensemble",
        models_dir=str(REPO_ROOT / "Models"),
    )

    # 1. Single-point 64-node boundary-layer analysis on NACA 4412
    single = predictor.solve(alpha=6.0, Re=2.0e6, Mach=0.15, Ncrit=9.0, naca="4412")
    print_solution_report(single)

    # 2. Polar sweep on a real-world .dat file from ./airfoils/
    dat_path = REPO_ROOT / "airfoils" / "SG6040.dat"
    alphas = np.arange(-4.0, 12.5, 2.0, dtype=np.float32)
    polar = predictor.solve(alpha=alphas, Re=2.0e6, Mach=0.15, Ncrit=9.0, coord_file=str(dat_path))
    print_solution_report(polar)


if __name__ == "__main__":
    main()
