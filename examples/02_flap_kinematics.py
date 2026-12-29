#!/usr/bin/env python3
"""Example 2: Trailing-edge flap kinematics and hinge-moment evaluation."""

from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from AeroMoE_Net_infer_np import AeroMoE_NetPredictor


def main() -> None:
    predictor = AeroMoE_NetPredictor(
        model_type="512",
        models_dir=str(REPO_ROOT / "Models"),
    )

    print("NACA 4412 Trailing-Edge Flap Sweep (x_hinge = 0.80, alpha = 2.0 deg, Re = 2e6, M = 0.15)")
    print("-" * 78)
    print(f"{'Deflection (deg)':>16} | {'Cl':>10} | {'Cd (counts)':>12} | {'Cm':>10} | {'Ch (hinge)':>12}")
    print("-" * 78)

    for eta_deg in (-10.0, -5.0, 0.0, 5.0, 10.0):
        res = predictor.solve(
            alpha=2.0,
            Re=2.0e6,
            Mach=0.15,
            naca="4412",
            flap_hinge_x=0.80,
            flap_deflection_deg=eta_deg,
            flap_blend_zone=0.02,
        )
        print(
            f"{eta_deg:+16.1f} | {res['Cl'][0]:10.4f} | {res['Cd_counts'][0]:12.2f} "
            f"| {res['Cm'][0]:+10.4f} | {res['Ch'][0]:+12.5f}"
        )

    print("\nSample .dat airfoils from ./airfoils/ (alpha = 4.0 deg, Re = 2e6, M = 0.15):")
    for fname in ("SG833_14_selig.dat", "fx78k161.dat", "naca6412rev_selig.dat"):
        res_dat = predictor.solve(
            alpha=4.0,
            Re=2.0e6,
            Mach=0.15,
            coord_file=str(REPO_ROOT / "airfoils" / fname),
        )
        print(
            f"  {fname:26s} -> Cl={res_dat['Cl'][0]:.4f}, "
            f"Cd={res_dat['Cd_counts'][0]:.1f} cnt, Cm={res_dat['Cm'][0]:+.4f}"
        )


if __name__ == "__main__":
    main()
