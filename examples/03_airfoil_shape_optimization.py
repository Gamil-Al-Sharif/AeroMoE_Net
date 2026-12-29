#!/usr/bin/env python3
"""Example 3: Pure-NumPy Float64 Central-Difference Airfoil Shape Optimization."""

from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from AeroMoE_Net_super_engine_np import (
    AeroMoE_NetSuperPredictorNP,
    NumPyAeroMoE_NetOptimizer,
)


def main() -> None:
    super_pred = AeroMoE_NetSuperPredictorNP(
        model_type="512",
        models_dir=str(REPO_ROOT / "Models"),
    )
    optimizer = NumPyAeroMoE_NetOptimizer(super_pred)

    res = optimizer.optimize_airfoil(
        init_naca="4412",
        target_cls=(0.6, 0.8, 1.0, 1.2),
        cl_weights=(5.0, 7.0, 9.0, 10.0),
        Re_base=1.0e6,
        Mach=0.10,
        cm_min=-0.133,
        main_spar_xc=0.33,
        main_spar_tc=0.120,
        rear_spar_xc=0.90,
        rear_spar_tc=0.014,
        steps=150,
        lr=0.0025,
    )

    print(f"Optimization finished in {res['elapsed_s']:.2f} s")
    print(f"Main spar t/c @ x/c=0.33 : {res['main_spar_tc']:.4f} (min >= 0.1200)")
    print(f"Rear spar t/c @ x/c=0.90 : {res['rear_spar_tc']:.4f} (min >= 0.0140)")
    print("-" * 68)
    print(f"{'Target Cl':>10} | {'Achieved Cl':>12} | {'Alpha (deg)':>12} | {'Cd (counts)':>12} | {'Cm':>10}")
    print("-" * 68)
    for tgt, cl, a_deg, cd, cm in zip(
        res["target_cls"],
        res["achieved_cls"],
        res["alphas_opt"],
        res["achieved_cds"],
        res["achieved_cms"],
    ):
        print(f"{tgt:10.3f} | {cl:12.4f} | {a_deg:12.2f} | {cd * 1e4:12.2f} | {cm:+10.4f}")


if __name__ == "__main__":
    main()
