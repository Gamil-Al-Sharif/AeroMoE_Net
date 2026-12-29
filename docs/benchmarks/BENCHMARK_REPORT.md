# AeroMoE_Net Benchmark & Verification Report

- **Converged Airfoils Evaluated:** 30 / 31 (532 XFOIL-converged operating points)
- **Skipped Non-Converged Airfoils:** sd5060_selig
- **Ensemble Global Parity ($R^2$):** $C_l = 0.99729$ | $\log_{10} C_d = 0.97657$ | $C_m = 0.99557$

## 1. Model Specifications
| Model | Width (`d_model`) | Parameters | Export `.npz` (MB) | Ensemble Weight |
| :--- | :---: | :---: | :---: | :---: |
| AeroMoE_Net-128 | `128` | 735,518 | 2.82 | 1.00 |
| AeroMoE_Net-256 | `256` | 2,271,006 | 8.68 | 1.00 |
| AeroMoE_Net-512 | `512` | 7,799,582 | 29.77 | 1.00 |
| AeroMoE_Net-Ensemble | `128+256+512` | 10,806,106 | 41.27 | 0.20 / 0.30 / 0.50 |

## 2. Global Accuracy & Speedup vs. XFOIL 6.99 (Converged Airfoils)
| Solver / Model | $C_l$ MAE | $C_d$ MAE (Counts) | $\log_{10} C_d$ MAE | $C_m$ MAE | $X_{tr,u}$ MAE | Polar Runtime (ms) | Speedup vs. XFOIL |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| AeroMoE d=128 | 0.0507 | 8.21 | 0.0305 | 0.0077 | 0.0325 | 21.19 | **101×** |
| AeroMoE d=256 | 0.0264 | 8.33 | 0.0266 | 0.0049 | 0.0323 | 22.80 | **94×** |
| AeroMoE d=512 | 0.0210 | 7.08 | 0.0224 | 0.0033 | 0.0306 | 26.37 | **81×** |
| **AeroMoE Ensemble** | 0.0223 | 6.99 | 0.0227 | 0.0039 | 0.0305 | 48.03 | **44×** |
| NeuralFoil (xxxlarge) | 0.0541 | 12.25 | 0.0354 | 0.0109 | 0.0383 | 17.45 | **122×** |
| XFOIL 6.99 (Reference) | 0.0000 | 0.00 | 0.0000 | 0.0000 | 0.0000 | 2136.2 | 1× |

## 3. Multi-Regime Benchmark Breakdown
| Regime | $Re$ | Mach | $N_{crit}$ | Trip (U/L) | Conv. Pts | Ens $C_l$ MAE | Ens $C_d$ (cnt) | Ens $C_m$ MAE | NF $C_l$ MAE | Speedup |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Low-Re UAV (Re=2e5, M=0.05) | 2.0e+05 | 0.05 | 9.0 | 1.00/1.00 | 78 | 0.0423 | 27.96 | 0.0064 | 0.1375 | 75× |
| Laminar Glider (Re=1e6, M=0.10, Ncrit=11) | 1.0e+06 | 0.10 | 11.0 | 1.00/1.00 | 103 | 0.0240 | 14.50 | 0.0040 | 0.0689 | 63× |
| Subsonic Cruise (Re=2e6, M=0.15) | 2.0e+06 | 0.15 | 9.0 | 1.00/1.00 | 106 | 0.0227 | 8.79 | 0.0036 | 0.0627 | 44× |
| High-Re Compressible (Re=6e6, M=0.50) | 6.0e+06 | 0.50 | 9.0 | 1.00/1.00 | 65 | 0.0246 | 8.28 | 0.0031 | 0.0952 | 43× |
| Forced Trip / Rough (Re=3e6, M=0.20, Xtr=0.05/0.10) | 3.0e+06 | 0.20 | 5.0 | 0.05/0.10 | 110 | 0.0230 | 10.30 | 0.0028 | 0.0617 | 15× |

## 4. 64-Node Boundary-Layer Fidelity (vs. XFOIL Dump)
| Model | $C_p$ MAE | $|U_e/V_\infty|$ MAE | Shape Factor $H$ MAE | $\theta$ MAE (% c) | $\delta^*$ MAE (% c) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **AeroMoE Ensemble** | 0.0399 | 0.0167 | 0.1355 | 0.0092 | 0.0337 |
| AeroMoE d=512 | 0.0408 | 0.0171 | 0.1330 | 0.0106 | 0.0346 |
| NeuralFoil (xxxlarge) | 0.1089 | 0.0540 | 0.2007 | 0.0102 | 0.0567 |
