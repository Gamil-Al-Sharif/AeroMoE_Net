<div align="center">

# AeroMoE_Net

**100% Pure-NumPy, PyTorch-Free Physics-Gated Mixture-of-Experts Aerodynamic Solver, 64-Node Boundary-Layer Predictor & Shape Optimizer**

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Runtime: Pure NumPy](https://img.shields.io/badge/Runtime-Pure%20NumPy%20%2B%20SciPy-013243?logo=numpy&logoColor=white)](https://numpy.org/)
[![Zero PyTorch](https://img.shields.io/badge/PyTorch-Zero%20Dependency-EE4C2C)](#why-aeromoe_net)
[![CI](https://github.com/Gamil-Al-Sharif/AeroMoE_Net/actions/workflows/ci.yml/badge.svg)](https://github.com/Gamil-Al-Sharif/AeroMoE_Net/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![XFOIL Parity](https://img.shields.io/badge/XFOIL%206.99%20Parity-R%C2%B2%20%3D%200.9973%20(Cl)-crimson)](#performance-proof-vs-xfoil-699--neuralfoil)

*Sub-millisecond airfoil polars, full 64-node compressible boundary-layer distributions, epistemic uncertainty ($\pm 1\sigma$), trailing-edge flap kinematics, transonic & $360^\circ$ post-stall fusion, and float64 central-difference shape optimization — running strictly on NumPy + SciPy.*

[Features](#why-aeromoe_net) • [Architecture](#architecture--physics-pipeline) • [Performance Proof](#performance-proof-vs-xfoil-699--neuralfoil) • [Installation](#installation) • [Quickstart](#quickstart) • [Shape Optimization](#7-pure-numpy-float64-shape-optimization-xfoil-verified) • [Citation](#citation)

</div>

---

<table>
  <tr>
    <td align="center" width="50%">
      <img src="docs/images/dashboard_single_point_moe.png" alt="Single-Point Aerodynamic & MoE Routing Dashboard" width="100%"/>
      <br/><sub><b>Single-Point 64-Node Boundary-Layer & Physics-Gated MoE Routing Dashboard</b> (NACA 4412, &alpha;=6&deg;, Re=2&times;10<sup>6</sup>)</sub>
    </td>
    <td align="center" width="50%">
      <img src="docs/images/dashboard_polar_uncertainty.png" alt="Polar Sweep Dashboard with Epistemic Uncertainty" width="100%"/>
      <br/><sub><b>Polar Sweep Dashboard with &plusmn;1&sigma; Epistemic Uncertainty & Drag Decomposition</b> (NACA 4412, Max L/D = 153.8)</sub>
    </td>
  </tr>
</table>

---

## Why AeroMoE_Net?

`AeroMoE_Net` delivers near-XFOIL aerodynamic and boundary-layer fidelity without iterative panel-solver convergence failures and without heavyweight deep-learning frameworks at inference or optimization time.

| Capability | **AeroMoE_Net** (`Pure NumPy`) | **XFOIL 6.99** | **NeuralFoil** (`xxxlarge`) |
| :--- | :---: | :---: | :---: |
| **Runtime Dependencies** | **NumPy + SciPy + Matplotlib** | Compiled Fortran Binary | NumPy / CasADi |
| **Zero Convergence Failures** | **Yes** (`100%` finite outputs) | No (`532/570` points; `sd5060` skipped) | Yes |
| **Mean Polar Speedup vs. XFOIL** | **44× – 101×** (`21.2 – 48.0 ms`) | 1× (`2,136 ms` mean) | 122× (`17.5 ms`) |
| **30-Airfoil $C_l$ MAE vs. XFOIL** | **0.0210** (`d=512`) / **0.0223** (`Ens`) | Reference | 0.0541 |
| **30-Airfoil $C_d$ MAE (Counts)** | **6.99** (`Ens`) / **7.08** (`d=512`) | Reference | 12.25 |
| **64-Node BL Profiles ($C_p, U_e, H, \theta, \delta^*, C_f$)** | **Yes** (64 cosine nodes, $C_p$ MAE `0.0399`) | Yes (Reference) | 32-node (`Cp` MAE `0.1089`) |
| **Epistemic Uncertainty ($\pm 1\sigma$)** | **Yes** (learned log-variance + ensemble) | No | Analysis confidence |
| **Flap Kinematics & Hinge Moment ($C_h$)** | **Yes** (quintic blend + integrated $C_h$) | Yes (`GDES FLAP`) | Via geometry input |
| **Transonic ($M_{\text{crit}}, M_{dd}$) & $360^\circ$ Post-Stall** | **Yes** (`AeroMoE_NetSuperPredictorNP`) | Subsonic only | Built-in |
| **PyTorch-Free Shape Optimizer** | **Yes** (batched `float64` central-diff Adam) | Manual scripting | Via AeroSandbox |

---

## Architecture & Physics Pipeline

```mermaid
flowchart LR
    A["Input Airfoil\n(NACA / .dat / coords / CST-18\n+ Optional Flap η)"] --> B["Curvature-Clustered\n160-Panel Geometry &\nTwo-Stage Orthogonal CST"]
    B --> C["55D Physics Feature Vector\n18 CST + 13 Flow/Geo\n+ 15 Compressibility/Transition\n+ 9 Expert Scaling Terms"]
    C --> D["Three-Regime Canonical\nSymmetry Involution\n(Symmetric / Inverted / Upright)"]
    D --> E["3×4 Physics-Gated MoE Trunk\n(LayerNorm + SiLU + Softmax Router\nwith Residual Connections)"]
    E --> F["Dual Scalar Head\n6 Means + 6 Log-Variances\n(Cl, log10 Cd, Cm, Xtr_u, Xtr_l)"]
    E --> G["64-Node BL Spatial Decoder\nCosine Grid + Soft Xtr Mask\n+ 2× Depthwise-Sep Conv1D"]
    G --> H["Physics Post-Processing\nKarman-Tsien Cp, Cf, Cdf/Cdp,\nCh, Laitone/Korn Wave Drag,\n360° Post-Stall Fusion"]
```

### Model Family & Specifications

| Model | Width (`d_model`) | Parameters | Weights File (`.npz`) | Size | Ensemble Weight | Batch=1 Latency | Peak Throughput (`B=32`) |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: |
| **`AeroMoE_Net-128`** | `128` | 735,518 | `export_AeroMoE_Net_master_128.npz` | 2.82 MB | `1.00` (`0.20` in ens.) | 1.22 ms | **2,259 evals/s** |
| **`AeroMoE_Net-256`** | `256` | 2,271,006 | `export_AeroMoE_Net_master_256.npz` | 8.68 MB | `1.00` (`0.30` in ens.) | 2.32 ms | **2,124 evals/s** |
| **`AeroMoE_Net-512`** | `512` | 7,799,582 | `export_AeroMoE_Net_master_512.npz` | 29.77 MB | `1.00` (`0.50` in ens.) | 4.70 ms | **1,641 evals/s** |
| **`AeroMoE_Net-Ensemble`** | `128+256+512` | 10,806,106 | `128 + 256 + 512` | 41.27 MB | `0.20 / 0.30 / 0.50` | 7.87 ms | **685 evals/s** |

> Only the production Pure-NumPy `.npz` checkpoints (`export_AeroMoE_Net_master_{128,256,512}.npz`) and [`AeroMoE_Net_unified_scalers.npz`](Models/AeroMoE_Net_unified_scalers.npz) are shipped in [`Models/`](Models/) to keep repository and wheel footprint compact (~41.3 MB total).

---

## Performance Proof vs. XFOIL 6.99 & NeuralFoil

All metrics and plots below are measured directly by [`scripts/generate_readme_assets2.py`](scripts/generate_readme_assets2.py) and stored verbatim in [`docs/benchmarks/benchmark_results.json`](docs/benchmarks/benchmark_results.json), [`docs/benchmarks/per_airfoil_summary.csv`](docs/benchmarks/per_airfoil_summary.csv), and [`docs/benchmarks/BENCHMARK_REPORT.md`](docs/benchmarks/BENCHMARK_REPORT.md).

### 1. Global Accuracy & Speedup Across 30 Converged Airfoils

Evaluated across **31 diverse airfoils** (canonical `NACA 0021, 4412, 7412, 8412` + 27 library airfoils in [`airfoils/`](airfoils/), including Wortmann FX, Selig, NACA 4/5/9-digit, Althaus, and inverted `naca6412rev_selig`) over $\alpha \in [-6^\circ, +12^\circ]$ ($\Delta\alpha = 1^\circ$, $Re = 2.0 \times 10^6$, $M = 0.15$, $N_{crit} = 9.0$). **30 / 31 airfoils** (532 operating points) converged in XFOIL 6.99 (`sd5060_selig` converged only 7/19 points and was excluded by the convergence gate).

| Solver / Model | $C_l$ MAE | $C_d$ MAE (Counts) | $\log_{10} C_d$ MAE | $C_m$ MAE | $X_{tr,u}$ MAE ($x/c$) | Polar Runtime (ms) | Speedup vs. XFOIL |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `AeroMoE d=128` | 0.0507 | 8.21 | 0.0305 | 0.0077 | 0.0325 | 21.19 ms | **101×** |
| `AeroMoE d=256` | 0.0264 | 8.33 | 0.0266 | 0.0049 | 0.0323 | 22.80 ms | **94×** |
| **`AeroMoE d=512`** | **0.0210** | 7.08 | **0.0224** | **0.0033** | 0.0306 | 26.37 ms | **81×** |
| **`AeroMoE Ensemble`** | 0.0223 | **6.99** | 0.0227 | 0.0039 | **0.0305** | 48.03 ms | **44×** |
| `NeuralFoil (xxxlarge)` | 0.0541 | 12.25 | 0.0354 | 0.0109 | 0.0383 | 17.45 ms | **122×** |
| `XFOIL 6.99` *(Ground Truth)* | 0.0000 | 0.00 | 0.0000 | 0.0000 | 0.0000 | 2,136.2 ms | 1× |

**Global Ensemble Parity ($R^2$ across 532 XFOIL-converged points):** $C_l = \mathbf{0.99729}$ | $\log_{10} C_d = \mathbf{0.97657}$ | $C_m = \mathbf{0.99557}$.

<table>
  <tr>
    <td align="center" width="50%">
      <img src="docs/images/benchmark_accuracy_comparison.png" alt="30-Airfoil Accuracy Comparison" width="100%"/>
      <br/><sub><b>Aggregate MAE Comparison</b> across 30 converged airfoils (532 points)</sub>
    </td>
    <td align="center" width="50%">
      <img src="docs/images/benchmark_parity_and_errors.png" alt="Global XFOIL Parity and Per-Airfoil Cl Ranking" width="100%"/>
      <br/><sub><b>Global XFOIL Parity ($R^2$) & Per-Airfoil $C_l$ MAE Ranking</b></sub>
    </td>
  </tr>
</table>

<p align="center">
  <img src="docs/images/benchmark_speed_scaling.png" alt="Speedup vs XFOIL and CPU Batch Scaling" width="92%"/>
  <br/><sub><b>Left:</b> Mean wall-clock polar runtime vs. XFOIL 6.99. <b>Right:</b> Pure-NumPy CPU throughput scaling across batch sizes B = 1 to 2,048.</sub>
</p>

<details>
<summary><b>View Pure-NumPy CPU Batch Latency & Throughput Scaling Table (B = 1 to 2,048)</b></summary>

| Batch Size | `d=128` ms (eval/s) | `d=256` ms (eval/s) | `d=512` ms (eval/s) | `Ensemble` ms (eval/s) |
| :---: | :---: | :---: | :---: | :---: |
| `1` | 1.22 ms (823 /s) | 2.32 ms (431 /s) | 4.70 ms (213 /s) | 7.87 ms (127 /s) |
| `8` | 4.75 ms (1,685 /s) | 6.82 ms (1,174 /s) | 10.13 ms (789 /s) | 22.03 ms (363 /s) |
| `32` | 14.17 ms (**2,259 /s**) | 15.07 ms (**2,124 /s**) | 19.50 ms (**1,641 /s**) | 46.74 ms (**685 /s**) |
| `128` | 66.41 ms (1,927 /s) | 68.59 ms (1,866 /s) | 87.87 ms (1,457 /s) | 221.89 ms (577 /s) |
| `512` | 257.57 ms (1,988 /s) | 275.79 ms (1,856 /s) | 344.11 ms (1,488 /s) | 882.30 ms (580 /s) |
| `1024` | 518.47 ms (1,975 /s) | 593.64 ms (1,725 /s) | 674.12 ms (1,519 /s) | 1,775.69 ms (577 /s) |
| `2048` | 1,132.76 ms (1,808 /s) | 1,322.55 ms (1,549 /s) | 1,385.78 ms (1,478 /s) | 3,563.23 ms (575 /s) |

</details>

---

### 2. Multi-Regime Stress Benchmark (5 Flight Envelopes)

Tested across 6 diverse airfoils (`NACA 0021`, `NACA 4412`, `NACA 7412`, `NACA 8412`, `fx78k161`, `fx78k150`) spanning low-Reynolds UAVs, laminar sailplanes, subsonic cruise, high-Re compressible flow, and rough/forced-transition leading edges:

| Regime | $Re$ | $Mach$ | $N_{crit}$ | Trip ($U/L$) | Conv. Pts | `Ens` $C_l$ MAE | `NF` $C_l$ MAE | `Ens` $C_d$ (cnt) | `NF` $C_d$ (cnt) | `Ens` $C_m$ MAE | `NF` $C_m$ MAE | Speedup |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Low-Re UAV** | `2.0e5` | `0.05` | `9.0` | `1.00 / 1.00` | 78 | **0.0423** | 0.1375 | **27.96** | 45.44 | **0.0064** | 0.0149 | **75×** |
| **Laminar Glider** | `1.0e6` | `0.10` | `11.0` | `1.00 / 1.00` | 103 | **0.0240** | 0.0689 | **14.50** | 17.42 | **0.0040** | 0.0108 | **63×** |
| **Subsonic Cruise** | `2.0e6` | `0.15` | `9.0` | `1.00 / 1.00` | 106 | **0.0227** | 0.0627 | **8.79** | 12.60 | **0.0036** | 0.0129 | **44×** |
| **High-Re Compressible** | `6.0e6` | `0.50` | `9.0` | `1.00 / 1.00` | 65 | **0.0246** | 0.0952 | **8.28** | 26.61 | **0.0031** | 0.0190 | **43×** |
| **Forced Trip / Rough** | `3.0e6` | `0.20` | `5.0` | `0.05 / 0.10` | 110 | **0.0230** | 0.0617 | **10.30** | 14.91 | **0.0028** | 0.0123 | **15×** |

<table>
  <tr>
    <td align="center" width="50%">
      <img src="docs/images/benchmark_multi_regime_comparison.png" alt="5-Regime Multi-Parameter MAE Comparison" width="100%"/>
      <br/><sub><b>Multi-Regime Accuracy vs. NeuralFoil (xxxlarge)</b> across all 5 flight envelopes</sub>
    </td>
    <td align="center" width="50%">
      <img src="docs/images/benchmark_multi_regime_polars.png" alt="NACA 4412 Multi-Regime Physics Sensitivity vs XFOIL" width="100%"/>
      <br/><sub><b>NACA 4412 Physics Sensitivity Verification</b> (AeroMoE Ensemble lines vs. XFOIL markers)</sub>
    </td>
  </tr>
</table>

---

### 3. 64-Node Boundary-Layer Fidelity (vs. XFOIL 6.99 Dump)

Across all XFOIL boundary-layer dump profiles captured in the 30-airfoil benchmark, `AeroMoE_Net` predicts full 64-node cosine distributions with **2.7× lower $C_p$ error** and **3.2× lower edge-velocity $|U_e/V_\infty|$ error** than NeuralFoil, accurately resolving laminar separation bubbles and transition spikes in $H(x/c)$:

| Model | $C_p$ MAE | $|U_e/V_\infty|$ MAE | Shape Factor $H$ MAE | $\theta$ MAE (% chord) | $\delta^*$ MAE (% chord) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`AeroMoE Ensemble`** | **0.0399** | **0.0167** | 0.1355 | **0.0092** | **0.0337** |
| `AeroMoE d=512` | 0.0408 | 0.0171 | **0.1330** | 0.0106 | 0.0346 |
| `NeuralFoil (xxxlarge)` | 0.1089 | 0.0540 | 0.2007 | 0.0102 | 0.0567 |

<table>
  <tr>
    <td align="center" width="50%">
      <img src="docs/images/bl_cmp_naca_0021_alpha5.png" alt="NACA 0021 64-Node BL Comparison" width="100%"/>
      <br/><sub><b>NACA 0021 @ &alpha;=5&deg;</b> (Thick 21% symmetric profile)</sub>
    </td>
    <td align="center" width="50%">
      <img src="docs/images/bl_cmp_naca_4412_alpha6.png" alt="NACA 4412 64-Node BL Comparison" width="100%"/>
      <br/><sub><b>NACA 4412 @ &alpha;=6&deg;</b> (Classic cambered wing section)</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="docs/images/bl_cmp_naca_7412_alpha6.png" alt="NACA 7412 64-Node BL Comparison" width="100%"/>
      <br/><sub><b>NACA 7412 @ &alpha;=6&deg;</b> (High-camber laminar bubble capture)</sub>
    </td>
    <td align="center" width="50%">
      <img src="docs/images/bl_cmp_naca_8412_alpha6.png" alt="NACA 8412 64-Node BL Comparison" width="100%"/>
      <br/><sub><b>NACA 8412 @ &alpha;=6&deg;</b> (Extreme 8% camber suction peak & H-spike)</sub>
    </td>
  </tr>
</table>

---

### 4. Polar Comparison Gallery Across Airfoil Families

Side-by-side comparisons overlaying `AeroMoE d=128`, `d=256`, `d=512`, `Ensemble` (with $\pm 1\sigma$ uncertainty band), `NeuralFoil (xxxlarge)`, and `XFOIL 6.99` on the exact same 160-panel geometry:

<table>
  <tr>
    <td align="center" width="50%">
      <img src="docs/images/polar_cmp_naca_0021.png" alt="NACA 0021 Polar Comparison" width="100%"/>
      <br/><sub><b>NACA 0021</b> — Ens $C_l$ MAE: `0.0058` | $C_d$: `0.38 cnt` | 61&times; faster</sub>
    </td>
    <td align="center" width="50%">
      <img src="docs/images/polar_cmp_naca_4412.png" alt="NACA 4412 Polar Comparison" width="100%"/>
      <br/><sub><b>NACA 4412</b> — Ens $C_l$ MAE: `0.0129` | $C_d$: `2.39 cnt` | 23&times; faster</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="docs/images/polar_cmp_naca_7412.png" alt="NACA 7412 Polar Comparison" width="100%"/>
      <br/><sub><b>NACA 7412</b> — Ens $C_l$ MAE: `0.0064` vs. NF `0.1094` | $C_d$: `1.65 cnt`</sub>
    </td>
    <td align="center" width="50%">
      <img src="docs/images/polar_cmp_naca_8412.png" alt="NACA 8412 Polar Comparison" width="100%"/>
      <br/><sub><b>NACA 8412</b> — Ens $C_l$ MAE: `0.0289` vs. NF `0.1515` | 69&times; faster</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="docs/images/polar_cmp_fx78k150.png" alt="Wortmann FX 78-K-150 Polar Comparison" width="100%"/>
      <br/><sub><b>Wortmann FX 78-K-150</b> — Laminar bucket & transition knee</sub>
    </td>
    <td align="center" width="50%">
      <img src="docs/images/polar_cmp_fx78k161.png" alt="Wortmann FX 78-K-161 Polar Comparison" width="100%"/>
      <br/><sub><b>Wortmann FX 78-K-161</b> — Ens $C_l$ MAE: `0.0400` | $C_d$: `18.38 cnt`</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="docs/images/polar_cmp_sg833_14_selig.png" alt="SG833_14 Selig Polar Comparison" width="100%"/>
      <br/><sub><b>SG833_14 (Selig)</b> — Ens $C_l$ MAE: `0.0225` | $C_d$: `4.18 cnt`</sub>
    </td>
    <td align="center" width="50%">
      <img src="docs/images/polar_cmp_naca6412rev_selig.png" alt="Inverted NACA 6412rev Selig Polar Comparison" width="100%"/>
      <br/><sub><b>NACA 6412rev (Inverted Input)</b> — Ens $C_l$ MAE: `0.0116` | 102&times; faster</sub>
    </td>
  </tr>
</table>

<details>
<summary><b>View Full Per-Airfoil Verification Table (All 31 Airfoils @ Re=2e6, M=0.15)</b></summary>

| Airfoil | Category | Conv. | `Ens` $C_l$ MAE | `512` $C_l$ MAE | `NF` $C_l$ MAE | `Ens` $C_d$ (cnt) | `NF` $C_d$ (cnt) | `Ens` $C_m$ MAE | `NF` $C_m$ MAE | `Ens` ms | `XFOIL` ms |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `NACA_0021` | NACA | 16/19 | 0.00578 | 0.00407 | 0.00140 | **0.38** | 1.14 | **0.00085** | 0.00097 | 68.4 | 4,181.5 |
| `NACA_4412` | NACA | 19/19 | 0.01295 | 0.00430 | 0.00383 | 2.39 | 2.22 | 0.00234 | 0.00140 | 47.8 | 1,077.8 |
| `NACA_7412` | NACA | 19/19 | **0.00640** | 0.00887 | 0.10944 | **1.65** | 12.73 | **0.00062** | 0.02546 | 46.9 | 1,569.3 |
| `NACA_8412` | NACA | 18/19 | **0.02893** | 0.01954 | 0.15149 | **10.26** | 15.25 | **0.00507** | 0.02898 | 48.2 | 3,322.7 |
| `ah80140` | Library | 17/19 | 0.05012 | 0.05566 | 0.04969 | 17.92 | 13.77 | **0.00927** | 0.01167 | 44.7 | 2,195.1 |
| `fx78k150` | Library | 17/19 | **0.04413** | 0.06108 | 0.05639 | 20.69 | 17.74 | **0.00678** | 0.01082 | 45.4 | 1,092.5 |
| `fx78k161` | Library | 17/19 | **0.03998** | 0.04713 | 0.04598 | **18.38** | 26.90 | **0.00609** | 0.00812 | 44.6 | 2,134.1 |
| `naca0018_selig` | Library | 16/19 | 0.02229 | 0.01875 | 0.01030 | **6.73** | 15.07 | 0.00230 | 0.00182 | 66.2 | 4,870.3 |
| `naca0021_selig` | Library | 17/19 | **0.02554** | 0.02372 | 0.03155 | **10.29** | 20.90 | **0.00158** | 0.00471 | 67.2 | 3,056.5 |
| `naca0024_selig` | Library | 18/19 | 0.04264 | 0.04586 | 0.02784 | **8.24** | 13.93 | **0.00342** | 0.00399 | 66.1 | 878.1 |
| `naca5412` | Library | 19/19 | 0.01693 | **0.00430** | 0.00491 | 3.15 | 2.78 | 0.00320 | 0.00146 | 45.9 | 1,059.1 |
| `naca6412rev_selig` | Library | 16/19 | **0.01164** | 0.01405 | 0.01720 | **5.29** | 10.65 | **0.00183** | 0.00327 | 45.5 | 4,657.7 |
| `naca7412` | Library | 16/19 | **0.00706** | 0.00994 | 0.10946 | **1.46** | 16.90 | **0.00066** | 0.02136 | 44.4 | 4,914.7 |
| `naca7515` | Library | 17/19 | **0.00487** | **0.00370** | 0.00551 | **2.17** | 2.97 | 0.00181 | 0.00171 | 44.6 | 2,121.3 |
| `naca7718` | Library | 16/19 | 0.02598 | 0.02910 | 0.01521 | 10.26 | 7.05 | 0.00574 | 0.00343 | 44.9 | 3,097.6 |
| `naca8412` | Library | 18/19 | **0.03040** | 0.02020 | 0.14536 | **10.25** | 15.67 | **0.00515** | 0.02711 | 45.1 | 2,119.2 |
| `naca9412` | Library | 15/19 | **0.02527** | 0.02059 | 0.15921 | 8.63 | 7.50 | **0.00501** | 0.02900 | 44.8 | 4,663.3 |
| `naca9515` | Library | 18/19 | **0.01181** | 0.00906 | 0.35004 | **3.47** | 21.96 | **0.00300** | 0.06905 | 45.2 | 1,065.8 |
| `naca9618` | Library | 18/19 | 0.01578 | 0.01847 | 0.01438 | 13.18 | 8.26 | 0.00442 | 0.00381 | 44.6 | 975.9 |
| `naca9712` | Library | 19/19 | **0.03699** | 0.03775 | 0.23136 | **14.10** | 94.13 | **0.00907** | 0.05314 | 44.8 | 916.9 |
| `S3412` | Library | 18/19 | 0.01605 | 0.01338 | 0.00514 | 6.35 | 2.57 | 0.00283 | 0.00099 | 45.1 | 2,064.0 |
| `S833` | Library | 18/19 | 0.03301 | 0.03130 | 0.01879 | 5.61 | 3.12 | 0.00662 | 0.00348 | 44.2 | 1,962.9 |
| `S834` | Library | 19/19 | 0.03302 | 0.02826 | 0.01038 | 9.23 | 3.46 | 0.00661 | 0.00192 | 44.5 | 906.9 |
| `S835` | Library | 19/19 | 0.02815 | 0.02531 | 0.01107 | **2.20** | 3.13 | 0.00492 | 0.00192 | 43.7 | 856.3 |
| `sd5060_selig` | Library | 7/19 *(Skipped)* | — | — | — | — | — | — | — | — | 22,622.1 |
| `SD7062` | Library | 18/19 | 0.01784 | **0.00534** | 0.00640 | 3.16 | 2.29 | 0.00360 | 0.00052 | 44.3 | 2,114.7 |
| `SG6040` | Library | 19/19 | 0.00933 | 0.00929 | 0.00368 | **1.31** | 2.64 | **0.00082** | 0.00091 | 45.5 | 974.0 |
| `SG6050` | Library | 19/19 | 0.01518 | 0.01764 | 0.00983 | 6.58 | 2.77 | 0.00238 | 0.00127 | 44.0 | 1,003.1 |
| `SG6051` | Library | 19/19 | 0.01055 | 0.00949 | 0.00553 | 3.26 | 2.43 | 0.00177 | 0.00075 | 44.2 | 1,107.5 |
| `SG833_14` | Library | 18/19 | 0.01739 | 0.01684 | 0.00818 | **1.22** | 2.76 | 0.00341 | 0.00124 | 45.0 | 1,979.0 |
| `SG833_14_selig` | Library | 19/19 | 0.02254 | 0.01986 | 0.01115 | **4.18** | 13.11 | 0.00420 | 0.00202 | 45.1 | 1,148.5 |

</details>

---

### 5. Trailing-Edge Flap Kinematics & Hinge Moment Validation

Deforming NACA 4412 at hinge $x_h/c = 0.80$ with a $C^2$-continuous quintic smoothstep blend ($\eta \in [-10^\circ, +10^\circ]$, $Re = 2 \times 10^6, M = 0.15$) yields exact lift-curve shifts and integrated flap hinge moments ($C_h$) verified against XFOIL 6.99 on the exact deflected geometry:

| Flap Deflection ($\eta$) | $-5^\circ$ | $0^\circ$ *(Clean)* | $+5^\circ$ |
| :--- | :---: | :---: | :---: |
| **$C_l$ MAE vs. XFOIL 6.99** | `0.0069` | `0.0043` | `0.0057` |

<p align="center">
  <img src="docs/images/flap_kinematics_proof.png" alt="Trailing-Edge Flap Kinematics Validation" width="90%"/>
</p>

---

### 6. Transonic Drag Divergence & $360^\circ$ Post-Stall Physics Fusion

`AeroMoE_NetSuperPredictorNP` combines Laitone $M_{\text{crit}}$ and Korn $M_{dd}$ wave-drag divergence, Prandtl-Glauert + shock-buffet lift attenuation, negative Mach tuck, tri-source epistemic confidence decay, and smooth Hoerner/Truong $360^\circ$ post-stall blending ($C_{d,90^\circ} = 1.932$ on NACA 0021; $M_{\text{crit}} \approx 0.572, M_{dd} \approx 0.680$ on NACA 4412 at $\alpha = 2^\circ, Re = 6 \times 10^6$):

<p align="center">
  <img src="docs/images/transonic_and_360_polar.png" alt="Transonic Mach Sweep and 360-Degree Post-Stall Polar" width="94%"/>
</p>

---

### 7. Pure-NumPy Float64 Shape Optimization (XFOIL-Verified)

`NumPyAeroMoE_NetOptimizer` computes exact central finite-difference Jacobians ($\epsilon = 10^{-6}$ in `float64`) in a single batched forward pass across all CST-18 design variables and angle-of-attack variables simultaneously (matching PyTorch autograd to $\sim 3\times 10^{-7}$ relative error, with **zero PyTorch dependency**).

Starting from **NACA 4412** ($Re = 1.0 \times 10^6$, $M = 0.10$, 160 Adam steps in **29.47 s** on CPU) with strict structural spar bounds (`t/c = 0.1207 >= 0.120` at $0.33c$ and `t/c = 0.0154 >= 0.014` at $0.90c$) and pitching-moment constraint ($C_m \ge -0.133$):

| Target $C_l$ | Achieved $C_l$ | Opt. $\alpha$ | Opt. $C_m$ | AeroMoE $C_d$ (Base $\to$ Opt) | **XFOIL 6.99 $C_d$ (Base $\to$ Opt)** | **XFOIL-Verified Drag Reduction** |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0.60` | `0.6016` | `0.49°` | `-0.1087` | `61.44 → 54.49 cnt` (`-11.3%`) | `61.61 → 60.07 cnt` | **`-2.5%`** |
| `0.80` | `0.8002` | `2.12°` | `-0.1132` | `65.78 → 55.25 cnt` (`-16.0%`) | `66.07 → 59.56 cnt` | **`-9.9%`** |
| `1.00` | `0.9991` | `3.76°` | `-0.1193` | `73.96 → 57.19 cnt` (`-22.7%`) | `75.45 → 62.09 cnt` | **`-17.7%`** |
| `1.20` | `1.1975` | `5.41°` | `-0.1252` | `95.07 → 63.52 cnt` (`-33.2%`) | `95.67 → 67.29 cnt` | **`-29.7%`** |

<p align="center">
  <img src="docs/images/shape_optimization_proof.png" alt="CST Shape Optimization and Independent XFOIL Verification" width="90%"/>
</p>

---

## Installation

Install directly as a Python library (bundles all `.npz` weights and scalers so it works from any directory, just like `NeuralFoil`):

```bash
pip install git+https://github.com/Gamil-Al-Sharif/AeroMoE_Net.git
```

Or clone for local development, benchmarks, and examples:

```bash
git clone https://github.com/Gamil-Al-Sharif/AeroMoE_Net.git
cd AeroMoE_Net

# Standard runtime (Pure NumPy + SciPy + Matplotlib + tqdm)
pip install -e .

# Optional: include NeuralFoil comparison support or dev tools (pytest, ruff)
pip install -e ".[benchmark,dev]"
```

Or install dependencies directly from `requirements.txt`:

```bash
pip install -r requirements.txt
```

---

## Quickstart

### NeuralFoil-Style Python Library API (Works From Any Directory)

```python
import numpy as np
import aeromoe_net as am

# 1. Evaluate directly from a 4/5-digit NACA designation
res = am.get_aero_from_naca("4412", alpha=[-4, 0, 4, 8], Re=2.0e6, Mach=0.15, model_size="ensemble")
print("Cl:", np.round(res["Cl"], 4), "Cd (cnt):", np.round(res["Cd_counts"], 1))

# 2. Evaluate from (N, 2) or (2, N) airfoil coordinates (NeuralFoil calling convention)
coords = am.generate_naca_coords("7412")
aero = am.get_aero_from_coordinates(coordinates=coords, alpha=6.0, Re=2.0e6, Mach=0.15)
print(f"Cl={aero['Cl'][0]:.4f}, Cd={aero['Cd_counts'][0]:.1f} cnt, Conf={aero['analysis_confidence'][0]*100:.1f}%")

# 3. Evaluate from a .dat file or use the Float64 Shape Optimizer
dat_res = am.get_aero_from_dat("airfoils/SG6040.dat", alpha=[0, 4, 8], Re=2.0e6)

sp = am.AeroMoE_NetSuperPredictorNP(model_type="512")
opt = am.NumPyAeroMoE_NetOptimizer(sp)
opt_res = opt.optimize_airfoil(init_naca="4412", target_cls=(0.6, 0.8, 1.0, 1.2), steps=150)
print("Achieved Cl:", opt_res["achieved_cls"], "Main Spar t/c:", round(opt_res["main_spar_tc"], 4))
```

### CLI Inference, Validation Wizard & Dashboards

```bash
# Single-point prediction + 6-panel MoE & 64-node boundary-layer dashboard
aeromoe-infer -m ensemble -n 4412 -a 6.0 -r 2e6 --mach 0.15 --save-plot naca4412_bl.png --no-plot

# Interactive input-validated configuration wizard
aeromoe-infer --interactive --no-plot

# Polar sweep from a .dat coordinate file and export CSV/JSON
python AeroMoE_Net_infer_np.py -m 512 -f airfoils/SG6040.dat --aseq -6 14 1 -r 2e6 --export polar.csv --no-plot

# Trailing-edge flap deflection (x_hinge = 0.80, deflection = +5.0 deg)
python AeroMoE_Net_infer_np.py -m 512 -n 4412 --flap 0.80 5.0 --aseq -4 10 2 --no-plot
```

After `pip install` / `pip install -e .`, console entrypoints `aeromoe-infer` and `aeromoe-compare` are available on `PATH` anywhere.

### Runnable Examples

Ready-to-run scripts live in [`examples/`](examples/):

```bash
python examples/01_polar_and_boundary_layer.py
python examples/02_flap_kinematics.py
python examples/03_airfoil_shape_optimization.py
```

### Reproducing Benchmarks & Figures vs. XFOIL 6.99

If you have XFOIL (`xfoil.exe` or `xfoil` on `PATH`) installed locally:

```bash
# Head-to-head comparison on specific NACA airfoils
python compare_airfoils_xfoil.py --naca 0021 4412 7412 8412 --compare-all --aseq -6 12 1 --xfoil-exe /path/to/xfoil

# Regenerate full multi-regime benchmark suite, JSON/CSV reports, and 22 PNG figures
python scripts/generate_readme_assets2.py --xfoil-exe /path/to/xfoil --xfoil-timeout 45 --min-conv-ratio 0.3
```

---

## Repository Structure

```text
AeroMoE_Net/
├── aeromoe_net/                     # Installable Python library (NeuralFoil-style API, validation & bundled weights)
│   ├── __init__.py                  # get_aero_from_coordinates, get_aero_from_naca, get_aero_from_dat
│   ├── validation.py                # Input Validation Engine (AeroMoEValidationError, interactive wizard)
│   └── resources.py                 # importlib.resources model & scaler resolution
├── AeroMoE_Net_infer_np.py          # Standalone Pure-NumPy solver, CST engine, flap kinematics & dashboards
├── AeroMoE_Net_super_engine_np.py   # Super-Engine (transonic, 360° post-stall) & Float64 shape optimizer
├── compare_airfoils_xfoil.py        # Automated benchmark & plot pipeline vs. XFOIL 6.99 & NeuralFoil
├── Models/                          # Bundled Pure-NumPy .npz weights (export_AeroMoE_Net_master_{128,256,512}) + scalers
├── airfoils/                        # 27 sample Selig/NACA/Wortmann/Althaus .dat airfoil coordinate files
├── examples/                        # Runnable Python API examples (polars, flaps, shape optimization)
├── scripts/
│   └── generate_readme_assets2.py   # Reproducible multi-regime benchmark & README figure generator
├── docs/
│   ├── benchmarks/                  # BENCHMARK_REPORT.md, benchmark_results.json, and CSV summaries
│   └── images/                      # 22 verified performance & physics proof plots
├── tests/                           # Comprehensive unit, integration, and QA test suite
├── pyproject.toml                   # Packaging metadata, entrypoints, pytest & ruff configuration
└── .github/workflows/ci.yml         # Cross-platform GitHub Actions CI (Ubuntu & Windows)
```

---

## Valid Operating Envelope & Notes

- **Reynolds & Mach range**: Calibrated across subsonic-to-transonic regimes ($Re \in [10^4, 10^7]$, $M \in [0, 0.9]$, with analytical Laitone/Korn wave-drag and buffet modeling above $M_{\text{crit}}$ and Hoerner/Truong blending beyond $|\alpha| \gtrsim 21.5^\circ$).
- **Coordinate inputs**: Accepts NACA 4/5-digit codes, Selig/Lednicer `.dat` files, `(2, N)`/`(N, 2)` coordinate arrays, or 18-parameter CST vectors. Trailing-edge gaps below `0.002c` are smoothly opened in `sanitize_coords` to prevent thin-TE singularities.
- **Testing**: Run `pytest -v` to execute the test suite (live XFOIL integration tests run automatically when `XFOIL_EXE` or `xfoil` on `PATH` is available and skip cleanly otherwise).

---

## Citation

If you use `AeroMoE_Net` in research, coursework, or aerodynamic design, please cite it via GitHub's **Cite this repository** button ([`CITATION.cff`](CITATION.cff)):

```bibtex
@software{al_sharif_aeromoe_net_2026,
  author       = {Al-Sharif, Gamil Abdullah and Al-Wazir, Yahya Abdullah},
  title        = "{AeroMoE\_Net}: Pure-NumPy Physics-Gated Mixture-of-Experts Aerodynamic Solver and Shape Optimizer",
  year         = {2026},
  version      = {1.0.0},
  institution  = {Department of Mechanical Engineering, Sana'a, Yemen},
  license      = {MIT}
}
```

---

## Authors & License

Developed by **Gamil Abdullah Al-Sharif** (`mely104haja@gmail.com`) and **Yahya Abdullah Al-Wazir**, Department of Mechanical Engineering, Sana'a, Yemen.

Released under the [MIT License](LICENSE).
