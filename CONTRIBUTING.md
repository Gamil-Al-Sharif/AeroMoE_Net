# Contributing to AeroMoE_Net

Thank you for your interest in contributing to **AeroMoE_Net**!

## Development Setup

```bash
git clone https://github.com/Gamil-Al-Sharif/AeroMoE_Net.git
cd AeroMoE_Net
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell:
# .\.venv\Scripts\Activate.ps1

pip install -e ".[dev]"
```

## Running Tests & Linting

Run the full test suite before opening a pull request:

```bash
pytest -v
ruff check .
```

If you have XFOIL (`xfoil.exe` or `xfoil` on `PATH`) installed locally, you can also run the live XFOIL integration test by setting `XFOIL_EXE` or placing `xfoil` on your `PATH`:

```bash
XFOIL_EXE=/path/to/xfoil pytest tests/test_compare_airfoils_xfoil.py -v
```

## Guidelines

1. Keep the core runtime (`AeroMoE_Net_infer_np.py` and `AeroMoE_Net_super_engine_np.py`) **100% PyTorch-free** (NumPy + SciPy only, plus Matplotlib for plotting in `AeroMoE_Net_infer_np.py`).
2. Add or update unit tests in `tests/` for any new physics correction, geometry routine, or CLI option.
3. Avoid hardcoding machine-specific paths; use CLI flags, environment variables, or repository-relative paths.
4. Preserve deterministic behavior and finite-output guarantees across `float32` inference and `float64` shape optimization.
