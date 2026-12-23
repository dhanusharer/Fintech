"""
tests/conftest.py
Pre-load PyTorch before NumPy/PyArrow/DuckDB when running inside `.venv-phase2b` on Windows,
preventing OpenBLAS/MSVC DLL load-order conflicts with `torch/lib/c10.dll` (`WinError 1114`).
Safe no-op in environments without PyTorch installed.
"""
try:
    import torch  # noqa: F401
except ImportError:
    pass
