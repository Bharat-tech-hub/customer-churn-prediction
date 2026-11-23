"""Environment verification: prints versions and runs a tiny smoke test.

Inputs:  none
Outputs: version table and PASS/FAIL per package on stdout; exit code 0 if all pass.
"""
from __future__ import annotations

import importlib
import platform
import sys
from typing import Callable

CORE_PACKAGES: list[str] = [
    "pandas",
    "numpy",
    "sklearn",
    "matplotlib",
    "seaborn",
    "plotly",
    "streamlit",
    "joblib",
    "pytest",
]


def check_import(name: str) -> tuple[bool, str]:
    """Import a package and return (ok, version_or_error)."""
    try:
        module = importlib.import_module(name)
        return True, str(getattr(module, "__version__", "unknown"))
    except Exception as exc:  # noqa: BLE001 - report any import failure
        return False, f"{type(exc).__name__}: {exc}"


def smoke_test_sklearn() -> None:
    """Fit a trivial model on synthetic data to confirm sklearn + numpy + pandas work together."""
    import numpy as np
    import pandas as pd
    from sklearn.linear_model import LogisticRegression

    rng = np.random.default_rng(0)
    x = pd.DataFrame({"a": rng.normal(size=50), "b": rng.normal(size=50)})
    y = (x["a"] > 0).astype(int)
    model = LogisticRegression().fit(x, y)
    proba = model.predict_proba(x)
    assert proba.shape == (50, 2), "unexpected predict_proba shape"


def smoke_test_plotting() -> None:
    """Create (but do not show) a matplotlib figure to confirm the backend loads."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    plt.close(fig)


def run_check(label: str, func: Callable[[], None]) -> bool:
    """Run a smoke test and print PASS/FAIL."""
    try:
        func()
        print(f"  [PASS] {label}")
        return True
    except Exception as exc:  # noqa: BLE001
        print(f"  [FAIL] {label}: {type(exc).__name__}: {exc}")
        return False


def main() -> int:
    """Print environment info and return 0 if everything passes, else 1."""
    print(f"Python   : {sys.version.split()[0]}")
    print(f"Platform : {platform.platform()}")
    print(f"Executable: {sys.executable}")
    in_venv = sys.prefix != getattr(sys, "base_prefix", sys.prefix)
    print(f"In venv  : {in_venv}")
    print("\nPackages:")

    all_ok = in_venv
    for name in CORE_PACKAGES:
        ok, info = check_import(name)
        all_ok &= ok
        print(f"  [{'PASS' if ok else 'FAIL'}] {name:<12} {info}")

    print("\nSmoke tests:")
    all_ok &= run_check("sklearn LogisticRegression fit/predict_proba", smoke_test_sklearn)
    all_ok &= run_check("matplotlib figure (Agg backend)", smoke_test_plotting)

    print("\nRESULT:", "ALL CHECKS PASSED" if all_ok else "SOME CHECKS FAILED")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
