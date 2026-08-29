"""Where things live.

The repository separates code from data:

    mlds-bocpd/
      code/       this directory -- all Python
      results/    result files (CSV) produced by the experiment runners
      data/       the 120 selected M5 series and the cached detector signals
      figures/    figures as they appear in the thesis
      m5_data/    (optional, git-ignored) the raw Kaggle M5 CSVs

Scripts refer to files through `res()`, `dat()` and `fig()` rather than by bare
name, so they can be run from any working directory:

    python code/run_causal.py near_poisson      # from the repository root
    cd code && python run_causal.py near_poisson   # or from inside code/

Both work. Paths are resolved relative to this file, not to the shell.
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CODE = ROOT / "code"
RESULTS = ROOT / "results"
DATA = ROOT / "data"
FIGURES = ROOT / "figures"
M5_RAW = ROOT / "m5_data"          # raw Kaggle download; not redistributed

for _d in (RESULTS, DATA, FIGURES):
    _d.mkdir(exist_ok=True)


def res(name: str) -> str:
    """Path to a result file (CSV), as a string."""
    return str(RESULTS / name)


def dat(name: str) -> str:
    """Path to a data file (the selected M5 series, or a cached signal)."""
    return str(DATA / name)


def fig(name: str) -> str:
    """Path to a figure."""
    return str(FIGURES / name)


def m5_raw(name: str) -> str:
    """Path to a raw M5 CSV from the Kaggle download (see the README)."""
    return str(M5_RAW / name)
