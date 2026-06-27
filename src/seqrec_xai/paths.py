"""Shared path helpers: per-experiment output folders with auto-incrementing runs."""
from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).parents[2]
EMB_DIR = PROJECT_ROOT / "embeddings"
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"


def new_run_dir(experiment: str) -> Path:
    """Create and return the next run folder for an experiment.

    experiments/<experiment>/run_001, run_002, ... (never overwrites).
    """
    exp_dir = EXPERIMENTS_DIR / experiment
    exp_dir.mkdir(parents=True, exist_ok=True)

    existing = sorted(exp_dir.glob("run_*"))
    next_num = 1
    if existing:
        nums = [int(p.name.split("_")[1]) for p in existing if p.name.split("_")[1].isdigit()]
        next_num = (max(nums) + 1) if nums else 1

    run_dir = exp_dir / f"run_{next_num:03d}"
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def latest_run_dir(experiment: str) -> Path:
    """Return the most recent existing run folder for an experiment (for analysis steps)."""
    exp_dir = EXPERIMENTS_DIR / experiment
    existing = sorted(exp_dir.glob("run_*"))
    if not existing:
        raise FileNotFoundError(f"No runs found under {exp_dir}")
    return existing[-1]
