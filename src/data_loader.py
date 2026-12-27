"""
Safe, read-only loader for the UCI Condition Monitoring of Hydraulic Systems dataset.
Never alters, moves, or deletes raw dataset files.
"""

from pathlib import Path
import numpy as np
import pandas as pd

from config import (
    ALL_SENSORS,
    N_CYCLES_EXPECTED,
    PROFILE_COLUMNS,
    RAW_DATA_DIR,
    SENSOR_META,
)


def load_profile(raw_dir: Path = RAW_DATA_DIR) -> pd.DataFrame:
    """Load and validate profile.txt target annotations."""
    path = raw_dir / "profile.txt"
    if not path.is_file():
        raise FileNotFoundError(f"Expected profile.txt not found at: {path}")

    df = pd.read_csv(path, sep="\t", header=None, names=PROFILE_COLUMNS)
    if len(df) != N_CYCLES_EXPECTED:
        raise ValueError(f"profile.txt has {len(df)} rows; expected {N_CYCLES_EXPECTED}")
    if df.isna().any().any():
        raise ValueError("profile.txt contains missing values.")

    for col in PROFILE_COLUMNS:
        df[col] = df[col].astype(int)
    return df


def load_sensor_matrix(sensor: str, raw_dir: Path = RAW_DATA_DIR) -> np.ndarray:
    """Load a single sensor tab-delimited matrix and verify its shape and finiteness."""
    if sensor not in SENSOR_META:
        raise ValueError(f"Unknown sensor: {sensor}")
    path = raw_dir / f"{sensor}.txt"
    if not path.is_file():
        raise FileNotFoundError(f"Sensor file not found at: {path}")

    arr = pd.read_csv(path, sep="\t", header=None, dtype=np.float64).to_numpy()
    expected_cols = SENSOR_META[sensor]["samples"]
    if arr.shape != (N_CYCLES_EXPECTED, expected_cols):
        raise ValueError(
            f"{sensor}.txt has shape {arr.shape}; expected ({N_CYCLES_EXPECTED}, {expected_cols})"
        )
    if not np.isfinite(arr).all():
        n_nan = int(np.isnan(arr).sum())
        n_inf = int(np.isinf(arr).sum())
        raise ValueError(f"{sensor}.txt contains non-finite values (NaN={n_nan}, Inf={n_inf})")
    return arr


def audit_raw_files(raw_dir: Path = RAW_DATA_DIR) -> dict:
    """Return file-level existence and size metadata for documentation/audit."""
    info = {}
    for sensor in ALL_SENSORS:
        p = raw_dir / f"{sensor}.txt"
        info[sensor] = {
            "exists": p.is_file(),
            "size_bytes": p.stat().st_size if p.is_file() else 0,
            "type": SENSOR_META[sensor]["type"],
        }
    p_prof = raw_dir / "profile.txt"
    info["profile"] = {
        "exists": p_prof.is_file(),
        "size_bytes": p_prof.stat().st_size if p_prof.is_file() else 0,
    }
    return info
