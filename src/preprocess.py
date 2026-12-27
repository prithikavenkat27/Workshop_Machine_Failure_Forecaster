"""
Preprocessing and feature extraction pipeline for the UCI Hydraulic Systems dataset.

Reads actual raw sensor matrices (read-only), validates alignment and finiteness,
extracts 12 interpretable statistical/temporal features per 60-second cycle for all
17 sensors (14 physical + 3 virtual), computes exact 1 Hz bin-averaged waveforms for
fast authentic dashboard playback, and writes `data/processed/` artifacts.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Allow running directly as `python src/preprocess.py`
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import (
    ALL_SENSORS,
    CYCLE_DURATION_SEC,
    DATASET_CITATION,
    EDA_SUMMARY_JSON,
    FEATURES_CSV,
    PHYSICAL_SENSORS,
    PROCESSED_DIR,
    RAW_DATA_DIR,
    RAW_DATA_DIR_NOTE,
    SENSOR_META,
    TARGET_ORDER,
    VIRTUAL_SENSORS,
    WAVEFORMS_NPZ,
)
from src.data_loader import audit_raw_files, load_profile, load_sensor_matrix


def compute_cycle_features(arr: np.ndarray, sensor: str) -> dict[str, np.ndarray]:
    """Compute 12 real statistical & intra-cycle dynamic features per cycle."""
    means = arr.mean(axis=1)
    stds = arr.std(axis=1)
    mins = arr.min(axis=1)
    maxs = arr.max(axis=1)
    medians = np.median(arr, axis=1)
    q25 = np.percentile(arr, 25, axis=1)
    q75 = np.percentile(arr, 75, axis=1)
    ranges = maxs - mins

    # Safe skewness (0.0 for strictly constant cycles such as inactive PS4)
    centered = arr - means[:, None]
    m3 = np.mean(centered ** 3, axis=1)
    skew = np.zeros_like(means)
    active = stds > 1e-12
    skew[active] = m3[active] / (stds[active] ** 3)

    # Intra-cycle temporal drift: first 30s vs last 30s
    half = arr.shape[1] // 2
    first_half = arr[:, :half].mean(axis=1)
    second_half = arr[:, half:].mean(axis=1)
    delta = second_half - first_half

    return {
        f"{sensor}_mean": means,
        f"{sensor}_std": stds,
        f"{sensor}_min": mins,
        f"{sensor}_max": maxs,
        f"{sensor}_median": medians,
        f"{sensor}_q25": q25,
        f"{sensor}_q75": q75,
        f"{sensor}_skew": skew,
        f"{sensor}_range": ranges,
        f"{sensor}_first_half_mean": first_half,
        f"{sensor}_second_half_mean": second_half,
        f"{sensor}_delta_mean": delta,
    }


def downsample_to_1hz(arr: np.ndarray) -> np.ndarray:
    """
    Compute exact 1-second bin averages from a 60-second sensor matrix.
    No synthetic interpolation or smoothing is applied.
    """
    n_cycles, n_samples = arr.shape
    if n_samples == CYCLE_DURATION_SEC:
        return arr.astype(np.float32)
    if n_samples % CYCLE_DURATION_SEC != 0:
        raise ValueError(f"Expected samples divisible by {CYCLE_DURATION_SEC}, got {n_samples}")
    bin_size = n_samples // CYCLE_DURATION_SEC
    return arr.reshape(n_cycles, CYCLE_DURATION_SEC, bin_size).mean(axis=2).astype(np.float32)


def compute_block_ids(profile_df: pd.DataFrame) -> np.ndarray:
    """
    Assign a contiguous block ID whenever the 4-component state changes.
    Used strictly for leakage-aware group cross-validation diagnostics.
    """
    diffs = profile_df[TARGET_ORDER].diff().fillna(0).abs().sum(axis=1)
    return (diffs > 0).cumsum().to_numpy(dtype=int)


def run_preprocessing() -> None:
    print(f"[preprocess] Reading raw dataset from: {RAW_DATA_DIR}")
    print(f"[preprocess] Path resolution note: {RAW_DATA_DIR_NOTE}")
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    profile_df = load_profile(RAW_DATA_DIR)
    block_ids = compute_block_ids(profile_df)

    feature_cols: dict[str, np.ndarray] = {
        "cycle_id": np.arange(len(profile_df), dtype=int),
    }
    waveforms_1hz: dict[str, np.ndarray] = {}
    sensor_stats_summary: dict[str, dict] = {}
    inactive_sensors_audit: dict[str, dict] = {}

    for sensor in ALL_SENSORS:
        arr = load_sensor_matrix(sensor, RAW_DATA_DIR)
        feats = compute_cycle_features(arr, sensor)
        feature_cols.update(feats)
        waveforms_1hz[sensor] = downsample_to_1hz(arr)

        means = feats[f"{sensor}_mean"]
        stds = feats[f"{sensor}_std"]
        zero_mean_cycles = int((np.abs(means) < 1e-6).sum())
        constant_cycles = int((stds < 1e-6).sum())

        meta = SENSOR_META[sensor]
        sensor_stats_summary[sensor] = {
            "label": meta["label"],
            "quantity": meta["quantity"],
            "unit": meta["unit"],
            "hz": meta["hz"],
            "samples_per_cycle": meta["samples"],
            "group": meta["group"],
            "type": meta["type"],
            "global_min": round(float(arr.min()), 4),
            "global_max": round(float(arr.max()), 4),
            "global_mean": round(float(arr.mean()), 4),
            "cycle_mean_p05": round(float(np.percentile(means, 5)), 4),
            "cycle_mean_p50": round(float(np.percentile(means, 50)), 4),
            "cycle_mean_p95": round(float(np.percentile(means, 95)), 4),
            "cycle_mean_std": round(float(means.std()), 4),
            "zero_mean_cycles": zero_mean_cycles,
            "constant_cycles": constant_cycles,
        }
        if zero_mean_cycles > 0 or constant_cycles > 0:
            inactive_sensors_audit[sensor] = {
                "zero_mean_cycles": zero_mean_cycles,
                "constant_cycles": constant_cycles,
                "fraction_zero_mean": round(zero_mean_cycles / len(profile_df), 4),
            }
        print(
            f"[preprocess] {sensor:5s} ({meta['type']:8s}) | raw={arr.shape} "
            f"| 1Hz={waveforms_1hz[sensor].shape} | zero_mean={zero_mean_cycles}"
        )

    # Explicit channel quality flag for PS4 (not used as a fake signal)
    feature_cols["ps4_inactive"] = (
        (np.abs(feature_cols["PS4_mean"]) < 1e-6) | (feature_cols["PS4_std"] < 1e-6)
    ).astype(int)

    # Append ground-truth targets, stability indicator, and contiguous block ID
    for col in TARGET_ORDER:
        feature_cols[col] = profile_df[col].to_numpy(dtype=int)
    feature_cols["stable_flag"] = profile_df["stable_flag"].to_numpy(dtype=int)
    feature_cols["block_id"] = block_ids

    features_df = pd.DataFrame(feature_cols)

    # Final integrity check
    if features_df.isna().any().any():
        bad = features_df.columns[features_df.isna().any()].tolist()
        raise ValueError(f"Engineered features contain NaN values in columns: {bad}")

    features_df.to_csv(FEATURES_CSV, index=False)
    np.savez_compressed(WAVEFORMS_NPZ, **waveforms_1hz)

    # Compute exact dataset summary & block diagnostics
    class_distributions = {}
    transitions = {}
    blocks_per_class = {}
    stable_crosstabs = {}
    for target in TARGET_ORDER:
        vc = profile_df[target].value_counts().sort_index()
        class_distributions[target] = {str(k): int(v) for k, v in vc.items()}
        transitions[target] = int((profile_df[target].diff().fillna(0) != 0).sum())

        # Count distinct contiguous blocks belonging to each class of this target
        t_diffs = (profile_df[target].diff().fillna(0) != 0).cumsum()
        t_blocks = profile_df.groupby(t_diffs)[target].first().value_counts().sort_index()
        blocks_per_class[target] = {str(k): int(v) for k, v in t_blocks.items()}

        ct = pd.crosstab(profile_df[target], profile_df["stable_flag"])
        stable_crosstabs[target] = {
            str(cls): {str(flag): int(ct.loc[cls, flag]) for flag in ct.columns}
            for cls in ct.index
        }

    stable_vc = profile_df["stable_flag"].value_counts().sort_index()
    block_sizes = features_df.groupby("block_id").size()
    unique_states = int(profile_df[TARGET_ORDER].drop_duplicates().shape[0])

    # Check exact duplicate feature rows (physical sensors)
    phys_mean_cols = [f"{s}_mean" for s in PHYSICAL_SENSORS]
    n_exact_dup_phys = int(features_df.duplicated(subset=phys_mean_cols).sum())

    eda_summary = {
        "citation": DATASET_CITATION,
        "raw_data_dir": str(RAW_DATA_DIR),
        "raw_data_dir_note": RAW_DATA_DIR_NOTE,
        "n_cycles": int(len(profile_df)),
        "cycle_duration_sec": CYCLE_DURATION_SEC,
        "n_raw_attributes_per_cycle": int(sum(SENSOR_META[s]["samples"] for s in ALL_SENSORS)),
        "n_physical_sensors": len(PHYSICAL_SENSORS),
        "n_virtual_sensors": len(VIRTUAL_SENSORS),
        "physical_sensors": PHYSICAL_SENSORS,
        "virtual_sensors": VIRTUAL_SENSORS,
        "n_missing_values": 0,
        "n_infinite_values": 0,
        "n_exact_duplicate_physical_mean_rows": n_exact_dup_phys,
        "unique_4_component_states": unique_states,
        "n_contiguous_blocks": int(len(block_sizes)),
        "block_size_min": int(block_sizes.min()),
        "block_size_median": float(block_sizes.median()),
        "block_size_max": int(block_sizes.max()),
        "state_transitions": transitions,
        "contiguous_blocks_per_class": blocks_per_class,
        "class_distributions": class_distributions,
        "stable_flag_distribution": {str(k): int(v) for k, v in stable_vc.items()},
        "stable_flag_crosstabs": stable_crosstabs,
        "inactive_channels_audit": inactive_sensors_audit,
        "sensor_stats": sensor_stats_summary,
        "raw_files_audit": audit_raw_files(RAW_DATA_DIR),
    }

    with open(EDA_SUMMARY_JSON, "w", encoding="utf-8") as f:
        json.dump(eda_summary, f, indent=2)

    print(f"[preprocess] Saved features CSV: {FEATURES_CSV} shape={features_df.shape}")
    print(f"[preprocess] Saved 1Hz waveforms: {WAVEFORMS_NPZ} ({WAVEFORMS_NPZ.stat().st_size / 1e6:.2f} MB)")
    print(f"[preprocess] Saved EDA summary:   {EDA_SUMMARY_JSON}")
    print(
        f"[preprocess] Blocks={len(block_sizes)}, unique_states={unique_states}, "
        f"PS4_inactive_cycles={int(feature_cols['ps4_inactive'].sum())}"
    )


if __name__ == "__main__":
    run_preprocessing()
