"""
Exploratory Data Analysis (EDA) visualization generator.

Produces static Matplotlib figures strictly from the real processed UCI dataset
(`data/processed/features.csv` and `data/processed/waveforms.npz`).
No seaborn dependency, no synthetic values.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import (
    ALL_SENSORS,
    EDA_IMAGES_DIR,
    EDA_SUMMARY_JSON,
    FEATURES_CSV,
    SENSOR_META,
    TARGET_META,
    TARGET_ORDER,
    WAVEFORMS_NPZ,
)

# Clean industrial engineering palette
PALETTE = {
    "navy": "#14213d",
    "blue": "#1d5fa7",
    "teal": "#0f766e",
    "amber": "#b45309",
    "red": "#b91c1c",
    "slate": "#475569",
    "light_grid": "#e2e8f0",
    "bg": "#ffffff",
}

plt.rcParams.update({
    "figure.facecolor": PALETTE["bg"],
    "axes.facecolor": "#f8fafc",
    "axes.edgecolor": "#cbd5e1",
    "axes.grid": True,
    "grid.color": PALETTE["light_grid"],
    "grid.linewidth": 0.7,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "font.family": "DejaVu Sans",
})


def plot_target_distributions(df: pd.DataFrame, out_dir: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.6))
    axes = axes.ravel()

    color_map = {"optimal": PALETTE["teal"], "warning": PALETTE["amber"], "critical": PALETTE["red"]}

    for idx, target in enumerate(TARGET_ORDER):
        ax = axes[idx]
        meta = TARGET_META[target]
        vc = df[target].value_counts().reindex(meta["classes"], fill_value=0)
        labels = [str(c) for c in vc.index]
        colors = [color_map[meta["severity"][int(c)]] for c in vc.index]
        bars = ax.bar(labels, vc.values, color=colors, edgecolor="#0f172a", linewidth=0.5, width=0.62)
        ax.set_title(f"{meta['name']} ({meta['unit']})")
        ax.set_xlabel("Recorded Condition Class")
        ax.set_ylabel("Cycle Count")
        ax.set_ylim(0, max(vc.values) * 1.18)
        for bar, val in zip(bars, vc.values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val + max(vc.values) * 0.025,
                f"{int(val)}",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
                color="#0f172a",
            )

    # Panel 5: stable_flag
    ax = axes[4]
    svc = df["stable_flag"].value_counts().reindex([0, 1], fill_value=0)
    bars = ax.bar(
        ["0: Stable", "1: Unstable"],
        svc.values,
        color=[PALETTE["blue"], "#64748b"],
        edgecolor="#0f172a",
        linewidth=0.5,
        width=0.55,
    )
    ax.set_title("Operating Stability Flag (Excluded from ML)")
    ax.set_ylabel("Cycle Count")
    ax.set_ylim(0, max(svc.values) * 1.18)
    for bar, val in zip(bars, svc.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + max(svc.values) * 0.025,
            f"{int(val)}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )

    # Panel 6: Legend & Scope Note
    ax_note = axes[5]
    ax_note.axis("off")
    ax_note.set_title("Class Severity Key & Data Scope")
    note_text = (
        "Total recorded cycles: 2,205 (60s each)\n"
        "Missing / NaN / Inf values: 0\n\n"
        "Bar colors:\n"
        "  • Teal   = Optimal condition\n"
        "  • Amber  = Warning / early degradation\n"
        "  • Red    = Critical / severe degradation\n"
        "  • Blue/Gray = Test-rig stability flag\n\n"
        "Note: Labels describe CURRENT cycle\n"
        "component states — NOT future breakdown\n"
        "dates or Remaining Useful Life (RUL)."
    )
    ax_note.text(
        0.04, 0.88, note_text,
        va="top", ha="left", fontsize=9.2, color="#1e293b",
        bbox=dict(boxstyle="round,pad=0.6", facecolor="#f1f5f9", edgecolor="#cbd5e1"),
    )

    fig.suptitle("Recorded Target Condition Distributions (UCI Hydraulic Dataset — profile.txt)", fontsize=13, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_dir / "target_distributions.png", dpi=150)
    plt.close(fig)


def plot_sensor_trends_timeline(df: pd.DataFrame, out_dir: Path) -> None:
    cycles = df["cycle_id"].to_numpy()
    cooler_changes = df.index[df["cooler"].diff().fillna(0) != 0].tolist()

    panels = [
        ("Temperature Sensors — Cycle Means (°C)", ["TS1", "TS2", "TS3", "TS4"], ["#1d5fa7", "#0f766e", "#b45309", "#b91c1c"]),
        ("Vibration Sensor VS1 — Cycle Mean (mm/s)", ["VS1"], ["#7c2d12"]),
        ("Primary Pressure Sensors PS1 & PS2 — Cycle Means (bar)", ["PS1", "PS2"], ["#14213d", "#1d5fa7"]),
        ("Secondary Pressure PS5, PS6 & PS4 (Note: PS4=0 in 1,239 cycles)", ["PS5", "PS6", "PS4"], ["#0f766e", "#334155", "#dc2626"]),
        ("Volume Flow Sensors FS1 & FS2 — Cycle Means (l/min)", ["FS1", "FS2"], ["#1d5fa7", "#0f766e"]),
        ("Motor Power EPS1 — Cycle Mean (W)", ["EPS1"], ["#1e293b"]),
    ]

    fig, axes = plt.subplots(3, 2, figsize=(14, 9.2), sharex=True)
    for ax, (title, sensors, colors) in zip(axes.ravel(), panels):
        for s, c in zip(sensors, colors):
            ax.plot(cycles, df[f"{s}_mean"], label=s, linewidth=0.9, color=c, alpha=0.9)
        for ch in cooler_changes:
            ax.axvline(ch, color="#64748b", linestyle="--", linewidth=0.9, alpha=0.75)
        ax.set_title(title)
        ax.legend(loc="upper right", fontsize=8, frameon=True, ncol=min(4, len(sensors)))
        ax.set_ylabel(SENSOR_META[sensors[0]]["unit"])

    axes[2, 0].set_xlabel("Recorded Cycle Index (0 – 2,204)")
    axes[2, 1].set_xlabel("Recorded Cycle Index (0 – 2,204)")
    fig.suptitle(
        "Recorded Physical Sensor Trends Across All 2,205 Cycles\n(Dashed lines indicate Cooler regime transitions)",
        fontsize=13, fontweight="bold", y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_dir / "sensor_trends_timeline.png", dpi=150)
    plt.close(fig)


def plot_fault_boxplots(df: pd.DataFrame, out_dir: Path) -> None:
    specs = [
        ("cooler", "TS1_mean", "Cooler Condition (%) vs. TS1 Mean (°C)"),
        ("valve", "PS2_mean", "Valve Condition (%) vs. PS2 Mean (bar)"),
        ("pump", "FS1_mean", "Internal Pump Leakage vs. FS1 Mean (l/min)"),
        ("accumulator", "PS1_std", "Accumulator (bar) vs. PS1 Intra-Cycle Std (bar)"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.0))
    for ax, (target, feat, title) in zip(axes.ravel(), specs):
        meta = TARGET_META[target]
        classes = meta["classes"]
        groups = [df.loc[df[target] == c, feat].to_numpy() for c in classes]
        bp = ax.boxplot(groups, tick_labels=[str(c) for c in classes], patch_artist=True, showfliers=False)
        colors = {"optimal": "#99f6e4", "warning": "#fde68a", "critical": "#fecaca"}
        for patch, c in zip(bp["boxes"], classes):
            patch.set_facecolor(colors[meta["severity"][c]])
            patch.set_edgecolor("#1e293b")
            patch.set_linewidth(0.9)
        for med in bp["medians"]:
            med.set_color("#0f172a")
            med.set_linewidth(1.5)
        ax.set_title(title)
        ax.set_xlabel(f"{meta['short_name']} Recorded State ({meta['unit']})")
        sensor_code = feat.split("_")[0]
        ax.set_ylabel(f"{feat} ({SENSOR_META[sensor_code]['unit']})")

    fig.suptitle("Measured Physical Sensor Distributions by Recorded Component Condition (Outliers Hidden for Readability)", fontsize=12.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_dir / "fault_boxplots.png", dpi=150)
    plt.close(fig)


def plot_correlation_heatmap(df: pd.DataFrame, out_dir: Path) -> None:
    mean_cols = [f"{s}_mean" for s in ALL_SENSORS]
    corr = df[mean_cols].corr().to_numpy()
    labels = [f"{s}*" if SENSOR_META[s]["type"] == "virtual" else s for s in ALL_SENSORS]

    fig, ax = plt.subplots(figsize=(11.2, 9.2))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8.5)
    ax.set_yticklabels(labels, fontsize=8.5)

    for i in range(len(labels)):
        for j in range(len(labels)):
            val = corr[i, j]
            txt_color = "#ffffff" if abs(val) > 0.62 else "#0f172a"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=6.4, color=txt_color)

    # Divider separating 14 physical sensors from 3 virtual sensors
    ax.axhline(13.5, color="#0f172a", linewidth=1.8)
    ax.axvline(13.5, color="#0f172a", linewidth=1.8)
    cbar = fig.colorbar(im, ax=ax, fraction=0.042, pad=0.03)
    cbar.set_label("Pearson Correlation (r)")

    ax.set_title(
        "Pearson Correlation Matrix of Cycle-Mean Sensor Readings\n(* denotes UCI virtual/derived indicators CE, CP, SE — separated by black line)",
        fontsize=12, fontweight="bold", pad=12,
    )
    fig.tight_layout()
    fig.savefig(out_dir / "correlation_heatmap.png", dpi=150)
    plt.close(fig)


def plot_cycle_waveforms_comparison(df: pd.DataFrame, waveforms: dict[str, np.ndarray], out_dir: Path) -> None:
    # Pick real stable optimal cycle (all 4 optimal) and real stable degraded cycle
    opt_mask = (
        (df["cooler"] == 100) & (df["valve"] == 100)
        & (df["pump"] == 0) & (df["accumulator"] == 130)
        & (df["stable_flag"] == 0)
    )
    deg_mask = (
        (df["cooler"] == 3) & (df["valve"] == 73)
        & (df["pump"] == 2) & (df["accumulator"] == 90)
        & (df["stable_flag"] == 0)
    )
    if opt_mask.any():
        opt_id = int(df.loc[opt_mask, "cycle_id"].iloc[0])
    else:
        opt_id = int(df.loc[(df["cooler"] == 100) & (df["pump"] == 0), "cycle_id"].iloc[0])

    if deg_mask.any():
        deg_id = int(df.loc[deg_mask, "cycle_id"].iloc[0])
    else:
        deg_id = int(df.loc[(df["cooler"] == 3) & (df["pump"] == 2), "cycle_id"].iloc[0])

    t = np.arange(60)
    sensors = ["PS1", "FS1", "TS1", "VS1"]
    fig, axes = plt.subplots(2, 2, figsize=(13, 7.6), sharex=True)

    for ax, s in zip(axes.ravel(), sensors):
        ax.plot(t, waveforms[s][opt_id], color=PALETTE["teal"], linewidth=1.7, label=f"Cycle #{opt_id} (All Optimal)")
        ax.plot(t, waveforms[s][deg_id], color=PALETTE["red"], linewidth=1.7, linestyle="--", label=f"Cycle #{deg_id} (Degraded)")
        ax.set_title(f"{s} — {SENSOR_META[s]['label']} ({SENSOR_META[s]['unit']})")
        ax.set_ylabel(SENSOR_META[s]["unit"])
        ax.legend(loc="best", fontsize=8.3, frameon=True)

    axes[1, 0].set_xlabel("Time Within 60-Second Load Cycle (s)")
    axes[1, 1].set_xlabel("Time Within 60-Second Load Cycle (s)")
    fig.suptitle(
        f"Real 1 Hz Intra-Cycle Waveforms: Optimal Cycle #{opt_id} vs. Degraded Cycle #{deg_id}\n"
        "(100 Hz / 10 Hz signals shown as exact 1-second bin averages; no synthetic smoothing)",
        fontsize=12.2, fontweight="bold", y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_dir / "cycle_waveforms_comparison.png", dpi=150)
    plt.close(fig)


def plot_ps4_and_stability(df: pd.DataFrame, out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.8))

    # Left: PS4 actual timeline highlighting zero/inactive cycles
    ax = axes[0]
    cycles = df["cycle_id"].to_numpy()
    ps4 = df["PS4_mean"].to_numpy()
    inactive = df["ps4_inactive"].to_numpy() == 1
    ax.plot(cycles, ps4, color=PALETTE["blue"], linewidth=0.9, label="PS4 cycle mean (bar)")
    ax.fill_between(cycles, 0, 10.8, where=inactive, color="#fca5a5", alpha=0.22, label=f"Zero/constant ({int(inactive.sum())} cycles)")
    ax.set_title("Data Quality Audit: PS4 Inactive / Zero Readings")
    ax.set_xlabel("Recorded Cycle Index (0 – 2,204)")
    ax.set_ylabel("PS4 Mean Pressure (bar)")
    ax.set_ylim(-0.3, 11.2)
    ax.legend(loc="upper left", fontsize=8.3, frameon=True)

    # Right: stable_flag bias against Valve condition
    ax = axes[1]
    valve_classes = TARGET_META["valve"]["classes"]
    s0 = [int(((df["valve"] == c) & (df["stable_flag"] == 0)).sum()) for c in valve_classes]
    s1 = [int(((df["valve"] == c) & (df["stable_flag"] == 1)).sum()) for c in valve_classes]
    x = np.arange(len(valve_classes))
    w = 0.36
    ax.bar(x - w / 2, s0, w, label="stable_flag = 0 (Stable)", color=PALETTE["teal"], edgecolor="#0f172a", linewidth=0.5)
    ax.bar(x + w / 2, s1, w, label="stable_flag = 1 (Unstable)", color="#94a3b8", edgecolor="#0f172a", linewidth=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{c}%" for c in valve_classes])
    ax.set_title("Leakage Audit: stable_flag Bias vs. Valve State")
    ax.set_xlabel("Valve Condition Class")
    ax.set_ylabel("Cycle Count")
    ax.legend(loc="upper left", fontsize=8.3, frameon=True)

    fig.suptitle(
        "Real Dataset Audits Informing Model Design (stable_flag Excluded from Training Features)",
        fontsize=12.2, fontweight="bold", y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(out_dir / "ps4_and_stability.png", dpi=150)
    plt.close(fig)


def run_eda() -> None:
    EDA_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(FEATURES_CSV)
    with np.load(WAVEFORMS_NPZ) as npz:
        waveforms = {k: npz[k] for k in npz.files}

    plot_target_distributions(df, EDA_IMAGES_DIR)
    plot_sensor_trends_timeline(df, EDA_IMAGES_DIR)
    plot_fault_boxplots(df, EDA_IMAGES_DIR)
    plot_correlation_heatmap(df, EDA_IMAGES_DIR)
    plot_cycle_waveforms_comparison(df, waveforms, EDA_IMAGES_DIR)
    plot_ps4_and_stability(df, EDA_IMAGES_DIR)

    generated = sorted(p.name for p in EDA_IMAGES_DIR.glob("*.png"))
    print(f"[eda] Generated {len(generated)} charts in {EDA_IMAGES_DIR}: {generated}")


if __name__ == "__main__":
    run_eda()
