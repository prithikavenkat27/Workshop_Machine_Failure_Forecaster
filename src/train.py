"""
Leakage-free model training, probability calibration, and evaluation pipeline.

Key engineering safeguards:
1. Excludes `stable_flag`, `cycle_id`, `block_id`, and all target columns from features.
2. Uses Pipeline(StandardScaler -> Estimator) so scaling occurs strictly within folds.
3. Selects the best candidate model using Stratified 5-Fold CV on the TRAINING split only.
4. Evaluates strictly on the held-out 20% test split (never used during selection/tuning).
5. Wraps the selected model with CalibratedClassifierCV (sigmoid, cv=3) on the training
   split and reports BOTH uncalibrated and calibrated multi-class Brier score & log loss.
6. Reports Stratified 5-Fold CV alongside Block/Group-Aware StratifiedGroupKFold CV
   (grouping contiguous 4-component state blocks) and Stable-Only (stable_flag=0) metrics.
7. Trains and saves BOTH feature sets:
   - `physical_14` (DEFAULT DEPLOYMENT — 14 physical hardware sensors only)
   - `all_17` (COMPARISON — adds virtual/derived UCI indicators CE, CP, SE)
8. Computes optimal-condition baselines strictly from training-split cycles.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
)
from sklearn.model_selection import (
    StratifiedGroupKFold,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import (
    ALL_SENSORS,
    BASELINES_JSON,
    DEFAULT_FEATURE_SET,
    EVAL_IMAGES_DIR,
    EVALUATION_JSON,
    FEATURE_SETS,
    FEATURES_CSV,
    METRICS_DIR,
    OPTIMAL_WAVEFORMS_NPZ,
    RANDOM_STATE,
    SAVED_MODELS_DIR,
    SENSOR_META,
    TARGET_META,
    TARGET_ORDER,
    TEST_SIZE,
    WAVEFORMS_NPZ,
)

plt.rcParams.update({
    "figure.facecolor": "#ffffff",
    "axes.facecolor": "#f8fafc",
    "axes.edgecolor": "#cbd5e1",
    "axes.grid": True,
    "grid.color": "#e2e8f0",
    "grid.linewidth": 0.7,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9,
    "font.family": "DejaVu Sans",
})


def build_candidates() -> dict[str, Pipeline]:
    """Candidate classifiers wrapped inside scikit-learn Pipelines."""
    return {
        "LogisticRegression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=2500, random_state=RANDOM_STATE)),
        ]),
        "RandomForest": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", RandomForestClassifier(
                n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1
            )),
        ]),
        "ExtraTrees": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", ExtraTreesClassifier(
                n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1
            )),
        ]),
    }


def multiclass_brier_score(y_true: np.ndarray, y_proba: np.ndarray, classes: np.ndarray) -> float:
    """Standard multi-class Brier score: mean over samples of sum_k (p_k - y_k)^2."""
    class_to_idx = {c: i for i, c in enumerate(classes)}
    one_hot = np.zeros((len(y_true), len(classes)), dtype=float)
    for row_idx, label in enumerate(y_true):
        one_hot[row_idx, class_to_idx[label]] = 1.0
    return float(np.mean(np.sum((y_proba - one_hot) ** 2, axis=1)))


def reliability_curve_bins(
    y_true: np.ndarray, y_proba: np.ndarray, classes: np.ndarray, n_bins: int = 8
) -> list[dict]:
    """Compute real empirical accuracy vs mean predicted confidence across bins."""
    pred_idx = np.argmax(y_proba, axis=1)
    pred_label = classes[pred_idx]
    confidence = y_proba[np.arange(len(y_proba)), pred_idx]
    correct = (pred_label == y_true).astype(float)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins = []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i == n_bins - 1:
            mask = (confidence >= lo) & (confidence <= hi)
        else:
            mask = (confidence >= lo) & (confidence < hi)
        count = int(mask.sum())
        if count > 0:
            bins.append({
                "bin_low": round(float(lo), 3),
                "bin_high": round(float(hi), 3),
                "count": count,
                "mean_confidence": round(float(confidence[mask].mean()), 4),
                "empirical_accuracy": round(float(correct[mask].mean()), 4),
            })
    return bins


def extract_feature_importances(fitted_pipe: Pipeline, feature_names: list[str]) -> list[dict]:
    """Extract sorted feature importance (tree Gini importance or mean abs LR coef)."""
    clf = fitted_pipe.named_steps["clf"]
    if hasattr(clf, "feature_importances_"):
        raw = clf.feature_importances_
        method = "gini_importance"
    elif hasattr(clf, "coef_"):
        raw = np.mean(np.abs(clf.coef_), axis=0)
        total = raw.sum()
        raw = raw / total if total > 0 else raw
        method = "normalized_abs_coefficient"
    else:
        return []

    order = np.argsort(raw)[::-1][:15]
    return [
        {
            "feature": feature_names[int(idx)],
            "importance": round(float(raw[int(idx)]), 5),
            "method": method,
        }
        for idx in order
    ]


def compute_optimal_baselines(
    df: pd.DataFrame,
    waveforms: dict[str, np.ndarray],
    train_indices_by_target: dict[str, np.ndarray],
) -> tuple[dict, dict[str, np.ndarray]]:
    """
    Compute optimal-condition sensor statistics strictly from training-split cycles
    so prediction explanations never leak held-out test distributions.
    """
    baselines = {}
    opt_waveforms = {}

    all_feature_cols = [
        c for c in df.columns
        if c not in {"cycle_id", "block_id", "stable_flag", "ps4_inactive", *TARGET_ORDER}
    ]

    for target in TARGET_ORDER:
        opt_cls = TARGET_META[target]["optimal_class"]
        train_df = df.iloc[train_indices_by_target[target]]
        opt_df = train_df[train_df[target] == opt_cls]
        # Prefer stable optimal cycles if available for a cleaner baseline reference
        opt_stable_df = opt_df[opt_df["stable_flag"] == 0]
        ref_df = opt_stable_df if len(opt_stable_df) >= 30 else opt_df

        stats = {}
        for col in all_feature_cols:
            vals = ref_df[col].to_numpy(dtype=float)
            stats[col] = {
                "mean": round(float(vals.mean()), 5),
                "std": round(float(vals.std()), 5),
                "median": round(float(np.median(vals)), 5),
                "q25": round(float(np.percentile(vals, 25)), 5),
                "q75": round(float(np.percentile(vals, 75)), 5),
            }

        baselines[target] = {
            "optimal_class": opt_cls,
            "reference_cycle_count": int(len(ref_df)),
            "used_stable_only": bool(len(opt_stable_df) >= 30),
            "stats": stats,
        }

        ref_ids = ref_df["cycle_id"].to_numpy(dtype=int)
        for sensor in ALL_SENSORS:
            opt_waveforms[f"{target}__{sensor}_mean"] = waveforms[sensor][ref_ids].mean(axis=0).astype(np.float32)
            opt_waveforms[f"{target}__{sensor}_std"] = waveforms[sensor][ref_ids].std(axis=0).astype(np.float32)

    return baselines, opt_waveforms


def evaluate_feature_set(
    df: pd.DataFrame,
    fs_key: str,
    split_indices: dict[str, tuple[np.ndarray, np.ndarray]],
) -> tuple[dict, dict[str, Pipeline], dict[str, np.ndarray], dict[str, dict]]:
    """Train, calibrate, evaluate, and save models for one feature set."""
    fs_cfg = FEATURE_SETS[fs_key]
    feature_names = fs_cfg["features"]
    X_all = df[feature_names].to_numpy(dtype=float)
    stable_all = df["stable_flag"].to_numpy(dtype=int)
    block_groups = df["block_id"].to_numpy(dtype=int)

    results = {}
    fitted_uncal = {}
    saved_preds = {}
    saved_cms = {}

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    sgkf = StratifiedGroupKFold(n_splits=5)

    for target in TARGET_ORDER:
        meta = TARGET_META[target]
        y_all = df[target].to_numpy(dtype=int)
        train_idx, test_idx = split_indices[target]

        X_train, y_train = X_all[train_idx], y_all[train_idx]
        X_test, y_test = X_all[test_idx], y_all[test_idx]
        stable_test = stable_all[test_idx]

        # Contiguous single-component block audit
        t_block = (df[target].diff().fillna(0) != 0).cumsum()
        blocks_per_cls = df.groupby(t_block)[target].first().value_counts().sort_index()
        min_single_blocks = int(blocks_per_cls.min())

        # 1. Compare candidate models using Stratified 5-Fold CV on TRAINING split only
        candidates = build_candidates()
        candidate_cv = {}
        best_name = None
        best_cv_f1 = -1.0

        for name, pipe in candidates.items():
            f1_scores = cross_val_score(pipe, X_train, y_train, cv=skf, scoring="f1_macro", n_jobs=-1)
            acc_scores = cross_val_score(pipe, X_train, y_train, cv=skf, scoring="accuracy", n_jobs=-1)
            candidate_cv[name] = {
                "cv_macro_f1_mean": round(float(f1_scores.mean()), 4),
                "cv_macro_f1_std": round(float(f1_scores.std()), 4),
                "cv_accuracy_mean": round(float(acc_scores.mean()), 4),
                "cv_accuracy_std": round(float(acc_scores.std()), 4),
            }
            if float(f1_scores.mean()) > best_cv_f1:
                best_cv_f1 = float(f1_scores.mean())
                best_name = name

        # 2. Fit selected uncalibrated pipeline on training split
        uncal_model = clone(candidates[best_name])
        uncal_model.fit(X_train, y_train)
        classes = uncal_model.named_steps["clf"].classes_

        uncal_proba = uncal_model.predict_proba(X_test)
        uncal_pred = uncal_model.predict(X_test)
        uncal_brier = multiclass_brier_score(y_test, uncal_proba, classes)
        uncal_logloss = float(log_loss(y_test, uncal_proba, labels=classes))

        # 3. Calibrate probabilities strictly on training split
        cal_model = CalibratedClassifierCV(
            estimator=clone(candidates[best_name]),
            method="sigmoid",
            cv=3,
        )
        cal_model.fit(X_train, y_train)
        cal_classes = cal_model.classes_
        cal_proba = cal_model.predict_proba(X_test)
        cal_pred = cal_model.predict(X_test)

        cal_brier = multiclass_brier_score(y_test, cal_proba, cal_classes)
        cal_logloss = float(log_loss(y_test, cal_proba, labels=cal_classes))
        rel_bins = reliability_curve_bins(y_test, cal_proba, cal_classes, n_bins=8)

        # Save deployed calibrated pipeline + metadata bundle
        bundle_path = SAVED_MODELS_DIR / f"{fs_key}_{target}.joblib"
        joblib.dump(
            {
                "model": cal_model,
                "uncalibrated_model": uncal_model,
                "model_name": best_name,
                "calibration_method": "sigmoid (Platt scaling, cv=3 on training split)",
                "feature_set": fs_key,
                "feature_names": feature_names,
                "classes": [int(c) for c in cal_classes],
                "target": target,
                "test_brier_score": round(cal_brier, 5),
                "test_log_loss": round(cal_logloss, 5),
                "test_cycle_ids": [int(df.iloc[i]["cycle_id"]) for i in test_idx],
            },
            bundle_path,
        )

        # 4. Held-out test metrics (calibrated model)
        test_acc = float(accuracy_score(y_test, cal_pred))
        test_f1_macro = float(f1_score(y_test, cal_pred, average="macro"))
        test_f1_weighted = float(f1_score(y_test, cal_pred, average="weighted"))
        uncal_acc = float(accuracy_score(y_test, uncal_pred))
        uncal_f1_macro = float(f1_score(y_test, uncal_pred, average="macro"))

        report_dict = classification_report(
            y_test, cal_pred, labels=meta["classes"], output_dict=True, zero_division=0
        )
        per_class = {}
        for cls in meta["classes"]:
            s_cls = str(cls)
            if s_cls in report_dict:
                per_class[s_cls] = {
                    "label": meta["labels"][cls],
                    "precision": round(float(report_dict[s_cls]["precision"]), 4),
                    "recall": round(float(report_dict[s_cls]["recall"]), 4),
                    "f1": round(float(report_dict[s_cls]["f1-score"]), 4),
                    "support": int(report_dict[s_cls]["support"]),
                }

        cm = confusion_matrix(y_test, cal_pred, labels=meta["classes"])

        # 5. Stable-only subset evaluation on held-out test split (stable_flag == 0)
        stable_mask = stable_test == 0
        n_stable_test = int(stable_mask.sum())
        stable_metrics = None
        if n_stable_test > 0:
            y_st = y_test[stable_mask]
            p_st = cal_pred[stable_mask]
            present_classes = sorted(set(y_st.tolist()))
            stable_metrics = {
                "n_test_stable": n_stable_test,
                "classes_present": present_classes,
                "accuracy": round(float(accuracy_score(y_st, p_st)), 4),
                "macro_f1": round(float(f1_score(y_st, p_st, labels=present_classes, average="macro", zero_division=0)), 4),
                "weighted_f1": round(float(f1_score(y_st, p_st, average="weighted", zero_division=0)), 4),
            }

        # 6. Leakage-aware Group/Block CV across the 194 4-component state blocks
        group_f1s = []
        group_accs = []
        group_skipped_folds = 0
        for g_tr, g_te in sgkf.split(X_all, y_all, groups=block_groups):
            if len(np.unique(y_all[g_tr])) < len(meta["classes"]):
                group_skipped_folds += 1
                continue
            g_pipe = clone(candidates[best_name])
            g_pipe.fit(X_all[g_tr], y_all[g_tr])
            g_pred = g_pipe.predict(X_all[g_te])
            group_accs.append(float(accuracy_score(y_all[g_te], g_pred)))
            group_f1s.append(float(f1_score(y_all[g_te], g_pred, average="macro", zero_division=0)))

        group_cv = {
            "method": "StratifiedGroupKFold (5 folds grouped by 194 4-component state blocks)",
            "valid_folds": len(group_f1s),
            "skipped_folds": group_skipped_folds,
            "single_component_min_blocks_per_class": min_single_blocks,
            "macro_f1_mean": round(float(np.mean(group_f1s)), 4) if group_f1s else None,
            "macro_f1_std": round(float(np.std(group_f1s)), 4) if group_f1s else None,
            "accuracy_mean": round(float(np.mean(group_accs)), 4) if group_accs else None,
            "note": (
                "Single-component regime caveat: Cooler has only 1 contiguous block per class "
                "(2 transitions total), so combined-block CV still shares the same thermal regime."
                if target == "cooler"
                else "Tests generalization across unseen 4-component operating state blocks."
            ),
        }

        feat_imp = extract_feature_importances(uncal_model, feature_names)

        # Calibration quality label (honest threshold on multi-class Brier score)
        if cal_brier <= 0.05:
            cal_quality = "Well calibrated (very low Brier score)"
        elif cal_brier <= 0.15:
            cal_quality = "Moderately calibrated"
        else:
            cal_quality = "Limited calibration — interpret confidence cautiously"

        results[target] = {
            "target": target,
            "name": meta["name"],
            "selected_model": best_name,
            "calibration_method": "sigmoid (Platt scaling, cv=3)",
            "calibration_quality": cal_quality,
            "n_train": int(len(train_idx)),
            "n_test": int(len(test_idx)),
            "classes": meta["classes"],
            "candidate_cv_train_only": candidate_cv,
            "test_metrics_calibrated": {
                "accuracy": round(test_acc, 4),
                "macro_f1": round(test_f1_macro, 4),
                "weighted_f1": round(test_f1_weighted, 4),
                "brier_score": round(cal_brier, 5),
                "log_loss": round(cal_logloss, 5),
            },
            "test_metrics_uncalibrated": {
                "accuracy": round(uncal_acc, 4),
                "macro_f1": round(uncal_f1_macro, 4),
                "brier_score": round(uncal_brier, 5),
                "log_loss": round(uncal_logloss, 5),
            },
            "brier_improved_by_calibration": bool(cal_brier < uncal_brier),
            "logloss_improved_by_calibration": bool(cal_logloss < uncal_logloss),
            "reliability_bins": rel_bins,
            "per_class": per_class,
            "confusion_matrix": cm.tolist(),
            "stable_only_test_metrics": stable_metrics,
            "group_cv_block_aware": group_cv,
            "top_features": feat_imp,
            "model_file": bundle_path.name,
        }

        fitted_uncal[target] = uncal_model
        saved_preds[target] = cal_proba
        saved_cms[target] = {"cm": cm, "classes": meta["classes"]}

        print(
            f"[train] {fs_key:11s} | {target:11s} | {best_name:18s} "
            f"| Acc={test_acc:.4f} | MacroF1={test_f1_macro:.4f} "
            f"| Brier={cal_brier:.4f} (uncal {uncal_brier:.4f}) "
            f"| GroupCV_F1={group_cv['macro_f1_mean']}"
        )

    return results, fitted_uncal, saved_preds, saved_cms


def plot_confusion_matrices(eval_data: dict, fs_key: str, out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 9.2))
    for ax, target in zip(axes.ravel(), TARGET_ORDER):
        info = eval_data["feature_sets"][fs_key]["targets"][target]
        cm = np.array(info["confusion_matrix"])
        classes = info["classes"]
        im = ax.imshow(cm, cmap="Blues", aspect="auto")
        ax.set_xticks(range(len(classes)))
        ax.set_yticks(range(len(classes)))
        ax.set_xticklabels([str(c) for c in classes])
        ax.set_yticklabels([str(c) for c in classes])
        ax.set_xlabel("Predicted Condition")
        ax.set_ylabel("Recorded True Condition")
        ax.set_title(
            f"{info['name']} — {info['selected_model']}\n"
            f"Test Acc: {info['test_metrics_calibrated']['accuracy']:.3f} | "
            f"Macro F1: {info['test_metrics_calibrated']['macro_f1']:.3f}"
        )
        vmax = cm.max() if cm.max() > 0 else 1
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                val = int(cm[i, j])
                ax.text(
                    j, i, str(val),
                    ha="center", va="center",
                    color="#ffffff" if val > vmax * 0.55 else "#0f172a",
                    fontsize=10, fontweight="bold",
                )
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle(
        "Held-Out Test Confusion Matrices — Deployed 14 Physical Sensor Models (Calibrated)",
        fontsize=12.8, fontweight="bold", y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_feature_importances(eval_data: dict, fs_key: str, out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.8))
    for ax, target in zip(axes.ravel(), TARGET_ORDER):
        info = eval_data["feature_sets"][fs_key]["targets"][target]
        top = info["top_features"][:10][::-1]
        names = [d["feature"] for d in top]
        vals = [d["importance"] for d in top]
        colors = [
            "#b45309" if SENSOR_META[n.split("_")[0]]["type"] == "virtual" else "#1d5fa7"
            for n in names
        ]
        ax.barh(names, vals, color=colors, edgecolor="#0f172a", linewidth=0.4)
        ax.set_title(f"{info['name']} — Top 10 Features ({info['selected_model']})")
        ax.set_xlabel("Relative Importance")

    fig.suptitle(
        "Top 10 Driving Physical Features per Component Model (14 Physical Sensors)",
        fontsize=12.8, fontweight="bold", y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_calibration_curves(eval_data: dict, fs_key: str, out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.4))
    for ax, target in zip(axes.ravel(), TARGET_ORDER):
        info = eval_data["feature_sets"][fs_key]["targets"][target]
        bins = info["reliability_bins"]
        ax.plot([0, 1], [0, 1], linestyle="--", color="#64748b", linewidth=1.2, label="Perfect calibration")
        if bins:
            xs = [b["mean_confidence"] for b in bins]
            ys = [b["empirical_accuracy"] for b in bins]
            sizes = [max(25, min(220, b["count"] * 0.9)) for b in bins]
            ax.plot(xs, ys, color="#0f766e", linewidth=1.8, marker="o", markersize=6, label="Calibrated model")
            ax.scatter(xs, ys, s=sizes, color="#0f766e", alpha=0.28)
        b_cal = info["test_metrics_calibrated"]["brier_score"]
        b_unc = info["test_metrics_uncalibrated"]["brier_score"]
        ax.set_title(
            f"{info['name']}\n"
            f"Brier: {b_cal:.4f} (cal) vs {b_unc:.4f} (uncal)"
        )
        ax.set_xlabel("Mean Predicted Confidence")
        ax.set_ylabel("Empirical Accuracy (Held-Out Test)")
        ax.set_xlim(-0.02, 1.03)
        ax.set_ylim(-0.02, 1.05)
        ax.legend(loc="upper left", fontsize=8.2)

    fig.suptitle(
        "Probability Calibration Reliability Diagrams — Held-Out Test Set (14 Physical Sensors)",
        fontsize=12.6, fontweight="bold", y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_physical_vs_all17(eval_data: dict, out_path: Path) -> None:
    labels = [TARGET_META[t]["short_name"] for t in TARGET_ORDER]
    x = np.arange(len(labels))
    w = 0.35

    f1_p = [eval_data["feature_sets"]["physical_14"]["targets"][t]["test_metrics_calibrated"]["macro_f1"] for t in TARGET_ORDER]
    f1_a = [eval_data["feature_sets"]["all_17"]["targets"][t]["test_metrics_calibrated"]["macro_f1"] for t in TARGET_ORDER]
    acc_p = [eval_data["feature_sets"]["physical_14"]["targets"][t]["test_metrics_calibrated"]["accuracy"] for t in TARGET_ORDER]
    acc_a = [eval_data["feature_sets"]["all_17"]["targets"][t]["test_metrics_calibrated"]["accuracy"] for t in TARGET_ORDER]

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.9), sharey=True)
    for ax, v_p, v_a, metric_name in [
        (axes[0], f1_p, f1_a, "Held-Out Test Macro F1"),
        (axes[1], acc_p, acc_a, "Held-Out Test Accuracy"),
    ]:
        b1 = ax.bar(x - w / 2, v_p, w, label="14 Physical Sensors (Deployed)", color="#1d5fa7", edgecolor="#0f172a", linewidth=0.5)
        b2 = ax.bar(x + w / 2, v_a, w, label="17 Sensors (+ Virtual CE, CP, SE)", color="#b45309", edgecolor="#0f172a", linewidth=0.5)
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_title(metric_name)
        ax.set_ylabel("Score")
        ax.set_ylim(0.7, 1.04)
        for bars in (b1, b2):
            for bar in bars:
                val = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, val + 0.005, f"{val:.3f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
        ax.legend(loc="lower right", fontsize=8.1)

    fig.suptitle(
        "Feature Set Comparison: 14 Physical Sensors vs. 17 Sensors (Including Virtual CE, CP, SE)",
        fontsize=12.4, fontweight="bold", y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_cv_comparison(eval_data: dict, fs_key: str, out_path: Path) -> None:
    labels = [TARGET_META[t]["short_name"] for t in TARGET_ORDER]
    x = np.arange(len(labels))
    w = 0.35

    strat_f1 = []
    group_f1 = []
    for t in TARGET_ORDER:
        info = eval_data["feature_sets"][fs_key]["targets"][t]
        best = info["selected_model"]
        strat_f1.append(info["candidate_cv_train_only"][best]["cv_macro_f1_mean"])
        gv = info["group_cv_block_aware"]["macro_f1_mean"]
        group_f1.append(gv if gv is not None else 0.0)

    fig, ax = plt.subplots(figsize=(10.2, 4.9))
    b1 = ax.bar(x - w / 2, strat_f1, w, label="Stratified 5-Fold CV (Train Split)", color="#0f766e", edgecolor="#0f172a", linewidth=0.5)
    b2 = ax.bar(x + w / 2, group_f1, w, label="StratifiedGroupKFold (194 Combined Blocks)", color="#475569", edgecolor="#0f172a", linewidth=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Macro F1 Score")
    ax.set_ylim(0.5, 1.06)
    ax.set_title("Leakage Audit: Stratified 5-Fold CV vs. Block-Aware Group CV (14 Physical Sensors)")
    for bars in (b1, b2):
        for bar in bars:
            val = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, val + 0.008, f"{val:.3f}", ha="center", va="bottom", fontsize=8.3, fontweight="bold")
    ax.legend(loc="lower right", fontsize=8.6)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_training() -> None:
    SAVED_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    EVAL_IMAGES_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(FEATURES_CSV)
    with np.load(WAVEFORMS_NPZ) as npz:
        waveforms = {k: npz[k] for k in npz.files}

    # Reproducible per-target stratified 80/20 split (shared identically across both feature sets)
    indices = np.arange(len(df))
    split_indices: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    train_indices_by_target: dict[str, np.ndarray] = {}
    split_summary: dict[str, dict] = {}

    for target in TARGET_ORDER:
        y = df[target].to_numpy(dtype=int)
        tr_idx, te_idx = train_test_split(
            indices, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
        )
        split_indices[target] = (tr_idx, te_idx)
        train_indices_by_target[target] = tr_idx
        split_summary[target] = {
            "n_train": int(len(tr_idx)),
            "n_test": int(len(te_idx)),
            "test_cycle_ids": [int(df.iloc[i]["cycle_id"]) for i in te_idx],
        }

    # Compute strictly train-only optimal-condition baselines
    baselines, opt_waveforms = compute_optimal_baselines(df, waveforms, train_indices_by_target)
    with open(BASELINES_JSON, "w", encoding="utf-8") as f:
        json.dump(baselines, f, indent=2)
    np.savez_compressed(OPTIMAL_WAVEFORMS_NPZ, **opt_waveforms)
    print(f"[train] Saved train-only optimal baselines to {BASELINES_JSON}")

    # Train & evaluate BOTH feature sets on identical splits
    eval_data = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "default_feature_set": DEFAULT_FEATURE_SET,
        "excluded_columns": ["cycle_id", "block_id", "stable_flag", "ps4_inactive", *TARGET_ORDER],
        "split_method": "Stratified 80/20 hold-out per target, identical across both feature sets; scaling and calibration fitted strictly on training split.",
        "splits": {
            t: {"n_train": v["n_train"], "n_test": v["n_test"]}
            for t, v in split_summary.items()
        },
        "feature_sets": {},
    }

    for fs_key in ["physical_14", "all_17"]:
        fs_cfg = FEATURE_SETS[fs_key]
        print(f"\n[train] === Feature Set: {fs_key} ({len(fs_cfg['features'])} features) ===")
        targets_res, _, _, _ = evaluate_feature_set(df, fs_key, split_indices)
        eval_data["feature_sets"][fs_key] = {
            "label": fs_cfg["label"],
            "description": fs_cfg["description"],
            "sensors": fs_cfg["sensors"],
            "n_sensors": len(fs_cfg["sensors"]),
            "n_features": len(fs_cfg["features"]),
            "targets": targets_res,
        }

    # Save exact held-out test membership flags for every cycle (used by Replay UI)
    test_sets = {t: set(split_summary[t]["test_cycle_ids"]) for t in TARGET_ORDER}
    eval_data["cycles_in_all_test_splits"] = sorted(set.intersection(*test_sets.values()))
    eval_data["cycles_in_any_test_split_count"] = len(set.union(*test_sets.values()))

    with open(EVALUATION_JSON, "w", encoding="utf-8") as f:
        json.dump(eval_data, f, indent=2)
    print(f"\n[train] Saved verified evaluation metrics to {EVALUATION_JSON}")

    # Generate real evaluation plots
    plot_confusion_matrices(eval_data, DEFAULT_FEATURE_SET, EVAL_IMAGES_DIR / "confusion_matrices_physical.png")
    plot_feature_importances(eval_data, DEFAULT_FEATURE_SET, EVAL_IMAGES_DIR / "feature_importance_physical.png")
    plot_calibration_curves(eval_data, DEFAULT_FEATURE_SET, EVAL_IMAGES_DIR / "calibration_curves_physical.png")
    plot_physical_vs_all17(eval_data, EVAL_IMAGES_DIR / "physical_vs_all17_comparison.png")
    plot_cv_comparison(eval_data, DEFAULT_FEATURE_SET, EVAL_IMAGES_DIR / "cv_comparison_stratified_vs_group.png")
    print(f"[train] Generated 5 evaluation charts in {EVAL_IMAGES_DIR}")


if __name__ == "__main__":
    run_training()
