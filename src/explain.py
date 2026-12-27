"""
Inference, local deviation explanation, and evidence-based alert engine.

Strictly separates:
- MEASURED values (or clearly tagged USER-ENTERED input)
- MODEL PREDICTIONS (with calibrated probabilities & calibration metadata)
- EVIDENCE-BASED RECOMMENDATIONS (deterministic engineering rules linked to
  measured sensor deviations vs. training-split optimal baselines)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import (
    ALL_SENSORS,
    BASELINES_JSON,
    DEFAULT_FEATURE_SET,
    EVALUATION_JSON,
    FEATURE_SETS,
    FEATURES_CSV,
    OPTIMAL_WAVEFORMS_NPZ,
    SAVED_MODELS_DIR,
    SENSOR_META,
    STABLE_FLAG_LABELS,
    TARGET_META,
    TARGET_ORDER,
    WAVEFORMS_NPZ,
)

# Deterministic, evidence-grounded maintenance recommendations.
# Never invents work-order IDs, maintenance logs, or future failure dates.
RECOMMENDATION_RULES: dict[str, dict[int, dict[str, str]]] = {
    "cooler": {
        100: {
            "title": "Cooler operating at full efficiency",
            "action": "Continue routine condition monitoring during scheduled checks.",
        },
        20: {
            "title": "Cooler efficiency reduced — schedule inspection",
            "action": "Inspect heat exchanger surfaces for fouling, verify cooling-water flow (FS2), and check thermal trend across TS1–TS4.",
        },
        3: {
            "title": "Cooler close to total failure — priority maintenance",
            "action": "Prioritize immediate cooler circuit inspection (cooling fan/water supply, bypass valve, oil heat-exchanger blockage) to prevent thermal stress.",
        },
    },
    "valve": {
        100: {
            "title": "Valve switching optimal",
            "action": "Continue routine monitoring of switching pressure response.",
        },
        90: {
            "title": "Minor valve switching lag detected",
            "action": "Plan valve inspection at next maintenance window; monitor PS1/PS2 response peaks and cycle switching consistency.",
        },
        80: {
            "title": "Severe valve switching lag — schedule corrective service",
            "action": "Inspect proportional/directional valve spool wear, solenoid actuation, and hydraulic oil contamination; verify pressure response trends.",
        },
        73: {
            "title": "Valve close to total failure — priority maintenance",
            "action": "Prioritize valve replacement/overhaul and verify pressure control safety margins before continued heavy load cycles.",
        },
    },
    "pump": {
        0: {
            "title": "No internal pump leakage indicated",
            "action": "Continue routine monitoring of volume flow (FS1) and motor power (EPS1).",
        },
        1: {
            "title": "Weak internal pump leakage indicated",
            "action": "Track FS1 flow trend and motor power draw for progressive drop; check pump case-drain line and oil viscosity during next service.",
        },
        2: {
            "title": "Severe internal pump leakage — priority maintenance",
            "action": "Schedule pump volumetric efficiency test, inspect internal seals/wear plates, and prepare pump repair/replacement.",
        },
    },
    "accumulator": {
        130: {
            "title": "Accumulator pre-charge pressure optimal",
            "action": "Continue routine pressure damping monitoring.",
        },
        115: {
            "title": "Slightly reduced accumulator pressure",
            "action": "Verify nitrogen pre-charge pressure during the next planned downtime; watch PS1/PS2 pressure ripple.",
        },
        100: {
            "title": "Severely reduced accumulator pressure — schedule service",
            "action": "Recharge and leak-test accumulator bladder/piston assembly; check pressure relief and damping behavior.",
        },
        90: {
            "title": "Accumulator close to total failure — priority maintenance",
            "action": "Isolate and inspect accumulator bladder/gas valve immediately; degraded damping increases hydraulic shock risk.",
        },
    },
}

SEVERITY_RANK = {"optimal": 0, "warning": 1, "critical": 2}


def format_feature_label(feature_name: str) -> str:
    parts = feature_name.split("_", 1)
    if len(parts) != 2:
        return feature_name
    sensor, stat = parts
    stat_label = stat.replace("_", " ")
    return f"{sensor} ({stat_label})"


class PredictiveMaintenanceEngine:
    """Loads verified artifacts once and serves predictions + explanations."""

    def __init__(self) -> None:
        self.features_df = pd.read_csv(FEATURES_CSV)
        with np.load(WAVEFORMS_NPZ) as npz:
            self.waveforms = {k: npz[k] for k in npz.files}
        with np.load(OPTIMAL_WAVEFORMS_NPZ) as npz:
            self.optimal_waveforms = {k: npz[k] for k in npz.files}
        with open(BASELINES_JSON, encoding="utf-8") as f:
            self.baselines = json.load(f)
        with open(EVALUATION_JSON, encoding="utf-8") as f:
            self.evaluation = json.load(f)

        self.models: dict[str, dict[str, dict]] = {}
        for fs_key in FEATURE_SETS:
            self.models[fs_key] = {}
            for target in TARGET_ORDER:
                path = SAVED_MODELS_DIR / f"{fs_key}_{target}.joblib"
                self.models[fs_key][target] = joblib.load(path)

    def get_cycle_split_status(self, cycle_id: int) -> dict[str, bool]:
        status = {}
        for target in TARGET_ORDER:
            bundle = self.models[DEFAULT_FEATURE_SET][target]
            status[target] = cycle_id in set(bundle["test_cycle_ids"])
        return status

    def _explain_evidence(
        self,
        target: str,
        feature_dict: dict[str, float],
        feature_set: str,
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        """
        Compute local evidence by comparing top model-important features for this
        component against the training-split optimal-condition baseline.
        """
        top_feats = self.evaluation["feature_sets"][feature_set]["targets"][target]["top_features"]
        baseline_stats = self.baselines[target]["stats"]

        evidence = []
        for item in top_feats[:top_k]:
            fname = item["feature"]
            sensor = fname.split("_", 1)[0]
            unit = SENSOR_META[sensor]["unit"]
            val = float(feature_dict[fname])
            b = baseline_stats[fname]
            b_mean = float(b["mean"])
            b_std = float(b["std"])
            delta = val - b_mean
            z_score = (delta / b_std) if b_std > 1e-9 else 0.0

            if abs(z_score) >= 2.0:
                status = "significant_deviation"
            elif abs(z_score) >= 1.0:
                status = "moderate_deviation"
            else:
                status = "near_optimal"

            evidence.append({
                "feature": fname,
                "label": format_feature_label(fname),
                "sensor": sensor,
                "sensor_type": SENSOR_META[sensor]["type"],
                "unit": unit,
                "value": round(val, 3),
                "optimal_baseline_mean": round(b_mean, 3),
                "optimal_baseline_std": round(b_std, 3),
                "delta_from_optimal": round(delta, 3),
                "z_score": round(z_score, 2),
                "importance": item["importance"],
                "status": status,
            })
        return evidence

    def predict_features(
        self,
        feature_dict: dict[str, float],
        feature_set: str = DEFAULT_FEATURE_SET,
        source_type: str = "measured_recorded_cycle",
    ) -> dict[str, Any]:
        """Run calibrated predictions across all 4 components with explanations & alerts."""
        if feature_set not in FEATURE_SETS:
            raise ValueError(f"Unsupported feature_set '{feature_set}'. Choose one of {list(FEATURE_SETS)}")

        req_features = FEATURE_SETS[feature_set]["features"]
        missing = [c for c in req_features if c not in feature_dict]
        if missing:
            raise ValueError(f"Missing {len(missing)} required features, e.g.: {missing[:8]}")

        X_row = np.array([[float(feature_dict[c]) for c in req_features]], dtype=float)
        if not np.isfinite(X_row).all():
            raise ValueError("Input features contain NaN or infinite values.")

        predictions = {}
        alerts = []
        worst_rank = 0

        for target in TARGET_ORDER:
            meta = TARGET_META[target]
            bundle = self.models[feature_set][target]
            eval_info = self.evaluation["feature_sets"][feature_set]["targets"][target]

            model = bundle["model"]
            classes = bundle["classes"]
            proba = model.predict_proba(X_row)[0]
            best_idx = int(np.argmax(proba))
            pred_class = int(classes[best_idx])
            confidence = float(proba[best_idx])
            severity = meta["severity"][pred_class]
            worst_rank = max(worst_rank, SEVERITY_RANK[severity])

            prob_dist = [
                {
                    "class": int(c),
                    "label": meta["labels"][int(c)],
                    "severity": meta["severity"][int(c)],
                    "probability": round(float(p), 4),
                }
                for c, p in zip(classes, proba)
            ]

            evidence = self._explain_evidence(target, feature_dict, feature_set, top_k=5)
            rule = RECOMMENDATION_RULES[target][pred_class]

            predictions[target] = {
                "target": target,
                "name": meta["name"],
                "short_name": meta["short_name"],
                "predicted_class": pred_class,
                "predicted_label": meta["labels"][pred_class],
                "severity": severity,
                "confidence": round(confidence, 4),
                "confidence_is_calibrated": True,
                "calibration_method": bundle["calibration_method"],
                "calibration_quality": eval_info["calibration_quality"],
                "model_name": bundle["model_name"],
                "test_brier_score": bundle["test_brier_score"],
                "test_log_loss": bundle["test_log_loss"],
                "probabilities": prob_dist,
                "evidence_features": evidence,
                "baseline_ref_count": self.baselines[target]["reference_cycle_count"],
            }

            if severity in ("warning", "critical"):
                sig_drivers = [
                    f"{e['label']}={e['value']} {e['unit']} ({e['delta_from_optimal']:+.2f} vs optimal, z={e['z_score']:+.1f}σ)"
                    for e in evidence
                    if e["status"] in ("significant_deviation", "moderate_deviation")
                ][:3]
                alerts.append({
                    "component": meta["short_name"],
                    "target": target,
                    "severity": severity,
                    "title": rule["title"],
                    "predicted_basis": meta["labels"][pred_class],
                    "calibrated_confidence": round(confidence, 4),
                    "supporting_evidence": sig_drivers if sig_drivers else [
                        f"Top model indicator: {evidence[0]['label']}={evidence[0]['value']} {evidence[0]['unit']}"
                    ],
                    "recommendation": rule["action"],
                })

        # Sort critical alerts first
        alerts.sort(key=lambda a: SEVERITY_RANK[a["severity"]], reverse=True)
        overall_severity = {0: "optimal", 1: "warning", 2: "critical"}[worst_rank]

        # Channel quality check for PS4
        channel_warnings = []
        ps4_mean = float(feature_dict.get("PS4_mean", 1.0))
        ps4_std = float(feature_dict.get("PS4_std", 1.0))
        if abs(ps4_mean) < 1e-6 or ps4_std < 1e-6:
            channel_warnings.append(
                "PS4 channel is zero/constant for this cycle (observed in 1,239 of 2,205 UCI cycles)."
            )

        return {
            "source_type": source_type,
            "feature_set": feature_set,
            "feature_set_label": FEATURE_SETS[feature_set]["label"],
            "overall_status": overall_severity,
            "predictions": predictions,
            "alerts": alerts,
            "channel_warnings": channel_warnings,
            "scope_disclaimer": (
                "Current cycle component condition assessment only — NOT future breakdown dates, "
                "Remaining Useful Life (RUL), or live IoT telemetry."
            ),
        }

    def get_cycle_payload(self, cycle_id: int, feature_set: str = DEFAULT_FEATURE_SET) -> dict[str, Any]:
        if cycle_id < 0 or cycle_id >= len(self.features_df):
            raise IndexError(f"cycle_id {cycle_id} out of range [0, {len(self.features_df) - 1}]")

        row = self.features_df.iloc[cycle_id]
        feature_dict = {
            c: float(row[c])
            for c in self.features_df.columns
            if c not in {"cycle_id", "block_id", "stable_flag", "ps4_inactive", *TARGET_ORDER}
        }

        inference = self.predict_features(
            feature_dict, feature_set=feature_set, source_type="measured_recorded_cycle"
        )

        # Build MEASURED sensor summaries (explicitly separating physical vs virtual)
        sensor_readings = {}
        for s in ALL_SENSORS:
            meta = SENSOR_META[s]
            sensor_readings[s] = {
                "sensor": s,
                "label": meta["label"],
                "quantity": meta["quantity"],
                "unit": meta["unit"],
                "group": meta["group"],
                "type": meta["type"],
                "hz": meta["hz"],
                "mean": round(float(row[f"{s}_mean"]), 3),
                "std": round(float(row[f"{s}_std"]), 3),
                "min": round(float(row[f"{s}_min"]), 3),
                "max": round(float(row[f"{s}_max"]), 3),
                "median": round(float(row[f"{s}_median"]), 3),
                "delta_mean": round(float(row[f"{s}_delta_mean"]), 3),
                "is_inactive": bool(s == "PS4" and int(row["ps4_inactive"]) == 1),
            }

        # Real 1 Hz waveforms (exact 1s bin averages)
        waveforms_1hz = {
            s: [round(float(v), 3) for v in self.waveforms[s][cycle_id]]
            for s in ALL_SENSORS
        }

        # Reference optimal 1 Hz waveform means (strictly from training split)
        opt_waveforms_1hz = {}
        for s in ["PS1", "PS2", "FS1", "FS2", "TS1", "TS2", "VS1", "EPS1"]:
            opt_waveforms_1hz[s] = {
                "mean": [round(float(v), 3) for v in self.optimal_waveforms[f"cooler__{s}_mean"]],
            }
        # Use target-relevant optimal baseline per key sensor
        for s in ["PS1", "PS2", "PS3", "PS4", "EPS1"]:
            opt_waveforms_1hz[s] = {
                "mean": [round(float(v), 3) for v in self.optimal_waveforms[f"accumulator__{s}_mean"]],
            }
        for s in ["FS1"]:
            opt_waveforms_1hz[s] = {
                "mean": [round(float(v), 3) for v in self.optimal_waveforms[f"pump__{s}_mean"]],
            }

        # Validation-only ground truth from profile.txt
        ground_truth = {}
        split_status = self.get_cycle_split_status(cycle_id)
        for target in TARGET_ORDER:
            true_cls = int(row[target])
            pred_cls = inference["predictions"][target]["predicted_class"]
            ground_truth[target] = {
                "class": true_cls,
                "label": TARGET_META[target]["labels"][true_cls],
                "severity": TARGET_META[target]["severity"][true_cls],
                "in_held_out_test_set": bool(split_status[target]),
                "matches_prediction": bool(true_cls == pred_cls),
            }

        stable_flag = int(row["stable_flag"])

        return {
            "cycle_id": cycle_id,
            "data_mode": "RECORDED_OFFLINE_REPLAY",
            "measured": {
                "stable_flag": stable_flag,
                "stable_label": STABLE_FLAG_LABELS[stable_flag],
                "block_id": int(row["block_id"]),
                "ps4_inactive": bool(int(row["ps4_inactive"]) == 1),
                "sensors": sensor_readings,
                "waveforms_1hz": waveforms_1hz,
            },
            "reference_optimal_waveforms_1hz": opt_waveforms_1hz,
            "model_prediction": {
                "feature_set": inference["feature_set"],
                "feature_set_label": inference["feature_set_label"],
                "overall_status": inference["overall_status"],
                "components": inference["predictions"],
            },
            "evidence_based_alerts": inference["alerts"],
            "channel_warnings": inference["channel_warnings"],
            "validation_ground_truth": ground_truth,
            "scope_disclaimer": inference["scope_disclaimer"],
        }
