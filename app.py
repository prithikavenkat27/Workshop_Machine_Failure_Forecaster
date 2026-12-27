"""
Flask web application for Workshop Machine Failure Forecaster.

Serves an offline recorded-cycle replay dashboard and REST API backed strictly by:
- Real UCI Condition Monitoring of Hydraulic Systems sensor data
- Trained & calibrated scikit-learn Pipelines (default: 14 physical sensors)
- Real evaluation metrics from models/metrics/evaluation.json
- Deterministic evidence-based maintenance recommendations
"""

from __future__ import annotations

import io
import json
from typing import Any

import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request

from config import (
    ALL_SENSORS,
    DATASET_CITATION,
    DEFAULT_FEATURE_SET,
    EDA_SUMMARY_JSON,
    EVALUATION_JSON,
    FEATURE_SETS,
    PHYSICAL_SENSORS,
    RAW_DATA_DIR,
    RAW_DATA_DIR_NOTE,
    SENSOR_META,
    TARGET_META,
    TARGET_ORDER,
    VIRTUAL_SENSORS,
)
from src.explain import PredictiveMaintenanceEngine

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # 10 MB CSV upload limit

# Load verified artifacts once at startup
ENGINE = PredictiveMaintenanceEngine()

with open(EDA_SUMMARY_JSON, encoding="utf-8") as _f:
    EDA_SUMMARY = json.load(_f)

with open(EVALUATION_JSON, encoding="utf-8") as _f:
    EVALUATION_DATA = json.load(_f)


def _common_context(active_page: str) -> dict[str, Any]:
    return {
        "active_page": active_page,
        "n_cycles": int(EDA_SUMMARY["n_cycles"]),
        "default_feature_set": DEFAULT_FEATURE_SET,
        "default_feature_set_label": FEATURE_SETS[DEFAULT_FEATURE_SET]["label"],
        "citation": DATASET_CITATION,
        "raw_data_dir_note": RAW_DATA_DIR_NOTE,
    }


# ---------------------------------------------------------------------------
# HTML Pages
# ---------------------------------------------------------------------------

@app.route("/")
def index():
    return render_template("index.html", **_common_context("dashboard"))


@app.route("/trends")
def trends():
    return render_template(
        "trends.html",
        sensor_meta=SENSOR_META,
        physical_sensors=PHYSICAL_SENSORS,
        virtual_sensors=VIRTUAL_SENSORS,
        **_common_context("trends"),
    )


@app.route("/analyze")
def analyze():
    return render_template(
        "analyze.html",
        physical_sensors=PHYSICAL_SENSORS,
        virtual_sensors=VIRTUAL_SENSORS,
        sensor_meta=SENSOR_META,
        feature_sets={
            k: {"label": v["label"], "description": v["description"], "n_features": len(v["features"])}
            for k, v in FEATURE_SETS.items()
        },
        **_common_context("analyze"),
    )


@app.route("/performance")
def performance():
    return render_template(
        "performance.html",
        evaluation=EVALUATION_DATA,
        eda=EDA_SUMMARY,
        target_order=TARGET_ORDER,
        target_meta=TARGET_META,
        sensor_meta=SENSOR_META,
        physical_sensors=PHYSICAL_SENSORS,
        virtual_sensors=VIRTUAL_SENSORS,
        **_common_context("performance"),
    )


# ---------------------------------------------------------------------------
# REST API
# ---------------------------------------------------------------------------

@app.route("/api/overview")
def api_overview():
    return jsonify({
        "data_mode": "RECORDED_OFFLINE_REPLAY",
        "connected_to_live_hardware": False,
        "raw_data_dir": str(RAW_DATA_DIR),
        "raw_data_dir_note": RAW_DATA_DIR_NOTE,
        "citation": DATASET_CITATION,
        "n_cycles": int(EDA_SUMMARY["n_cycles"]),
        "n_physical_sensors": len(PHYSICAL_SENSORS),
        "n_virtual_sensors": len(VIRTUAL_SENSORS),
        "n_contiguous_blocks": EDA_SUMMARY["n_contiguous_blocks"],
        "ps4_inactive_cycles": int(ENGINE.features_df["ps4_inactive"].sum()),
        "stable_flag_distribution": EDA_SUMMARY["stable_flag_distribution"],
        "default_feature_set": DEFAULT_FEATURE_SET,
        "default_cycle_id": int(EVALUATION_DATA["cycles_in_all_test_splits"][0])
        if EVALUATION_DATA.get("cycles_in_all_test_splits")
        else 0,
        "test_all_cycle_count": len(EVALUATION_DATA.get("cycles_in_all_test_splits", [])),
    })


@app.route("/api/cycles")
def api_cycles():
    split_filter = request.args.get("split", "all")  # all | test_any | test_all | test_<target> | train_all
    stable_filter = request.args.get("stable", "all")  # all | 0 | 1
    severity_filter = request.args.get("condition", "all")  # all | optimal | degraded
    limit = min(int(request.args.get("limit", 100)), 2205)
    offset = max(int(request.args.get("offset", 0)), 0)

    df = ENGINE.features_df
    test_sets = {
        t: set(ENGINE.models[DEFAULT_FEATURE_SET][t]["test_cycle_ids"])
        for t in TARGET_ORDER
    }
    test_all_set = set.intersection(*test_sets.values())
    test_any_set = set.union(*test_sets.values())

    mask = np.ones(len(df), dtype=bool)
    if split_filter == "test_all":
        mask &= df["cycle_id"].isin(test_all_set).to_numpy()
    elif split_filter == "test_any":
        mask &= df["cycle_id"].isin(test_any_set).to_numpy()
    elif split_filter.startswith("test_") and split_filter[5:] in test_sets:
        mask &= df["cycle_id"].isin(test_sets[split_filter[5:]]).to_numpy()
    elif split_filter == "train_all":
        mask &= ~df["cycle_id"].isin(test_any_set).to_numpy()

    if stable_filter in ("0", "1"):
        mask &= (df["stable_flag"] == int(stable_filter)).to_numpy()

    is_all_opt = (
        (df["cooler"] == 100)
        & (df["valve"] == 100)
        & (df["pump"] == 0)
        & (df["accumulator"] == 130)
    ).to_numpy()
    if severity_filter == "optimal":
        mask &= is_all_opt
    elif severity_filter == "degraded":
        mask &= ~is_all_opt

    filtered = df.loc[mask]
    total = int(len(filtered))
    page = filtered.iloc[offset : offset + limit]

    items = []
    for _, row in page.iterrows():
        cid = int(row["cycle_id"])
        items.append({
            "cycle_id": cid,
            "block_id": int(row["block_id"]),
            "stable_flag": int(row["stable_flag"]),
            "ps4_inactive": bool(int(row["ps4_inactive"]) == 1),
            "in_all_test_splits": cid in test_all_set,
            "ground_truth": {
                "cooler": int(row["cooler"]),
                "valve": int(row["valve"]),
                "pump": int(row["pump"]),
                "accumulator": int(row["accumulator"]),
            },
            "summary": {
                "TS1_mean": round(float(row["TS1_mean"]), 2),
                "VS1_mean": round(float(row["VS1_mean"]), 3),
                "PS1_mean": round(float(row["PS1_mean"]), 2),
                "FS1_mean": round(float(row["FS1_mean"]), 2),
                "EPS1_mean": round(float(row["EPS1_mean"]), 1),
            },
        })

    return jsonify({"total": total, "offset": offset, "limit": limit, "cycles": items})


@app.route("/api/cycle/<int:cycle_id>")
def api_cycle_detail(cycle_id: int):
    fs_key = request.args.get("feature_set", DEFAULT_FEATURE_SET)
    if fs_key not in FEATURE_SETS:
        return jsonify({"error": f"Invalid feature_set '{fs_key}'"}), 400
    try:
        payload = ENGINE.get_cycle_payload(cycle_id, feature_set=fs_key)
    except IndexError as exc:
        return jsonify({"error": str(exc)}), 404
    return jsonify(payload)


@app.route("/api/trends")
def api_trends():
    df = ENGINE.features_df
    start = max(0, int(request.args.get("start", 0)))
    end = min(len(df) - 1, int(request.args.get("end", len(df) - 1)))
    if end < start:
        return jsonify({"error": "'end' must be >= 'start'"}), 400

    # Keep payload responsive while returning ONLY real unsmoothed recorded points
    max_points = min(int(request.args.get("max_points", 550)), 2205)
    sub = df.iloc[start : end + 1]
    if len(sub) > max_points:
        step = max(1, int(np.ceil(len(sub) / max_points)))
        sub = sub.iloc[::step]
    else:
        step = 1

    sensors_param = request.args.get("sensors")
    if sensors_param:
        requested = [s.strip() for s in sensors_param.split(",") if s.strip() in SENSOR_META]
    else:
        requested = ALL_SENSORS

    series = {}
    for s in requested:
        series[s] = {
            "label": SENSOR_META[s]["label"],
            "unit": SENSOR_META[s]["unit"],
            "group": SENSOR_META[s]["group"],
            "type": SENSOR_META[s]["type"],
            "mean": [round(float(v), 3) for v in sub[f"{s}_mean"].to_numpy()],
        }

    # Include real regime transition markers inside window
    cooler_changes = df.index[df["cooler"].diff().fillna(0) != 0].tolist()
    transitions = [int(c) for c in cooler_changes if start <= c <= end]

    return jsonify({
        "data_mode": "RECORDED_OFFLINE_REPLAY",
        "start_cycle": start,
        "end_cycle": end,
        "stride": step,
        "point_count": int(len(sub)),
        "cycle_ids": [int(c) for c in sub["cycle_id"].to_numpy()],
        "ps4_inactive_flags": [int(v) for v in sub["ps4_inactive"].to_numpy()],
        "stable_flags": [int(v) for v in sub["stable_flag"].to_numpy()],
        "cooler_transitions": transitions,
        "series": series,
    })


@app.route("/api/predict", methods=["POST"])
def api_predict():
    body = request.get_json(silent=True) or {}
    fs_key = body.get("feature_set", DEFAULT_FEATURE_SET)
    if fs_key not in FEATURE_SETS:
        return jsonify({"error": f"Invalid feature_set '{fs_key}'"}), 400

    features = body.get("features")
    if not isinstance(features, dict):
        return jsonify({"error": "Request JSON must include a 'features' object."}), 400

    # Check if caller explicitly referenced a real cycle for partial overrides
    base_cycle_id = body.get("base_cycle_id")
    if base_cycle_id is not None:
        try:
            cid = int(base_cycle_id)
            row = ENGINE.features_df.iloc[cid]
        except (ValueError, IndexError):
            return jsonify({"error": f"Invalid base_cycle_id: {base_cycle_id}"}), 400
        merged = {
            c: float(row[c])
            for c in FEATURE_SETS[fs_key]["features"]
        }
        for k, v in features.items():
            if k in merged:
                merged[k] = float(v)
        features = merged

    try:
        result = ENGINE.predict_features(
            features,
            feature_set=fs_key,
            source_type="user_entered_what_if_input",
        )
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    result["input_notice"] = (
        "Prediction computed from USER-ENTERED parameters — NOT a live or recorded machine measurement."
    )
    return jsonify(result)


@app.route("/api/predict_csv", methods=["POST"])
def api_predict_csv():
    fs_key = request.form.get("feature_set", DEFAULT_FEATURE_SET)
    if fs_key not in FEATURE_SETS:
        return jsonify({"error": f"Invalid feature_set '{fs_key}'"}), 400

    upload = request.files.get("file")
    if not upload or not upload.filename:
        return jsonify({"error": "No CSV file uploaded."}), 400

    try:
        content = upload.read().decode("utf-8-sig")
        csv_df = pd.read_csv(io.StringIO(content))
    except Exception as exc:
        return jsonify({"error": f"Failed to parse CSV: {exc}"}), 400

    if len(csv_df) == 0:
        return jsonify({"error": "Uploaded CSV has 0 rows."}), 400
    if len(csv_df) > 500:
        return jsonify({"error": "Batch CSV limit is 500 rows per upload."}), 400

    req_cols = FEATURE_SETS[fs_key]["features"]
    missing = [c for c in req_cols if c not in csv_df.columns]
    if missing:
        return jsonify({
            "error": f"CSV is missing {len(missing)} required feature columns for '{fs_key}'.",
            "missing_sample": missing[:12],
            "required_count": len(req_cols),
        }), 400

    rows_out = []
    severity_counts = {"optimal": 0, "warning": 0, "critical": 0}
    for idx, row in csv_df.iterrows():
        feat_dict = {c: float(row[c]) for c in req_cols}
        try:
            res = ENGINE.predict_features(
                feat_dict, feature_set=fs_key, source_type="uploaded_csv_row"
            )
        except ValueError as exc:
            return jsonify({"error": f"Row {idx}: {exc}"}), 400
        severity_counts[res["overall_status"]] += 1
        row_id = int(row["cycle_id"]) if "cycle_id" in csv_df.columns and pd.notna(row["cycle_id"]) else int(idx)
        rows_out.append({
            "row_id": row_id,
            "overall_status": res["overall_status"],
            "cooler": {
                "class": res["predictions"]["cooler"]["predicted_class"],
                "confidence": res["predictions"]["cooler"]["confidence"],
                "severity": res["predictions"]["cooler"]["severity"],
            },
            "valve": {
                "class": res["predictions"]["valve"]["predicted_class"],
                "confidence": res["predictions"]["valve"]["confidence"],
                "severity": res["predictions"]["valve"]["severity"],
            },
            "pump": {
                "class": res["predictions"]["pump"]["predicted_class"],
                "confidence": res["predictions"]["pump"]["confidence"],
                "severity": res["predictions"]["pump"]["severity"],
            },
            "accumulator": {
                "class": res["predictions"]["accumulator"]["predicted_class"],
                "confidence": res["predictions"]["accumulator"]["confidence"],
                "severity": res["predictions"]["accumulator"]["severity"],
            },
            "alert_count": len(res["alerts"]),
        })

    return jsonify({
        "source_type": "uploaded_csv_batch",
        "feature_set": fs_key,
        "row_count": len(rows_out),
        "severity_counts": severity_counts,
        "results": rows_out,
    })


@app.route("/api/metrics")
def api_metrics():
    return jsonify({
        "evaluation": EVALUATION_DATA,
        "eda_summary": EDA_SUMMARY,
    })


@app.route("/api/schema/<feature_set>")
def api_schema(feature_set: str):
    if feature_set not in FEATURE_SETS:
        return jsonify({"error": f"Unknown feature_set '{feature_set}'"}), 404
    return jsonify({
        "feature_set": feature_set,
        "label": FEATURE_SETS[feature_set]["label"],
        "features": FEATURE_SETS[feature_set]["features"],
    })


if __name__ == "__main__":
    print(f"[app] Workshop Machine Failure Forecaster ready.")
    print(f"[app] Raw data source: {RAW_DATA_DIR} ({RAW_DATA_DIR_NOTE})")
    print(f"[app] Default deployed model feature set: {DEFAULT_FEATURE_SET}")
    app.run(host="127.0.0.1", port=5000, debug=False)
