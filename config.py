"""
Central configuration for Workshop Machine Failure Forecaster.

Defines verified dataset paths, sensor metadata (strictly separating the
14 physical sensors from the 3 virtual/derived UCI sensors), target condition
mappings from description.txt, and output locations.
"""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent


def resolve_raw_data_dir() -> tuple[Path, str]:
    """
    Prefer `data/raw/` (as requested), without moving or duplicating any files.
    If `data/raw/` does not exist or lacks `profile.txt`, transparently read from
    the project root where the existing extracted UCI files currently reside.
    """
    preferred = BASE_DIR / "data" / "raw"
    if (preferred / "profile.txt").is_file():
        return preferred, "data/raw"
    if (BASE_DIR / "profile.txt").is_file():
        return (
            BASE_DIR,
            "project_root_fallback (data/raw/ not found; existing root files read in place without moving/duplicating)",
        )
    return preferred, "not_found"


RAW_DATA_DIR, RAW_DATA_DIR_NOTE = resolve_raw_data_dir()

DATA_DIR = BASE_DIR / "data"
PROCESSED_DIR = DATA_DIR / "processed"
FEATURES_CSV = PROCESSED_DIR / "features.csv"
WAVEFORMS_NPZ = PROCESSED_DIR / "waveforms.npz"
EDA_SUMMARY_JSON = PROCESSED_DIR / "eda_summary.json"

MODELS_DIR = BASE_DIR / "models"
SAVED_MODELS_DIR = MODELS_DIR / "saved"
METRICS_DIR = MODELS_DIR / "metrics"
EVALUATION_JSON = METRICS_DIR / "evaluation.json"
BASELINES_JSON = SAVED_MODELS_DIR / "baselines.json"
OPTIMAL_WAVEFORMS_NPZ = SAVED_MODELS_DIR / "optimal_waveforms.npz"

STATIC_DIR = BASE_DIR / "static"
IMAGES_DIR = STATIC_DIR / "images"
EDA_IMAGES_DIR = IMAGES_DIR / "eda"
EVAL_IMAGES_DIR = IMAGES_DIR / "eval"

RANDOM_STATE = 42
TEST_SIZE = 0.20
N_CYCLES_EXPECTED = 2205
CYCLE_DURATION_SEC = 60

# Strictly separate physical hardware sensors (default deployment feature set)
# from virtual/derived indicators included in the UCI dataset.
PHYSICAL_SENSORS = [
    "PS1", "PS2", "PS3", "PS4", "PS5", "PS6",
    "EPS1",
    "FS1", "FS2",
    "TS1", "TS2", "TS3", "TS4",
    "VS1",
]

VIRTUAL_SENSORS = ["CE", "CP", "SE"]

ALL_SENSORS = PHYSICAL_SENSORS + VIRTUAL_SENSORS

SENSOR_META = {
    "PS1": {"label": "Pressure 1", "quantity": "Pressure", "unit": "bar", "hz": 100, "samples": 6000, "group": "pressure", "type": "physical", "desc": "Primary circuit pressure sensor PS1 (100 Hz)"},
    "PS2": {"label": "Pressure 2", "quantity": "Pressure", "unit": "bar", "hz": 100, "samples": 6000, "group": "pressure", "type": "physical", "desc": "Pressure sensor PS2 (100 Hz)"},
    "PS3": {"label": "Pressure 3", "quantity": "Pressure", "unit": "bar", "hz": 100, "samples": 6000, "group": "pressure", "type": "physical", "desc": "Pressure sensor PS3 (100 Hz)"},
    "PS4": {"label": "Pressure 4", "quantity": "Pressure", "unit": "bar", "hz": 100, "samples": 6000, "group": "pressure", "type": "physical", "desc": "Pressure sensor PS4 (100 Hz; zero/constant in 1,239 cycles)"},
    "PS5": {"label": "Pressure 5", "quantity": "Pressure", "unit": "bar", "hz": 100, "samples": 6000, "group": "pressure", "type": "physical", "desc": "Pressure sensor PS5 (100 Hz)"},
    "PS6": {"label": "Pressure 6", "quantity": "Pressure", "unit": "bar", "hz": 100, "samples": 6000, "group": "pressure", "type": "physical", "desc": "Pressure sensor PS6 (100 Hz)"},
    "EPS1": {"label": "Motor Power", "quantity": "Motor power", "unit": "W", "hz": 100, "samples": 6000, "group": "motor_power", "type": "physical", "desc": "Electrical motor power consumption (100 Hz)"},
    "FS1": {"label": "Volume Flow 1", "quantity": "Volume flow", "unit": "l/min", "hz": 10, "samples": 600, "group": "flow", "type": "physical", "desc": "Working circuit volume flow sensor FS1 (10 Hz)"},
    "FS2": {"label": "Volume Flow 2", "quantity": "Volume flow", "unit": "l/min", "hz": 10, "samples": 600, "group": "flow", "type": "physical", "desc": "Cooling-filtration circuit volume flow sensor FS2 (10 Hz)"},
    "TS1": {"label": "Temperature 1", "quantity": "Temperature", "unit": "°C", "hz": 1, "samples": 60, "group": "temperature", "type": "physical", "desc": "Temperature sensor TS1 (1 Hz)"},
    "TS2": {"label": "Temperature 2", "quantity": "Temperature", "unit": "°C", "hz": 1, "samples": 60, "group": "temperature", "type": "physical", "desc": "Temperature sensor TS2 (1 Hz)"},
    "TS3": {"label": "Temperature 3", "quantity": "Temperature", "unit": "°C", "hz": 1, "samples": 60, "group": "temperature", "type": "physical", "desc": "Temperature sensor TS3 (1 Hz)"},
    "TS4": {"label": "Temperature 4", "quantity": "Temperature", "unit": "°C", "hz": 1, "samples": 60, "group": "temperature", "type": "physical", "desc": "Temperature sensor TS4 (1 Hz)"},
    "VS1": {"label": "Vibration", "quantity": "Vibration", "unit": "mm/s", "hz": 1, "samples": 60, "group": "vibration", "type": "physical", "desc": "Vibration sensor VS1 (1 Hz)"},
    "CE": {"label": "Cooling Efficiency (Virtual)", "quantity": "Cooling efficiency", "unit": "%", "hz": 1, "samples": 60, "group": "virtual", "type": "virtual", "desc": "Virtual/derived cooling efficiency indicator (not a physical probe)"},
    "CP": {"label": "Cooling Power (Virtual)", "quantity": "Cooling power", "unit": "kW", "hz": 1, "samples": 60, "group": "virtual", "type": "virtual", "desc": "Virtual/derived cooling power indicator (not a physical probe)"},
    "SE": {"label": "Efficiency Factor (Virtual)", "quantity": "Efficiency factor", "unit": "%", "hz": 1, "samples": 60, "group": "virtual", "type": "virtual", "desc": "Derived system efficiency factor (not a physical probe)"},
}

# Statistical & intra-cycle dynamic features extracted from each 60-second cycle
STAT_NAMES = [
    "mean",
    "std",
    "min",
    "max",
    "median",
    "q25",
    "q75",
    "skew",
    "range",
    "first_half_mean",
    "second_half_mean",
    "delta_mean",
]


def get_feature_columns(sensor_list: list[str]) -> list[str]:
    """Return ordered list of engineered feature column names for given sensors."""
    return [f"{sensor}_{stat}" for sensor in sensor_list for stat in STAT_NAMES]


FEATURE_SETS = {
    "physical_14": {
        "label": "14 Physical Sensors (Default)",
        "description": "Hardware-measurable sensors only: PS1-PS6, EPS1, FS1-FS2, TS1-TS4, VS1.",
        "sensors": PHYSICAL_SENSORS,
        "features": get_feature_columns(PHYSICAL_SENSORS),
    },
    "all_17": {
        "label": "17 Sensors (Physical + Virtual)",
        "description": "Includes the 14 physical sensors plus 3 UCI virtual/derived indicators: CE, CP, SE.",
        "sensors": ALL_SENSORS,
        "features": get_feature_columns(ALL_SENSORS),
    },
}

DEFAULT_FEATURE_SET = "physical_14"

# Exact profile.txt column order and labels from UCI description.txt
PROFILE_COLUMNS = ["cooler", "valve", "pump", "accumulator", "stable_flag"]

TARGET_ORDER = ["cooler", "valve", "pump", "accumulator"]

TARGET_META = {
    "cooler": {
        "name": "Cooler Condition",
        "short_name": "Cooler",
        "unit": "%",
        "profile_col": 0,
        "optimal_class": 100,
        "classes": [3, 20, 100],
        "labels": {
            3: "Close to total failure (3%)",
            20: "Reduced efficiency (20%)",
            100: "Full efficiency (100%)",
        },
        "severity": {
            3: "critical",
            20: "warning",
            100: "optimal",
        },
        "key_sensors": ["TS1", "TS2", "TS3", "TS4", "PS5", "PS6", "FS2"],
    },
    "valve": {
        "name": "Valve Condition",
        "short_name": "Valve",
        "unit": "%",
        "profile_col": 1,
        "optimal_class": 100,
        "classes": [73, 80, 90, 100],
        "labels": {
            73: "Close to total failure (73%)",
            80: "Severe lag (80%)",
            90: "Small lag (90%)",
            100: "Optimal switching (100%)",
        },
        "severity": {
            73: "critical",
            80: "critical",
            90: "warning",
            100: "optimal",
        },
        "key_sensors": ["PS1", "PS2", "PS3", "FS1", "EPS1"],
    },
    "pump": {
        "name": "Internal Pump Leakage",
        "short_name": "Pump Leakage",
        "unit": "level",
        "profile_col": 2,
        "optimal_class": 0,
        "classes": [0, 1, 2],
        "labels": {
            0: "No leakage (0)",
            1: "Weak leakage (1)",
            2: "Severe leakage (2)",
        },
        "severity": {
            0: "optimal",
            1: "warning",
            2: "critical",
        },
        "key_sensors": ["FS1", "PS1", "PS2", "PS3", "EPS1", "VS1"],
    },
    "accumulator": {
        "name": "Hydraulic Accumulator",
        "short_name": "Accumulator",
        "unit": "bar",
        "profile_col": 3,
        "optimal_class": 130,
        "classes": [90, 100, 115, 130],
        "labels": {
            90: "Close to total failure (90 bar)",
            100: "Severely reduced pressure (100 bar)",
            115: "Slightly reduced pressure (115 bar)",
            130: "Optimal pressure (130 bar)",
        },
        "severity": {
            90: "critical",
            100: "critical",
            115: "warning",
            130: "optimal",
        },
        "key_sensors": ["PS1", "PS2", "PS3", "PS4", "EPS1", "VS1"],
    },
}

STABLE_FLAG_LABELS = {
    0: "Stable operating conditions",
    1: "Transitional / static conditions may not be reached",
}

DATASET_CITATION = {
    "title": "Condition Monitoring of Hydraulic Systems",
    "source": "UCI Machine Learning Repository / ZeMA gGmbH, Saarbrücken, Germany (2018)",
    "creators": "Nikolai Helwig, Eliseo Pignanelli, Andreas Schütze",
    "reference": "Proc. IEEE I2MTC 2015, paper PPS1-39, doi:10.1109/I2MTC.2015.7151267",
    "scope_note": (
        "This dataset provides cycle-wise current component condition states across "
        "2,205 recorded 60-second load cycles on a hydraulic test rig. It does NOT "
        "contain live IoT telemetry, real wall-clock timestamps, future breakdown dates, "
        "Remaining Useful Life (RUL) labels, or maintenance work-order history."
    ),
}
