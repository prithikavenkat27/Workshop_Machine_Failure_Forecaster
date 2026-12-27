# Workshop Machine Failure Forecaster

An offline **Machine Learning-based Predictive Maintenance** web application built with Python, Pandas, NumPy, Scikit-learn, Matplotlib, and Flask using the real **UCI Condition Monitoring of Hydraulic Systems** dataset (ZeMA gGmbH, 2018).

> **Important Honesty & Scope Notice**
> - This application operates strictly in **Offline Recorded Cycle Replay** mode — it is **NOT connected to live factory machines, PLCs, or IoT sensors**.
> - No synthetic sensor readings, fabricated maintenance logs, fake work-order IDs, fake timestamps, or invented accuracy scores are used anywhere.
> - The dataset contains **current cycle-wise component condition states**, **NOT** future breakdown dates or Remaining Useful Life (RUL) labels. Predictions represent *current component condition assessment* to support maintenance prioritization.

---

## 1. Dataset & Path Resolution

**Citation:**
Nikolai Helwig, Eliseo Pignanelli, Andreas Schütze, *Condition Monitoring of a Complex Hydraulic System Using Multivariate Statistics*, Proc. IEEE I2MTC 2015, paper PPS1-39, `doi:10.1109/I2MTC.2015.7151267`.

**Raw data path behavior (`config.py`):**
- `config.py` checks `data/raw/` first for `profile.txt` and the 17 sensor `.txt` matrices.
- If `data/raw/` is absent, existing dataset files in the project root are read **in place** without moving, copying, or duplicating (~580 MB of raw text matrices remain untouched).

**Verified dataset dimensions:**
- **2,205 load cycles** (60 seconds per cycle)
- **43,680 raw attributes per cycle** across 17 sensor matrices
- **0 NaN** and **0 Inf** values across all 18 files
- **144 unique 4-component states** arranged across **194 contiguous blocks** (block size: min `1`, median `10.0`, max `210` cycles)

### Target Labels (`profile.txt`)
| Component | Classes & Meaning | Exact Counts |
| :--- | :--- | :--- |
| **Cooler condition (%)** | `3`: close to total failure · `20`: reduced efficiency · `100`: full efficiency | `3`: 732 · `20`: 732 · `100`: 741 |
| **Valve condition (%)** | `73`: close to total failure · `80`: severe lag · `90`: small lag · `100`: optimal | `73`: 360 · `80`: 360 · `90`: 360 · `100`: 1,125 |
| **Internal pump leakage** | `0`: no leakage · `1`: weak leakage · `2`: severe leakage | `0`: 1,221 · `1`: 492 · `2`: 492 |
| **Hydraulic accumulator (bar)** | `90`: close to total failure · `100`: severely reduced · `115`: slightly reduced · `130`: optimal | `90`: 808 · `100`: 399 · `115`: 399 · `130`: 599 |
| **Stable flag** *(NOT used as ML feature)* | `0`: stable conditions · `1`: static conditions may not have been reached | `0`: 1,449 · `1`: 756 |

---

## 2. Physical vs. Virtual Sensors

The deployed default models use **only the 14 physical hardware sensors** (`physical_14`, 168 engineered features). A second comparison suite (`all_17`, 204 features) adds the 3 virtual/derived indicators included in the UCI dataset and is benchmarked on the `/performance` page.

| Sensor(s) | Category | Physical Quantity | Unit | Rate | Samples/Cycle | Notes |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| `PS1`–`PS6` | **Physical** | Pressure | bar | 100 Hz | 6,000 | **`PS4` is zero/constant in 1,239 of 2,205 cycles (56.2%)** — flagged honestly in the UI |
| `EPS1` | **Physical** | Motor power | W | 100 Hz | 6,000 | Electrical drive motor power |
| `FS1`–`FS2` | **Physical** | Volume flow | l/min | 10 Hz | 600 | Working (`FS1`) and cooling (`FS2`) circuits |
| `TS1`–`TS4` | **Physical** | Temperature | °C | 1 Hz | 60 | Thermal monitoring channels |
| `VS1` | **Physical** | Vibration | mm/s | 1 Hz | 60 | Vibration amplitude |
| `CE` | **Virtual** | Cooling efficiency | % | 1 Hz | 60 | Derived indicator (excluded from default models) |
| `CP` | **Virtual** | Cooling power | kW | 1 Hz | 60 | Derived indicator (excluded from default models) |
| `SE` | **Virtual** | Efficiency factor | % | 1 Hz | 60 | Derived indicator (excluded from default models) |

---

## 3. Data Quality Audits & Leakage Prevention

1. **`stable_flag` Excluded from Features:** All 756 unstable cycles (`stable_flag = 1`) occur at `valve = 100%` (zero unstable cycles exist for degraded valves `73/80/90`), and 732 of 756 occur at `pump = 0`. Using `stable_flag` as an input would leak test-rig protocol metadata. It is excluded from training and used strictly as a stability indicator and subset-evaluation slice.
2. **`PS4` Inactive-Channel Audit:** `PS4` reads `0.000 bar` across 1,239 recorded cycles. The dashboard explicitly labels inactive channels rather than altering or imputing fake readings.
3. **Pipeline Isolation:** `StandardScaler`, model selection (`StratifiedKFold`, 5 folds), probability calibration (`CalibratedClassifierCV`, Platt sigmoid scaling, `cv=3`), and optimal-condition explanation baselines are all fitted **strictly on the training split** (`n=1,764` per target). Held-out test splits (`n=441` per target) are never seen during selection or calibration.
4. **Block/Group-Aware CV Audit:** Because adjacent cycles often share the same steady operating block, `src/train.py` also evaluates `StratifiedGroupKFold` grouped by the 194 contiguous 4-component state blocks. Note that Cooler only has 1 contiguous block per class (2 transitions total across 2,205 cycles), so combined-block CV still shares Cooler's thermal regime.

---

## 4. Verified Model Evaluation Results

Generated by `src/train.py` and stored in `models/metrics/evaluation.json` (random seed `42`, stratified 80/20 hold-out per target):

| Feature Set | Component | Selected Model | Hold-Out Accuracy | Hold-Out Macro F1 | Brier (Cal / Uncal) | Block-Aware Group CV F1 |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **`physical_14` (Default)** | Cooler | `LogisticRegression` | `1.0000` | `1.0000` | `0.0005` / `0.0000` | `0.9829`* |
| **`physical_14` (Default)** | Valve | `RandomForest` | `0.9887` | `0.9863` | `0.0235` / `0.0404` | **`0.8783`** |
| **`physical_14` (Default)** | Pump Leakage | `ExtraTrees` | `1.0000` | `1.0000` | `0.0093` / `0.0046` | `0.9957` |
| **`physical_14` (Default)** | Accumulator | `RandomForest` | `0.9705` | `0.9652` | `0.0518` / `0.0534` | **`0.8280`** |
| `all_17` (Comparison) | Cooler | `LogisticRegression` | `1.0000` | `1.0000` | `0.0005` / `0.0000` | `0.9902`* |
| `all_17` (Comparison) | Valve | `RandomForest` | `0.9887` | `0.9851` | `0.0241` / `0.0349` | `0.8899` |
| `all_17` (Comparison) | Pump Leakage | `ExtraTrees` | `1.0000` | `1.0000` | `0.0099` / `0.0043` | `0.9957` |
| `all_17` (Comparison) | Accumulator | `ExtraTrees` | `0.9887` | `0.9870` | `0.0372` / `0.0362` | `0.8208` |

*\*Single-regime caveat: Cooler has only 1 contiguous block per class across the dataset.*

**Key insight:** Standard stratified hold-out splits give optimistic scores on Valve (`0.9863`) and Accumulator (`0.9652`), whereas block-aware CV across unseen 4-component state combinations gives more conservative, realistic estimates (`0.8783` Valve, `0.8280` Accumulator). Adding the 3 virtual indicators (`CE`, `CP`, `SE`) improved Accumulator hold-out Macro F1 (`0.9652 → 0.9870`) but did not improve Accumulator block-aware CV (`0.8280 → 0.8208`).

---

## 5. Folder Structure

```text
condition+monitoring+of+hydraulic+systems/
├── (existing UCI *.txt dataset files untouched)
├── config.py                     # Paths, physical vs. virtual sensor metadata, label maps
├── requirements.txt              # Verified Python dependencies
├── README.md                     # Project documentation & honest methodology report
├── app.py                        # Flask server & REST API
├── src/
│   ├── __init__.py
│   ├── data_loader.py            # Read-only loader & matrix alignment validator
│   ├── preprocess.py             # Feature extraction (12 stats/sensor) + 1 Hz exact bin waveforms
│   ├── eda.py                    # Matplotlib EDA plots (static/images/eda/)
│   ├── train.py                  # Training, calibration, dual CV, baseline & eval plot generation
│   └── explain.py                # Inference, z-score evidence deviations & rule-based alerts
├── data/processed/
│   ├── features.csv              # 2,205 cycles × 212 columns
│   ├── waveforms.npz             # Exact 1 Hz bin-averaged waveforms (~4.6 MB)
│   └── eda_summary.json          # Computed dataset statistics & audit results
├── models/
│   ├── saved/                    # Calibrated .joblib bundles + train-only baselines
│   └── metrics/evaluation.json   # Verified test, calibration & block-CV metrics
├── static/
│   ├── css/style.css             # Industrial control-room styling
│   ├── js/charts.js              # Offline HTML5 Canvas line-chart renderer (no CDN)
│   ├── js/dashboard.js           # Recorded cycle replay controller
│   └── images/{eda,eval}/        # Generated Matplotlib plots
└── templates/
    ├── base.html                 # Persistent offline-replay notice & navigation
    ├── index.html                # Monitoring Dashboard (replay, predictions, alerts, waveforms)
    ├── trends.html               # Multi-cycle trends (Temp, Vibration, Pressure, Flow, Power)
    ├── analyze.html              # What-If inference, Batch CSV upload & held-out cycle browser
    └── performance.html          # 14-vs-17 comparison, calibration, block CV & EDA gallery
```

---

## 6. How to Run Locally

```powershell
# 1. Install dependencies (if not already installed)
pip install -r requirements.txt

# 2. (Optional) Re-run preprocessing, EDA, and model training from raw UCI files
python src\preprocess.py
python src\eda.py
python src\train.py

# 3. Launch the Flask web application
python app.py
```

Open **http://127.0.0.1:5000** in your browser.

---

## 7. Strict Data-Layer Separation in the Dashboard & API

- **`MEASURED`** — Exact recorded sensor readings and 1 Hz bin-averaged waveforms from the UCI `.txt` files.
- **`MODEL PREDICTION`** — Outputs from calibrated `scikit-learn` pipelines, including class probabilities and held-out test Brier scores.
- **`VALIDATION ONLY`** — Recorded `profile.txt` ground-truth labels (can be toggled off on the dashboard), tagged with `Test Set` vs. `Train Set` membership.
- **`RECOMMENDATION`** — Transparent, deterministic rule-based maintenance suggestions tied strictly to the predicted condition grade and measured sensor deviations from training-split optimal baselines.
- **`USER-ENTERED INPUT`** — Any manual adjustments submitted on `/analyze` are explicitly flagged as *not measured from hardware*.
