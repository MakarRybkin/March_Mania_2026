# March Machine Learning Mania 2026 — My Solution(470 place)

> Kaggle competition: predict NCAA Men's & Women's basketball tournament outcomes using historical data, evaluated on **Brier Score**.

---

## Competition Overview

| Detail | Info |
|---|---|
| **Goal** | Predict win probability for every possible team matchup in NCAA 2026 tournaments |
| **Metric** | Brier Score (lower is better, equivalent to MSE on probabilities) |
| **Scope** | Both Men's and Women's Division I tournaments combined |
| **Submission** | Probability that the lower TeamID team wins each matchup |

Teams with `TeamID < 2000` are Men's, `>= 2000` are Women's.

---

## Solution Architecture

```
Raw CSV Data
    │
    ▼
Advanced Stats Engineering       ← NEW vs reference
    │   (Possessions, OffRtg, eFG%)
    ▼
Feature Pipeline
    ├── Seed features             ← same as reference
    ├── Season averages           ← same as reference
    ├── GLM team quality ratings  ← same as reference (with minor fix)
    └── Advanced box score stats  ← NEW vs reference
    │
    ▼
CatBoost Regressor (point diff)  ← NEW vs reference (XGBoost in reference)
    │
    ▼
Isotonic Regression calibration  ← NEW vs reference (spline in reference)
    │
    ▼
Clipped Probabilities [0.025, 0.975]
    │
    ▼
submission.csv
```

---

## Key Differences from Reference Notebook ([raddar/vilnius-ncaa](https://www.kaggle.com/code/raddar/vilnius-ncaa))

### 1. Data Preparation: No Overtime Normalization

**Reference:** Scales all box score stats by overtime factor `(40 + 5 * NumOT) / 40` to normalize per-regulation-time stats. Also doubles the dataset by swapping winner/loser rows.

**Mine:** Skips overtime normalization. Uses a simpler `process_results()` function that creates two rows per game (winner perspective and loser perspective), but does not apply the overtime adjustment factor.

---

### 2. Feature Engineering: Advanced Basketball Statistics

**Reference:** Uses raw box score averages (FGM, FGA, FGM3, FTA, OR, DR, Ast, TO, Stl, Blk, PF, Score) as season-level features for each team.

**Mine:** Computes advanced basketball statistics before aggregating:

```python
# Possessions estimate
df['WPoss'] = df['WFGA'] + 0.475 * df['WFTA'] - df['WOR'] + df['WTO']

# Offensive Rating (points per 100 possessions)
df['WOffRtg'] = 100 * (df['WScore'] / (df['WPoss'] + 1e-9))

# Effective Field Goal % (weights 3-pointers correctly)
df['WeFG'] = (df['WFGM'] + 0.5 * df['WFGM3']) / (df['WFGA'] + 1e-9)
```

These are standard basketball analytics metrics that capture efficiency rather than raw volume. The feature set is significantly smaller and more principled:

| Reference Features | My Features |
|---|---|
| 25 features (raw box scores + elo + quality + seeds) | 9 features (seeds, diff_quality, OffRtg, eFG) |
| T1_avg_Score, T1_avg_FGM, T1_avg_FGA, ... | T1_OffRtg, T1_eFG (derived) |
| T1_elo, T2_elo, elo_diff | — (no ELO ratings) |

---

### 3. GLM Team Quality: Uses Only Winner Rows

**Reference:** Runs GLM on the full doubled dataset (both winner and loser perspectives per game).

**Mine:** Runs GLM only on rows where `PointDiff > 0` (the winner's perspective), which is more natural for a rating model since each game is represented once:

```python
glm_subset = subset[subset['PointDiff'] > 0].copy()
```

Also uses `"ID" + TeamID` string prefixes to avoid GLM treating TeamIDs as numeric values, which is a cleaner implementation.

---

### 4. ML Model: CatBoost instead of XGBoost

**Reference:** Uses XGBoost with a gradient boosted tree ensemble, heavily tuned with custom parameters (subsample, colsample, num_parallel_tree, etc.) and 700 boosting rounds.

**Mine:** Uses **CatBoostRegressor** with simpler default-friendly hyperparameters:

```python
model = CatBoostRegressor(
    iterations=500,
    learning_rate=0.05,
    depth=4,
    random_seed=42
)
```

Both models predict **point differential** (regression target), then convert to win probabilities via calibration.

---

### 5. Probability Calibration: Isotonic Regression instead of Spline

**Reference:** Fits a `UnivariateSpline` (degree 5) on sorted OOF predictions and clips probabilities to `[0.01, 0.99]`.

**Mine:** Uses **Isotonic Regression** from sklearn, fit separately for Men's and Women's games, with clipping to `[0.025, 0.975]`:

```python
from sklearn.isotonic import IsotonicRegression

ir = IsotonicRegression(out_of_bounds='clip')
ir.fit(df.loc[mask, 'pred_raw'], (df.loc[mask, 'PointDiff'] > 0).astype(int))
```

Isotonic regression is a non-parametric monotone calibration method, more robust than a polynomial spline and doesn't require manually tuning knots or the clip threshold `t`.

---

### 6. No ELO Rating System

**Reference:** Implements a full seasonal ELO rating system with a K-factor of 100 and width of 400, updating ratings game-by-game throughout each regular season. ELO difference is included as a feature.

**Mine:** Skips ELO entirely, relying on GLM quality scores as the sole "team strength" signal. This simplifies the pipeline considerably while the GLM quality metric already captures similar information.

---

## Cross-Validation Results

Leave-one-season-out cross-validation across all available seasons:

| Season | MAE | Brier Score | AUC |
|---|---|---|---|
| 2003 | 9.08 | 0.1788 | 0.802 |
| 2007 | 8.18 | 0.1538 | 0.867 |
| 2015 | 7.88 | 0.1416 | 0.885 |
| 2019 | 9.23 | 0.1453 | 0.874 |
| 2024 | 9.25 | 0.1563 | 0.849 |
| 2025 | 10.03 | 0.1351 | 0.893 |
| **Overall** | — | **0.16453** | — |

*Reference notebook achieved an overall OOF Brier Score of ~0.16804.*

---

## Feature Set

```python
features = [
    "men_women",       # 1=Men, 0=Women
    "T1_seed",         # NCAA tournament seed for team 1
    "T2_seed",         # NCAA tournament seed for team 2
    "Seed_diff",       # T2_seed - T1_seed
    "diff_quality",    # GLM quality difference (T1 - T2)
    "T1_OffRtg",       # Team 1 seasonal offensive rating
    "T2_OffRtg",       # Team 2 seasonal offensive rating
    "T1_eFG",          # Team 1 effective field goal percentage
    "T2_eFG",          # Team 2 effective field goal percentage
]
```

---

## Stack

| Component | Library |
|---|---|
| Data wrangling | `pandas`, `numpy` |
| GLM team ratings | `statsmodels` |
| ML model | `catboost` |
| Calibration | `sklearn.isotonic` |
| Evaluation | `sklearn.metrics` |
| Visualization | `matplotlib`, `seaborn` |

---


## How to Run

1. Download competition data from [Kaggle](https://www.kaggle.com/competitions/march-machine-learning-mania-2026/data) and set `data_dir` accordingly.
2. Install dependencies:
   ```bash
   pip install pandas numpy catboost scikit-learn statsmodels seaborn tqdm
   ```
3. Run the notebook/script top to bottom. GLM computation takes ~3 minutes.
4. Output: `submission.csv` ready for upload.

---
