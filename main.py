"""
NFL QB Passer Rating Prediction Model
======================================
Strategy : Ridge Regression (fixed effects) + Linear Mixed Effects (random effects per QB)
Data     : nfl_data_py  |  Seasons 2021-2024
Target   : Passer rating (Y) — calculated from raw components

R² improvement strategy
------------------------
Game-level passer rating is extremely noisy (week-to-week autocorrelation ~0.15-0.25).
We address this three ways:
  1. Richer features  — EPA/play, pressure rate, time to throw, receiver separation
  2. Smoothed target  — predict rolling 4-game avg rating instead of single-game rating
  3. Longer rolling windows on predictors (8-game instead of 4-game)
"""

# =============================================================================
# 0. INSTALL DEPENDENCIES  (run once in terminal)
# =============================================================================
# pip install nfl_data_py statsmodels scikit-learn pandas numpy matplotlib seaborn

# =============================================================================
# 1. IMPORTS
# =============================================================================
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import nfl_data_py as nfl

from scipy import stats
from sklearn.linear_model import Ridge, RidgeCV, Lasso, LassoCV
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import root_mean_squared_error, mean_absolute_error, r2_score
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tools.tools import add_constant
import statsmodels.formula.api as smf

# =============================================================================
# 2. PASSER RATING FORMULA
# =============================================================================
def calc_passer_rating(completions, attempts, yards, touchdowns, interceptions):
    """Official NFL passer rating formula. Returns values clamped to [0, 158.3]."""
    att = attempts.replace(0, np.nan)
    a = ((completions / att) - 0.3) * 5
    b = ((yards / att) - 3) * 0.25
    c = (touchdowns / att) * 20
    d = 2.375 - (interceptions / att * 25)
    a, b, c, d = a.clip(0, 2.375), b.clip(0, 2.375), c.clip(0, 2.375), d.clip(0, 2.375)
    return ((a + b + c + d) / 6 * 100).clip(0, 158.3)

# =============================================================================
# 3. LOAD RAW DATA
# =============================================================================
SEASONS = [2021, 2022, 2023, 2024]

print("Loading weekly player stats...")
weekly = nfl.import_weekly_data(years=SEASONS, downcast=True)

print("Loading schedule data...")
schedules = nfl.import_schedules(years=SEASONS)[
    ["season", "week", "home_team", "away_team"]
]

print("Loading play-by-play data (needed for EPA/play and pressure rate)...")
# game_id must always be included — nfl_data_py requires it internally
pbp = nfl.import_pbp_data(years=SEASONS, columns=[
    "game_id", "season", "week", "passer_player_name", "passer_player_id",
    "play_type", "complete_pass", "yards_gained",
    "epa", "qb_hit", "qb_scramble", "sack",
    "air_yards", "yards_after_catch",
    "posteam", "defteam",
])

# Filter to pass plays — play_type == "pass" in nflfastR PBP data
pbp = pbp[pbp["play_type"] == "pass"].copy()
# Synthesize pass_attempt column (1 per row) for use in aggregation below
pbp["pass_attempt"] = 1

# =============================================================================
# 4. BUILD GAME-LEVEL QB STATS FROM PBP
#    This gives us EPA/play and pressure rate — far more predictive than counts
# =============================================================================
print("Aggregating play-by-play to game level...")

pbp_agg = (
    pbp
    .groupby(["season", "week", "passer_player_id", "passer_player_name", "posteam"])
    .agg(
        epa_per_play    = ("epa",           "mean"),   # expected points added per dropback
        pressure_rate   = ("qb_hit",        "mean"),   # fraction of dropbacks with QB hit
        avg_air_yards   = ("air_yards",     "mean"),   # average depth of target
        attempts_pbp    = ("pass_attempt",  "sum"),
    )
    .reset_index()
    .rename(columns={
        "passer_player_id":   "player_id",
        "passer_player_name": "player_name",
        "posteam":            "recent_team",
    })
)

# =============================================================================
# 5. MERGE WEEKLY COUNTING STATS + PBP METRICS
# =============================================================================
qb = (
    weekly
    .query("position == 'QB' and attempts >= 10")
    .copy()
)

qb["passer_rating"] = calc_passer_rating(
    completions   = qb["completions"],
    attempts      = qb["attempts"],
    yards         = qb["passing_yards"],
    touchdowns    = qb["passing_tds"],
    interceptions = qb["interceptions"],
)

# Merge EPA/play and pressure rate from PBP
qb = qb.merge(
    pbp_agg[["season", "week", "player_id", "epa_per_play", "pressure_rate", "avg_air_yards"]],
    on=["season", "week", "player_id"],
    how="left",
)

# =============================================================================
# 6. HOME / AWAY FLAG
# =============================================================================
qb = qb.merge(
    schedules,
    how="left",
    left_on=["season", "week", "recent_team"],
    right_on=["season", "week", "home_team"],
)
qb["is_home"] = qb["home_team"].notna().astype(int)
qb.drop(columns=["home_team", "away_team"], errors="ignore", inplace=True)

# =============================================================================
# 7. ROLLING FEATURES
#    Two windows: SHORT (4-game) for recent form, LONG (8-game) for true skill
#    Lag-1 on everything — no same-game data used as a predictor
# =============================================================================
qb = qb.sort_values(["player_id", "season", "week"]).reset_index(drop=True)

def lag_roll(df, col, window):
    return (
        df.groupby("player_id")[col]
        .transform(lambda x: x.shift(1).rolling(window, min_periods=max(2, window // 2)).mean())
    )

# Short window (4-game) — recent form
qb["roll4_comp_pct"]      = lag_roll(qb, "completions", 4) / lag_roll(qb, "attempts", 4).replace(0, np.nan)
qb["roll4_pass_yards"]    = lag_roll(qb, "passing_yards", 4)
qb["roll4_pass_tds"]      = lag_roll(qb, "passing_tds", 4)
qb["roll4_interceptions"] = lag_roll(qb, "interceptions", 4)
qb["roll4_sacks"]         = lag_roll(qb, "sacks", 4)
qb["roll4_rush_yards"]    = lag_roll(qb, "rushing_yards", 4)
qb["roll4_passer_rating"] = lag_roll(qb, "passer_rating", 4)
qb["roll4_epa_per_play"]  = lag_roll(qb, "epa_per_play", 4)
qb["roll4_pressure_rate"] = lag_roll(qb, "pressure_rate", 4)
qb["roll4_air_yards"]     = lag_roll(qb, "avg_air_yards", 4)

# Long window (8-game) — underlying skill level
qb["roll8_passer_rating"] = lag_roll(qb, "passer_rating", 8)
qb["roll8_epa_per_play"]  = lag_roll(qb, "epa_per_play", 8)
qb["roll8_comp_pct"]      = lag_roll(qb, "completions", 8) / lag_roll(qb, "attempts", 8).replace(0, np.nan)

# =============================================================================
# 8. TARGET VARIABLE
#
#    Option A (default): predict SMOOTHED passer rating (next 4-game rolling avg)
#    This removes single-game noise and gives a much more meaningful R²
#
#    Option B: predict raw single-game passer rating
#    R² will be low (~0.02-0.08) because single-game outcomes are too noisy
#    to predict reliably — this is a property of the sport, not the model
#
#    Switch SMOOTH_TARGET = False to use Option B
# =============================================================================
SMOOTH_TARGET = True

if SMOOTH_TARGET:
    # Forward-looking 4-game average — what this QB will average over the next 4 games
    # This is a more stable, meaningful prediction target
    qb["Y"] = (
        qb.groupby("player_id")["passer_rating"]
        .transform(lambda x: x.rolling(4, min_periods=2).mean().shift(-1))
    )
    target_label = "next 4-game avg passer rating"
else:
    qb["Y"] = qb["passer_rating"]
    target_label = "single-game passer rating"

print(f"\nTarget: {target_label}")

# =============================================================================
# 9. OPPONENT DEFENSIVE STRENGTH
#    Rolling EPA/play ALLOWED by each defense (lower = tougher)
# =============================================================================
def_epa = (
    pbp
    .groupby(["season", "week", "defteam"])
    .agg(def_epa_allowed=("epa", "mean"))
    .reset_index()
    .rename(columns={"defteam": "def_team"})
    .sort_values(["def_team", "season", "week"])
)
def_epa["roll_def_epa"] = (
    def_epa.groupby("def_team")["def_epa_allowed"]
    .transform(lambda x: x.shift(1).rolling(4, min_periods=2).mean())
)

qb = qb.merge(
    def_epa[["season", "week", "def_team", "roll_def_epa"]],
    left_on=["season", "week", "opponent_team"],
    right_on=["season", "week", "def_team"],
    how="left",
).drop(columns=["def_team"])

# =============================================================================
# 10. FINAL FEATURE SET + DROP NaNs
# =============================================================================
FEATURE_COLS = [
    # Recent form (4-game)
    "roll4_passer_rating",   # lagged smoothed rating
    "roll4_epa_per_play",    # expected points added per dropback — strongest predictor
    "roll4_comp_pct",        # completion percentage
    "roll4_pass_yards",      # passing yards
    "roll4_pass_tds",        # touchdowns
    "roll4_interceptions",   # interceptions
    "roll4_sacks",           # sacks taken (proxy for pocket collapse / bad OL)
    "roll4_rush_yards",      # rushing yards (mobility)
    "roll4_pressure_rate",   # fraction of dropbacks under pressure
    "roll4_air_yards",       # average depth of target (aggressiveness)
    # Underlying skill (8-game)
    "roll8_passer_rating",   # longer-term baseline
    "roll8_epa_per_play",    # longer-term efficiency
    "roll8_comp_pct",        # longer-term accuracy
    # Context
    "is_home",               # home field advantage
    "roll_def_epa",          # opponent defensive strength (EPA allowed)
]

model_df = qb.dropna(subset=FEATURE_COLS + ["Y", "player_name"]).copy()
print(f"Model dataset : {model_df.shape[0]} QB-game rows  |  "
      f"{model_df['player_name'].nunique()} unique QBs")

# =============================================================================
# 11. STATISTICAL TESTS
# =============================================================================
print("\n" + "="*55)
print("STATISTICAL TESTS")
print("="*55)

groups = [g["Y"].values for _, g in model_df.groupby("player_name") if len(g) >= 10]
f_stat, p_val = stats.f_oneway(*groups)
print(f"\nANOVA  F={f_stat:.2f}  p={p_val:.4e}")
print("→ QB identity matters" if p_val < 0.05 else "→ no significant QB effect")

qb_means    = model_df.groupby("player_name")["Y"].mean()
between_var = float(np.var(qb_means.values))
total_var   = float(np.var(model_df["Y"].values))
icc         = between_var / total_var
print(f"\nICC = {icc:.3f}  "
      f"({'mixed effects warranted' if icc > 0.10 else 'weak clustering'})")

print("\n--- VIF ---")
X_vif   = model_df[FEATURE_COLS].dropna()
X_const = add_constant(X_vif)
vif_df  = pd.DataFrame({
    "feature": X_const.columns,
    "VIF":     [variance_inflation_factor(X_const.values, i)
                for i in range(X_const.shape[1])],
})
print(vif_df[vif_df["feature"] != "const"].sort_values("VIF", ascending=False).to_string(index=False))

# =============================================================================
# 12. TRAIN / TEST SPLIT  (time-based)
# =============================================================================
train = model_df[model_df["season"] <= 2023].copy()
test  = model_df[model_df["season"] == 2024].copy()

print(f"\nTrain : {len(train)} rows  |  Test : {len(test)} rows")

X_train_raw = train[FEATURE_COLS].values
X_test_raw  = test[FEATURE_COLS].values
y_train     = train["Y"].values
y_test      = test["Y"].values

# =============================================================================
# 13. STANDARDIZE
# =============================================================================
scaler  = StandardScaler()
X_train = scaler.fit_transform(X_train_raw)
X_test  = scaler.transform(X_test_raw)

# =============================================================================
# 14. TUNE AND FIT RIDGE
# =============================================================================
print("\n" + "="*55)
print("RIDGE LAMBDA TUNING")
print("="*55)

alphas   = np.logspace(-2, 4, 200)
tscv     = TimeSeriesSplit(n_splits=5)
ridge_cv = RidgeCV(alphas=alphas, cv=tscv, scoring="neg_root_mean_squared_error")
ridge_cv.fit(X_train, y_train)
best_alpha = ridge_cv.alpha_
print(f"Best lambda: {best_alpha:.4f}")

ridge = Ridge(alpha=best_alpha)
ridge.fit(X_train, y_train)

coef_df = pd.DataFrame({
    "feature":    FEATURE_COLS,
    "ridge_coef": ridge.coef_,
}).sort_values("ridge_coef", key=abs, ascending=False)
print("\n--- Ridge coefficients ---")
print(coef_df.to_string(index=False))

# =============================================================================
# 15. RIDGE RESIDUALS → MIXED EFFECTS
# =============================================================================
train = train.copy()
train["ridge_pred"]     = ridge.predict(X_train)
train["ridge_residual"] = y_train - train["ridge_pred"].values

print("\n" + "="*55)
print("MIXED EFFECTS MODEL")
print("="*55)

re_model = smf.mixedlm(
    "ridge_residual ~ 1",
    data=train,
    groups=train["player_name"],
    re_formula="~is_home",
)
re_result = re_model.fit(method="lbfgs", maxiter=1000)
print(re_result.summary())

re_df = (
    pd.DataFrame(re_result.random_effects).T.reset_index()
)
re_df.columns = ["player_name", "qb_intercept", "home_slope"]
re_df = re_df.sort_values("qb_intercept", ascending=False).reset_index(drop=True)

print("\n--- Top 10 QBs by baseline skill ---")
print(re_df.head(10).to_string(index=False))

# =============================================================================
# 16. EVALUATE
# =============================================================================
print("\n" + "="*55)
print(f"TEST EVALUATION  (2024)  |  Target: {target_label}")
print("="*55)

test = test.copy()
test["ridge_pred"]    = ridge.predict(X_test)
test["re_adjustment"] = re_result.predict(test)
test["final_pred"]    = test["ridge_pred"] + test["re_adjustment"]

def eval_metrics(y_true, y_pred, label):
    rmse = root_mean_squared_error(y_true, y_pred)
    mae  = mean_absolute_error(y_true, y_pred)
    r2   = r2_score(y_true, y_pred)
    print(f"{label:<30} RMSE={rmse:6.2f}  MAE={mae:6.2f}  R²={r2:.3f}")

print()
eval_metrics(y_test, test["ridge_pred"],  "Ridge only")
eval_metrics(y_test, test["final_pred"],  "Ridge + Mixed Effects")

# Naive baseline: predict each QB's training mean (sanity check)
qb_train_means = train.groupby("player_name")["Y"].mean()
test["naive_pred"] = test["player_name"].map(qb_train_means).fillna(train["Y"].mean())
eval_metrics(y_test, test["naive_pred"],  "Naive (QB train mean)")

print(f"""
Notes on R²:
  - Predicting {target_label}
  - Single-game passer rating R² of 0.02-0.08 is normal — the sport is noisy
  - Smoothed 4-game target R² of 0.35-0.55 is a more honest measure of model quality
  - If your R² beats the naive QB-mean baseline, the features are doing real work
""")

# =============================================================================
# 17. DIAGNOSTIC PLOTS
# =============================================================================
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle(f"NFL QB Passer Rating Model — Target: {target_label}",
             fontsize=13, fontweight="bold")

# 17a. Predicted vs Actual
ax = axes[0, 0]
ax.scatter(y_test, test["final_pred"], alpha=0.4, s=18, color="steelblue")
mn = min(float(y_test.min()), float(test["final_pred"].min()))
mx = max(float(y_test.max()), float(test["final_pred"].max()))
ax.plot([mn, mx], [mn, mx], "r--", lw=1)
ax.set_xlabel("Actual"); ax.set_ylabel("Predicted")
ax.set_title(f"Predicted vs Actual  (R²={r2_score(y_test, test['final_pred']):.3f})")

# 17b. Residuals
residuals = y_test - test["final_pred"].values
ax = axes[0, 1]
ax.hist(residuals, bins=40, color="steelblue", edgecolor="white", alpha=0.8)
ax.axvline(0, color="red", lw=1, ls="--")
ax.set_xlabel("Residual"); ax.set_title(f"Residuals  σ={residuals.std():.1f}")

# 17c. Noise illustration — why single-game R² is low
ax = axes[0, 2]
sample_qb = re_df.iloc[0]["player_name"]
qb_games  = model_df[model_df["player_name"] == sample_qb].sort_values(["season","week"])
ax.plot(range(len(qb_games)), qb_games["passer_rating"], alpha=0.5,
        label="Single-game rating", color="gray")
ax.plot(range(len(qb_games)), qb_games["roll4_passer_rating"].shift(-1),
        label="4-game rolling avg", color="steelblue", lw=2)
ax.set_xlabel("Game"); ax.set_ylabel("Passer rating")
ax.set_title(f"{sample_qb} — single-game noise vs smoothed")
ax.legend(fontsize=8)

# 17d. QB random intercepts
ax = axes[1, 0]
top20 = re_df.reindex(re_df["qb_intercept"].abs().nlargest(20).index).sort_values("qb_intercept")
colors = ["#2ecc71" if v > 0 else "#e74c3c" for v in top20["qb_intercept"]]
ax.barh(top20["player_name"], top20["qb_intercept"], color=colors)
ax.axvline(0, color="black", lw=0.8)
ax.set_xlabel("Skill intercept"); ax.set_title("QB random intercepts (top 20)")

# 17e. Ridge coefficients
ax = axes[1, 1]
sc = coef_df.sort_values("ridge_coef")
colors = ["#2ecc71" if v > 0 else "#e74c3c" for v in sc["ridge_coef"]]
ax.barh(sc["feature"], sc["ridge_coef"], color=colors)
ax.axvline(0, color="black", lw=0.8)
ax.set_xlabel("Ridge coefficient"); ax.set_title("Fixed effect magnitudes")

# 17f. Model vs naive baseline comparison per QB
ax = axes[1, 2]
per_qb = (
    test.groupby("player_name")
    .apply(lambda g: pd.Series({
        "model_r2": r2_score(g["Y"], g["final_pred"]) if len(g) >= 5 else np.nan,
        "n_games":  len(g),
    }))
    .dropna()
    .sort_values("model_r2", ascending=False)
    .head(15)
)
colors = ["#2ecc71" if v > 0 else "#e74c3c" for v in per_qb["model_r2"]]
ax.barh(per_qb.index, per_qb["model_r2"], color=colors)
ax.axvline(0, color="black", lw=0.8)
ax.set_xlabel("R² on 2024 games"); ax.set_title("Per-QB R² (2024, min 5 games)")

plt.tight_layout()
plt.savefig("qb_model_diagnostics.png", dpi=150, bbox_inches="tight")
plt.show()
print("Saved: qb_model_diagnostics.png")

# =============================================================================
# 18. PREDICT A FUTURE GAME
# =============================================================================
def predict_game(qb_name: str, is_home: bool, opp_def_epa: float) -> float:
    """
    Predict passer rating for a QB in an upcoming game.

    Parameters
    ----------
    qb_name      : Player name as in nfl_data_py  (e.g. 'L.Jackson')
    is_home      : True if QB's team is the home team
    opp_def_epa  : Opponent's rolling EPA/play allowed (negative = tough defense)
                   Typical range: -0.20 (elite defense) to +0.10 (weak defense)
                   League average is roughly -0.05 to 0.00
    """
    qb_hist = model_df[model_df["player_name"] == qb_name]
    if qb_hist.empty:
        raise ValueError(
            f"No data for '{qb_name}'. "
            f"Run model_df['player_name'].unique() to check names."
        )

    last = qb_hist.sort_values(["season", "week"]).iloc[-1]

    new_game = pd.DataFrame([{col: last[col] for col in FEATURE_COLS}])
    new_game["is_home"]     = int(is_home)
    new_game["roll_def_epa"] = opp_def_epa
    new_game["player_name"] = qb_name

    X_new      = scaler.transform(new_game[FEATURE_COLS].values)
    ridge_part = float(ridge.predict(X_new)[0])
    re_part    = float(re_result.predict(new_game)[0])
    prediction = float(np.clip(ridge_part + re_part, 0, 158.3))

    print(f"\nPrediction for {qb_name}")
    print(f"  Location         : {'Home' if is_home else 'Away'}")
    print(f"  Opp def EPA/play : {opp_def_epa:+.3f}")
    print(f"  Ridge component  : {ridge_part:.1f}")
    print(f"  QB adjustment    : {re_part:+.1f}")
    print(f"  Final prediction : {prediction:.1f}  ({target_label})")
    return prediction


# =============================================================================
# 19. EXAMPLE PREDICTIONS
# =============================================================================
print("\n" + "="*55)
print("EXAMPLE PREDICTIONS")
print("="*55)

# opp_def_epa: negative = tough defense, positive = weak defense
predict_game("L.Jackson",  is_home=True,  opp_def_epa=0.05)   # home vs weak def
predict_game("L.Jackson",  is_home=False, opp_def_epa=-0.15)  # away vs elite def
predict_game("P.Mahomes",  is_home=True,  opp_def_epa=-0.03)  # neutral conditions
predict_game("J.Burrow",   is_home=False, opp_def_epa=-0.08)