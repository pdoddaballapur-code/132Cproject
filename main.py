import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import nfl_data_py as nfl
from scipy import stats
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import root_mean_squared_error, mean_absolute_error, r2_score
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tools.tools import add_constant
import statsmodels.formula.api as smf

#Calculate passer rating
def calc_passer_rating(completions, attempts, yards, touchdowns, interceptions):
    att = attempts.replace(0, np.nan)
    a = ((completions / att) - 0.3) * 5
    b = ((yards / att) - 3) * 0.25
    c = (touchdowns / att) * 20
    d = 2.375 - (interceptions / att * 25)
    a, b, c, d = a.clip(0, 2.375), b.clip(0, 2.375), c.clip(0, 2.375), d.clip(0, 2.375)
    return ((a + b + c + d) / 6 * 100).clip(0, 158.3)

#get all raw data
SEASONS = [2010,2011,2012,2013,2014, 2015, 2016,2017,2018,2019, 2020, 2021, 2022, 2023, 2024]

weekly = nfl.import_weekly_data(years=SEASONS, downcast=True)

schedules = nfl.import_schedules(years=SEASONS)[
    ["season", "week", "home_team", "away_team"]
]
pbp = nfl.import_pbp_data(years=SEASONS, columns=[
    "game_id", "season", "week", "passer_player_name", "passer_player_id",
    "play_type", "complete_pass", "yards_gained",
    "epa", "qb_hit", "qb_scramble", "sack",
    "air_yards", "yards_after_catch",
    "posteam", "defteam",
])

#Collect all passing plays
pbp = pbp[pbp["play_type"] == "pass"].copy()
pbp["pass_attempt"] = 1

pbp_agg = (
    pbp
    .groupby(["season", "week", "passer_player_id", "passer_player_name", "posteam"])
    .agg(
        epa_per_play    = ("epa",           "mean"),
        pressure_rate   = ("qb_hit",        "mean"),
        avg_air_yards   = ("air_yards",     "mean"),
        attempts_pbp    = ("pass_attempt",  "sum"),
    )
    .reset_index()
    .rename(columns={
        "passer_player_id":   "player_id",
        "passer_player_name": "player_name",
        "posteam":            "recent_team",
    })
)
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

qb = qb.merge(
    pbp_agg[["season", "week", "player_id", "epa_per_play", "pressure_rate", "avg_air_yards"]],
    on=["season", "week", "player_id"],
    how="left",
)
#sorting home games
qb = qb.merge(
    schedules,
    how="left",
    left_on=["season", "week", "recent_team"],
    right_on=["season", "week", "home_team"],
)
qb["is_home"] = qb["home_team"].notna().astype(int)
qb.drop(columns=["home_team", "away_team"], errors="ignore", inplace=True)
qb = qb.sort_values(["player_id", "season", "week"]).reset_index(drop=True)

def lag_roll(df, col, window):
    return (
        df.groupby("player_id")[col]
        .transform(lambda x: x.shift(1).rolling(window, min_periods=max(2, window // 2)).mean())
    )
qb["4game_comp_pct"]      = lag_roll(qb, "completions", 4) / lag_roll(qb, "attempts", 4).replace(0, np.nan)
qb["4game_pass_yards"]    = lag_roll(qb, "passing_yards", 4)
qb["4game_pass_tds"]      = lag_roll(qb, "passing_tds", 4)
qb["4game_interceptions"] = lag_roll(qb, "interceptions", 4)
qb["4game_sacks"]         = lag_roll(qb, "sacks", 4)
qb["4game_rush_yards"]    = lag_roll(qb, "rushing_yards", 4)
qb["4game_passer_rating"] = lag_roll(qb, "passer_rating", 4)
qb["4game_epa_per_play"]  = lag_roll(qb, "epa_per_play", 4)
qb["4game_pressure_rate"] = lag_roll(qb, "pressure_rate", 4)
qb["4game_air_yards"]     = lag_roll(qb, "avg_air_yards", 4)

qb["8game_passer_rating"] = lag_roll(qb, "passer_rating", 8)
qb["8game_epa_per_play"]  = lag_roll(qb, "epa_per_play", 8)
qb["8game_comp_pct"]      = lag_roll(qb, "completions", 8) / lag_roll(qb, "attempts", 8).replace(0, np.nan)
SMOOTH_TARGET = True

if SMOOTH_TARGET:
    qb["Y"] = (
        qb.groupby("player_id")["passer_rating"]
        .transform(lambda x: x.rolling(4, min_periods=2).mean().shift(-1))
    )
    target_label = "next 4-game avg passer rating"
else:
    qb["Y"] = qb["passer_rating"]
    target_label = "single-game passer rating"

#calculating defense parameters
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

#number of parameters
FEATURE_COLS = [

    "4game_passer_rating",
    "4game_epa_per_play",
    "4game_comp_pct",
    "4game_pass_yards",
    "4game_pass_tds",
    "4game_interceptions",
    "4game_sacks",
    "4game_rush_yards",
    "4game_pressure_rate",
    "4game_air_yards",

    "8game_passer_rating",
    "8game_epa_per_play",
    "8game_comp_pct",

    "is_home",
    "roll_def_epa",
]

model_df = qb.dropna(subset=FEATURE_COLS + ["Y", "player_name"]).copy()
print(f"Model dataset : {model_df.shape[0]} QB-game rows  |  "
      f"{model_df['player_name'].nunique()} unique QBs")

#ANOVA
groups = [g["Y"].values for _, g in model_df.groupby("player_name") if len(g) >= 10]
f_stat, p_val = stats.f_oneway(*groups)
print(f"\nANOVA  F={f_stat:.2f}  p={p_val:.4e}")

qb_means    = model_df.groupby("player_name")["Y"].mean()
between_var = float(np.var(qb_means.values))
total_var   = float(np.var(model_df["Y"].values))
icc         = between_var / total_var
#Check ICC for if qb skill is needed
print(f"\nICC = {icc:.3f}  ")

#VIF list
X_vif   = model_df[FEATURE_COLS].dropna()
X_const = add_constant(X_vif)
vif_df  = pd.DataFrame({
    "feature": X_const.columns,
    "VIF":     [variance_inflation_factor(X_const.values, i)
                for i in range(X_const.shape[1])],
})
print(vif_df[vif_df["feature"] != "const"].sort_values("VIF", ascending=False).to_string(index=False))

#checking the fit of our trained model vs the fit on testing (cross validation)
train = model_df[model_df["season"] <= 2023].copy()
test  = model_df[model_df["season"] == 2024].copy()
print(f"\nTrain : {len(train)} rows  and Test : {len(test)} rows")

X_train_raw = train[FEATURE_COLS].values
X_test_raw  = test[FEATURE_COLS].values
y_train     = train["Y"].values
y_test      = test["Y"].values

#standardizing and normalizing
scaler  = StandardScaler()
X_train = scaler.fit_transform(X_train_raw)
X_test  = scaler.transform(X_test_raw)

#find the appropriate lambda
alphas   = np.logspace(-2, 4, 200)
tscv     = TimeSeriesSplit(n_splits=5)
ridge_cv = RidgeCV(alphas=alphas, cv=tscv, scoring="neg_root_mean_squared_error")
ridge_cv.fit(X_train, y_train)
best_alpha = ridge_cv.alpha_
print(f"lambda: {best_alpha:.4f}")

ridge = Ridge(alpha=best_alpha)
ridge.fit(X_train, y_train)
coef_df = pd.DataFrame({
    "feature":    FEATURE_COLS,
    "ridge_coef": ridge.coef_,
}).sort_values("ridge_coef", key=abs, ascending=False)
print(coef_df.to_string(index=False))

#find the mixed effect skill parameters to add
train = train.copy()
train["ridge_pred"]     = ridge.predict(X_train)
train["ridge_residual"] = y_train - train["ridge_pred"].values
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

#best skilled qb list
print(re_df.head(10).to_string(index=False))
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
qb_train_means = train.groupby("player_name")["Y"].mean()
test["naive_pred"] = test["player_name"].map(qb_train_means).fillna(train["Y"].mean())
eval_metrics(y_test, test["naive_pred"],  "Naive (QB train mean)")

#plots
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle(f"NFL QB Passer Rating Model — Target: {target_label}",
             fontsize=13, fontweight="bold")
ax = axes[0, 0]
ax.scatter(y_test, test["final_pred"], alpha=0.4, s=18, color="steelblue")
mn = min(float(y_test.min()), float(test["final_pred"].min()))
mx = max(float(y_test.max()), float(test["final_pred"].max()))
ax.plot([mn, mx], [mn, mx], "r--", lw=1)
ax.set_xlabel("Actual"); ax.set_ylabel("Predicted")
ax.set_title(f"Predicted vs Actual  (R²={r2_score(y_test, test['final_pred']):.3f})")


residuals = y_test - test["final_pred"].values
ax = axes[0, 1]
ax.hist(residuals, bins=40, color="steelblue", edgecolor="white", alpha=0.8)
ax.axvline(0, color="red", lw=1, ls="--")
ax.set_xlabel("Residual"); ax.set_title(f"Residuals  σ={residuals.std():.1f}")


ax = axes[0, 2]
sample_qb = re_df.iloc[0]["player_name"]
qb_games  = model_df[model_df["player_name"] == sample_qb].sort_values(["season","week"])
ax.plot(range(len(qb_games)), qb_games["passer_rating"], alpha=0.5,
        label="Single-game rating", color="gray")
ax.plot(range(len(qb_games)), qb_games["4game_passer_rating"].shift(-1),
        label="4-game rolling avg", color="steelblue", lw=2)
ax.set_xlabel("Game"); ax.set_ylabel("Passer rating")
ax.set_title(f"{sample_qb} — single-game noise vs smoothed")
ax.legend(fontsize=8)

ax = axes[1, 0]
top20 = re_df.reindex(re_df["qb_intercept"].abs().nlargest(20).index).sort_values("qb_intercept")
colors = ["#2ecc71" if v > 0 else "#e74c3c" for v in top20["qb_intercept"]]
ax.barh(top20["player_name"], top20["qb_intercept"], color=colors)
ax.axvline(0, color="black", lw=0.8)
ax.set_xlabel("Skill intercept"); ax.set_title("QB random intercepts (top 20)")

ax = axes[1, 1]
sc = coef_df.sort_values("ridge_coef")
colors = ["#2ecc71" if v > 0 else "#e74c3c" for v in sc["ridge_coef"]]
ax.barh(sc["feature"], sc["ridge_coef"], color=colors)
ax.axvline(0, color="black", lw=0.8)
ax.set_xlabel("Ridge coefficient"); ax.set_title("Fixed effect magnitudes")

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


#predict a future game
def predict_game(qb_name: str, is_home: bool, opp_def_epa: float) -> float:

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

#examples
predict_game("L.Jackson",  is_home=True,  opp_def_epa=0.05)   # home vs weak def
predict_game("L.Jackson",  is_home=False, opp_def_epa=-0.15)  # away vs elite def
predict_game("P.Mahomes",  is_home=True,  opp_def_epa=-0.03)  # neutral conditions
predict_game("J.Burrow",   is_home=False, opp_def_epa=-0.08)  # neutral conditions
