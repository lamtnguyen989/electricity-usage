"""
Fitting a weather-normalization regression model for the load data
"""

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import GroupKFold
from joblib import Parallel, cpu_count, delayed

import sys
import time
from .features import MODEL_FEATURES

DEFAULT_SEED = 2027

BASELINE_YEAR = 2019

# ----------------------------------------
# Regression model
# ----------------------------------------

XGB_DEFAULT_PARAMS = dict(
    tree_method = "hist",
    grow_policy = "lossguide",  # split at nodes with highest loss change (leaf-wise growth)
    enable_categorical = True,
    max_depth = 0,
    max_leaves=15,
    min_child_weight=50,
    n_estimators = 600,
    learning_rate = 0.03,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state = DEFAULT_SEED,
    n_jobs = 1,
)

def make_regression_model(params: dict | None=None, verbose: bool=False) -> xgb.XGBRegressor:
    """
    Construct the model based on input parameters
    """
    if params is None and verbose:
        print("Building the regressor with default parameters!", file=sys.stderr)

    return xgb.XGBRegressor(**{**XGB_DEFAULT_PARAMS, **(params or {})})

# ----------------------------------------
# Helper methods
# ----------------------------------------

def training_data(df: pd.DataFrame, year: int) -> pd.DataFrame:
    """
    Getting usable data from the frame to to use as training data
    """
    return df[(df["year"] == year) & df["usable"]].reset_index(drop=True)

def fit_model(
    X: pd.DataFrame,
    y: pd.Series,
    params: dict | None = None,
    sample_weight: np.ndarray | None = None
) -> xgb.XGBRegressor:
    """
    Fitting wrapper methods mainly to decide wether or not to sample weights
    """
    return make_regression_model(params).fit(X,y, sample_weight=sample_weight)

def evaluate_weather_normalization(model: xgb.XGBRFRegressor, weather: pd.DataFrame) -> np.ndarray:
    """
    Evaluate weather-normalized load
    """
    return model.predict(weather[MODEL_FEATURES]).astype(float)

def common_weather(df: pd.DataFrame, years: list[int]):
    """
    Filter for all data in which all features are available in the year range
    """
    w = df[df["year"].isin(years) & df[MODEL_FEATURES].notna().all(axis=1)]
    return w.reset_index(drop=True)

# ----------------------------------------
# Base regression modeling
# ----------------------------------------

def _grouping_week(df: pd.DataFrame) -> pd.Series:
    """
    Grouping whole week together so CV-folds hold out contiguous weeks
    """
    return df["date"].dt.isocalendar().week.astype(int)

def fit_year_regression_model(
    df: pd.DataFrame, 
    year: int, 
    cv_folds: int=5, 
    params: dict|None = None,
) -> tuple[xgb.XGBRegressor, dict]:
    """
    Fit the data of the tree regressor model on thhe inputted year
        Return the model and its metrics
    """
    # Filtering usable year data for training
    train_df = training_data(df, year)

    # Targets and features
    X, y = train_df[MODEL_FEATURES], train_df["mw"]

    # Fitting model with `cv_folds`-validation grouped at the weeks granuality
    preds = pd.Series(np.nan, index=train_df.index)
    groups = _grouping_week(train_df)
    for fit_idx, val_idx in GroupKFold(n_splits=cv_folds).split(X, y, groups):
        # Fitting the regression model
        fold_model = fit_model(X.iloc[fit_idx], y.iloc[fit_idx], params, sample_weight=None)

        # Predict the fitted on of out-of-fold data for validation
        preds.iloc[val_idx] = fold_model.predict(X.iloc[val_idx])

    # Collection model metrics
    residual = y - preds
    rmse_mw = float(np.sqrt((residual**2).mean()))

    metrics = {
        "year":                 year,
        "n_hours":              len(train_df),
        "rmse_mw":              rmse_mw,
        "rmse_as_pct_of_mean":  (rmse_mw / float(y.mean())) * 100.0,
        "mape_pct":             float((residual.abs() / y).mean() * 100.0),
        "bias_mw":              float(residual.mean()),
        "r2":                   float(1 - (residual ** 2).sum() / ((y - y.mean()) ** 2).sum())
    }
    model = fit_model(X, y, params, sample_weight=None)

    return model, metrics

def fit_weather_normalization(
    df: pd.DataFrame, 
    years: list[int], 
    weather_years: list[int],
    cv_folds: int=5, 
    params: dict | None = None
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """
    Fit weatrher-normalized models in the years range given
    """
    # Setting up weather and normalization predictions
    weather = common_weather(df, weather_years)
    normalizations = weather[["datetime_utc", "date", "hour", "day_of_week", "day_type", "year"]].rename(columns={"year": "weather_year"})
    
    # Fitting and normalizing
    models, metrics = {}, []
    for year in years:
        model, year_metrics = fit_year_regression_model(df, year, cv_folds, params)
        
        normalizations[f"mw_{year}"] = evaluate_weather_normalization(model, weather)
        metrics.append(year_metrics)
        models[year] = model

    return normalizations, pd.DataFrame(metrics), models

def change_with_normalization(normalized_df: pd.DataFrame, year: int, baseline=BASELINE_YEAR) -> pd.Series:
    """
    Plotting the change of a year with respect to a referenced baseline year
    """
    delta = normalized_df[f"mw_{year}"] - normalized_df[f"mw_{baseline}"]
    return delta.groupby(normalized_df["hour"]).mean().rename(f"delta_{year}")

# ----------------------------------------
# Bootstrap model to quantify model sensitivity
# ----------------------------------------


def _week_indexing(train_df: pd.DataFrame) -> tuple[np.ndarray, int]:
    """
    Label each row with its week's position among the year's training weeks, and count the weeks
    """
    idx, weeks = pd.factorize(_grouping_week(train_df), sort=True)
    return idx, len(weeks)


def _draw_week_counts(n_weeks: int, rng: np.random.Generator) -> np.ndarray:
    """
    How many times each week is drawn when sampling n_weeks weeks with replacement
    """
    return rng.multinomial(n_weeks, np.full(n_weeks, 1 / n_weeks))

def _bootstrap_chunk(
    tasks: list[tuple[int, int, np.ndarray]],
    trains: dict[int, tuple[pd.DataFrame, pd.Series, np.ndarray]],
    weather: pd.DataFrame,
    params: dict,
) -> list[pd.DataFrame]:
    """
    Worker: fit and predict a batch of (boot, year, week_counts) tasks with the shared steps
    """
    hours = weather["hour"].to_numpy()
    out = []
    for b, year, counts in tasks:
        X, y, week_idx = trains[year]
        model = fit_model(X, y, params, sample_weight=counts[week_idx].astype(float))
        pred = pd.Series(evaluate_weather_normalization(model, weather))
        by_hour = pred.groupby(hours).mean()
        out.append(pd.DataFrame({
            "boot": b, "year": year, "hour": by_hour.index, "mw_hour": by_hour.to_numpy(), "mw_mean": pred.mean(),
        }))
    return out

def bootstrap_weather_normalization(
    df: pd.DataFrame,
    years: list[int],
    weather_years: list[int],
    n_boot: int=200,
    params: dict | None=None,
    seed: int=DEFAULT_SEED,
    n_workers: int=1,
    verbose: bool=True,
) -> pd.DataFrame:
    """
    Block bootstrap draws of normalized loads 
    """
    rng = np.random.default_rng(seed=seed)
    weather = common_weather(df, weather_years)

    # Sharding the work
    training_info, n_weeks = {}, {}
    for year in years:
        training_df = training_data(df, year)
        idx, n_weeks[year] = _week_indexing(training_df)
        training_info[year] = (training_df[MODEL_FEATURES], training_df["mw"], idx)

    tasks = [(b, y, _draw_week_counts(n_weeks[y], rng)) for b in range(n_boot) for y in years]

    # Fitting bootstrappings in parallel
    fit_params = {"n_jobs": 1, **(params or {})} 
    workers = n_workers if n_workers > 0 else cpu_count()
    n_chunks = workers * 4   # a few chunks per worker for load balancing
    chunks = [tasks[i::n_chunks] for i in range(n_chunks) if tasks[i::n_chunks]]

    t0 = time.time()
    results = Parallel(n_jobs=n_workers, verbose=10 if verbose else 0)(
        delayed(_bootstrap_chunk)(chunk, training_info, weather, fit_params) for chunk in chunks
    )
    if verbose:
        print(f"{len(tasks)} fits took {time.time() - t0:.0f}s.", file=sys.stderr)

    # Collect and sort bootstraping draws
    draws = pd.concat([r for chunk in results for r in chunk], ignore_index=True)
    return draws.sort_values(["boot", "year", "hour"]).reset_index(drop=True)


def change_curves_stats(curves: pd.DataFrame) -> pd.DataFrame:
    """
    Statistics of the change-curves data
    """
    mean, low = curves.mean(axis=1), curves.min(axis=1)
    return pd.DataFrame(
        {
            "delta_mean_mw" : mean,
            "delta_min_mw" : low,
            "delta_flatness" : low/mean
        }
    )

def _model_delta_curves(normalizations_df: pd.DataFrame, years: list[int], baseline: int) -> pd.DataFrame:
    """
    Computing the change curves of the main model fit
    """
    curves = {year: change_with_normalization(normalizations_df, year, baseline) for year in years}
    return pd.DataFrame(curves).T.rename_axis("year")

def _bootstrap_delta_curves(draws: pd.DataFrame, baseline: int) -> pd.DataFrame:
    """
    The change curves with respect to baseline year computed from bootstrapping draws
    """
    wide = draws.pivot_table(index=["boot", "year"], columns="hour", values="mw_hour")
    return wide.sub(wide.xs(baseline, level="year"), level="boot")

def summarize_bootstraping(
    draws: pd.DataFrame,
    normalizations: pd.DataFrame,
    years: list[int],
    baseline: int=BASELINE_YEAR,
    confidence_level: float=0.95
) -> pd.DataFrame:
    """
    Summarizing bootstraping distributions to produce confidence intervals
    """
    # Deriving quantile range from the confidence level
    quantile_low, quantile_high = (1-confidence_level)/2, 1-(1-confidence_level)/2

    # Bootstrap distributions
    bootstrap_stats = change_curves_stats(_bootstrap_delta_curves(draws, baseline))
    bootstrap_stats["norm_mean_mw"] = draws.groupby(["boot", "year"])["mw_mean"].first()
    lo = bootstrap_stats.groupby("year").quantile(quantile_low)
    hi = bootstrap_stats.groupby("year").quantile(quantile_high)

    # Delta estimates from the main fit
    weather_norm_delta_stats = change_curves_stats(_model_delta_curves(normalizations, years, baseline))
    weather_norm_delta_stats["norm_mean_mw"] = [float(normalizations[f"mw_{y}"].mean()) for y in years]

    # Confidence interval table
    cols = ["norm_mean_mw", "delta_mean_mw", "delta_min_mw", "delta_flatness"]
    out = {}
    for col in cols:
        out[col] = weather_norm_delta_stats[col]
        out[f"{col}_lo"] = lo[col]
        out[f"{col}_hi"] = hi[col]
    table = pd.DataFrame(out).loc[years]
    return table.drop(index=baseline, errors="ignore")

def hourly_delta_confidence_interval(
    draws: pd.DataFrame,
    normalizations: pd.DataFrame,
    year: int,
    baseline: int=BASELINE_YEAR,
    confidence_level: float=0.95
) -> pd.DataFrame:
    """
    Plotting the hourly change confidence interval
    """
    # Deriving quantile range from the confidence level
    quantile_low, quantile_high = (1-confidence_level)/2, 1-(1-confidence_level)/2

    bootstrap_diff_curves = _bootstrap_delta_curves(draws, baseline).xs(year, level="year")
    normalization_change_curves = change_with_normalization(normalizations, year, baseline)
    return pd.DataFrame(
        {
            "normalized_delta"  : normalization_change_curves, 
            "lo"                : bootstrap_diff_curves.quantile(quantile_low), 
            "hi"                : bootstrap_diff_curves.quantile(quantile_high)
        }
    ).rename_axis("hour")

# ----------------------------------------
# Quantify the weather effect through the models
# ----------------------------------------

def yearly_weather_effect(df: pd.DataFrame, preds: pd.DataFrame, years: list[int]) -> pd.DataFrame:
    """
    Per year: how harsh the weather was, raw vs weather-normalized mean load, and the gap between them
    - heating/cooling_kdeg_hrs : total degree-hours below/above 65°F, in thousands
    - weather_effect_mw        : raw - normalized (> 0: that year's weather pushed load up)
    """
    obs = df[df["usable"]]
    table = obs.groupby("year").agg(
        heating_kdeg_hrs=("heating_degrees", "sum"),
        cooling_kdeg_hrs=("cooling_degrees", "sum"),
        min_temp=("temperature_2m", "min"),
        max_temp=("temperature_2m", "max"),
        raw_mean_mw=("mw", "mean"),
    ).loc[years]
    table[["heating_kdeg_hrs", "cooling_kdeg_hrs"]] /= 1000
    table["norm_mean_mw"] = [float(preds[f"mw_{y}"].mean()) for y in years]   # XGBoost predicts float32
    table["weather_effect_mw"] = table["raw_mean_mw"] - table["norm_mean_mw"]
    return table

def monthly_weather_effect(df: pd.DataFrame, preds: pd.DataFrame, year: int) -> pd.DataFrame:
    """
    One year by month: actual vs that year's model on the common weather (same month), plus how the
    month's heating/cooling degrees (mean per hour) compare with the all-years average
    """
    obs = df[df["usable"]]
    o = obs[obs["year"] == year]
    month = lambda d: d["date"].dt.month

    table = pd.DataFrame({
        f"actual_{year}":     o.groupby(month(o))["mw"].mean(),
        f"normalized_{year}": preds.groupby(month(preds))[f"mw_{year}"].mean().astype(float),
        f"heat_deg_{year}":   o.groupby(month(o))["heating_degrees"].mean(),
        "heat_deg_avg":       obs.groupby(month(obs))["heating_degrees"].mean(),
        f"cool_deg_{year}":   o.groupby(month(o))["cooling_degrees"].mean(),
        "cool_deg_avg":       obs.groupby(month(obs))["cooling_degrees"].mean(),
    }).rename_axis("month")
    table.insert(2, "weather_effect_mw", table[f"actual_{year}"] - table[f"normalized_{year}"])
    return table

