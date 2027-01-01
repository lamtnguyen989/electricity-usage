"""
Fitting a weather-normalization regression model for the load data
"""

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import GroupKFold

import sys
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
        fit_model = fit_model(X.iloc[fit_idx], y.iloc[fit_idx], params, sample_weight=None)

        # Predict the fitted on of out-of-fold data for validation
        preds.iloc[val_idx] = fit_model.predict(X.iloc[val_idx])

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
# Bootstrap model to get confidence intervals
# ----------------------------------------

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

    pass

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

