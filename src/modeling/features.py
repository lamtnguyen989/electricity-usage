"""
Feature table for one zone
"""

import holidays
import pandas as pd
import numpy as np

BALANCE_POINT_F = 65.0

WEATHER_FEATURES =  [
    "temperature_2m", "dew_point_2m", "relative_humidity_2m", "shortwave_radiation", "wind_speed_10m",  # Downloaded features
    "avg_temp_3h", "avg_temp_24h", "avg_temp_72h", "heating_degrees", "cooling_degrees", "heating_degrees_avg_24h", "cooling_degrees_avg_24h",
]
CALENDAR_FEATURES = ["hour", "day_of_week", "day_type"]
MODEL_FEATURES = WEATHER_FEATURES + CALENDAR_FEATURES

DAY_TYPES = ["weekday", "saturday", "sunday", "holiday"]

# COVID-19 distortion window (commercial load shutdowns); rows are flagged, not dropped
COVID_START = pd.Timestamp("2020-03-15", tz="UTC")
COVID_END = pd.Timestamp("2020-12-31 23:00", tz="UTC")


def add_derived_weather_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Adding derived features to the weather data frame
    """
    df = df.sort_values("datetime_utc").reset_index(drop=True)
    temp = df["temperature_2m"]

    # Trailing temperature windows
    df["avg_temp_3h"] = temp.rolling(3, min_periods=3).mean()
    df["avg_temp_24h"] = temp.rolling(24, min_periods=24).mean()
    df["avg_temp_72h"] = temp.rolling(72, min_periods=72).mean()

    # Heating and cooling
    df["heating_degrees"] = (BALANCE_POINT_F - temp).clip(lower=0)
    df["cooling_degrees"] = (temp - BALANCE_POINT_F).clip(lower=0)
    df["heating_degrees_avg_24h"] = (BALANCE_POINT_F - df["avg_temp_24h"]).clip(lower=0)
    df["cooling_degrees_avg_24h"] = (df["avg_temp_24h"] - BALANCE_POINT_F).clip(lower=0)
    return df

def add_calendar_features(df: pd.DataFrame, tz: str) -> pd.DataFrame:
    """
    Adding holiday and temporal flags
    """
    # Normalize time frame to local timezone
    local_df = df["datetime_utc"].dt.tz_convert(tz)
    df["hour"] = local_df.dt.hour
    df["day_of_week"] = local_df.dt.dayofweek
    df["year"] = local_df.dt.year
    df["date"] = local_df.dt.tz_localize(None).dt.normalize()

    # Categorize the day types
    years = range(int(df["year"].min()), int(df["year"].max()) + 1)
    us_holidays = holidays.US(years=years)
    is_holiday = df["date"].dt.date.isin(us_holidays.keys())
    day_type = np.select(   # First match wins
        [is_holiday, df["day_of_week"] == 5, df["day_of_week"] == 6],
        ["holiday", "saturday", "sunday"],
        default="weekday",
    )
    df["day_type"] = pd.Categorical(day_type, categories=DAY_TYPES)

    return df

def build_zone_features(
    load_df: pd.DataFrame, 
    weather: pd.DataFrame, 
    zone: str,
    tz: str
) -> pd.DataFrame:
    """
    Feature table for a given zone
    """
    # Filter zone data
    z = load_df[load_df["zone"] == zone][["datetime_utc", "mw", "mw_filled", "mw_status", "preliminary"]].copy()
    
    # Adding weather data features
    w = add_derived_weather_features(weather.drop(columns=["zone"], errors="ignore"))

    # Merge the datasets
    df = z.merge(w, on="datetime_utc", how="left", validate="one_to_one")
    df = add_calendar_features(df, tz)
    df["covid"] = df["datetime_utc"].between(COVID_START, COVID_END)
    df["zone"] = zone

    # Flagging usable data
    features_ok = df[MODEL_FEATURES].notna().all(axis=1)
    df["usable"] = df["mw"].notna() & ~df["mw_filled"] & features_ok
    return df

def expected_hours(year: int) -> int:
    """
    Return the expected numbers of hours in a year (with leap year considerations)
    """
    return 8784 if pd.Timestamp(year=year, month=1, day=1).is_leap_year else 8760
