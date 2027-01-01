"""
Open-Meteo weather data
"""

import requests
import pandas as pd
from pathlib import Path

from . import data

OPEN_METEO_ARCHIVE_ENDPOINT = "https://archive-api.open-meteo.com/v1/archive"
WEATHER_VARS = ["temperature_2m", "dew_point_2m", "relative_humidity_2m", "shortwave_radiation", "wind_speed_10m", "precipitation", "snowfall"]

def get_zone_locations(
    zone: str,
    n_counties = 10,
    year: int = 2025
) -> pd.DataFrame:
    """
    Get `n_counties` most populous counties
    """
    counties = data.get_zone_counties(zone, year=year).dropna(subset=["fips"])
    counties = counties.head(n_counties)

    return pd.DataFrame({
        "location"  : counties["county_name"] + ", " + counties["state_abbr"],
        "fips"      : counties["fips"],
        "lat"       : counties["lat"],
        "lon"       : counties["lon"],
        "weight"    : counties["population"],
    }).reset_index(drop=True)

def download_zone_weather(
    zone: str,
    n_counties: int=10,
    start_date: str="2019-01-01",
    end_date: str="2026-12-30",
    out_dir: Path=data.RAW_DIR,
    overwrite: bool=False,
    timeout: int=120
) -> Path:
    """
    Download hourly weather from `n_counties` in the zone
    """
    # Already available checks
    dest = out_dir/f"openmeteo_{zone}_{n_counties}_counties_{start_date}_{end_date}.csv"
    if dest.exists() and not overwrite:
        print(f"Skipping {dest.name}, already exists")
        return dest

    # Request all weather data in a singluar request
    zone_counties_locations = get_zone_locations(zone, n_counties)
    params = {
        "latitude"          : ",".join(str(lat) for lat in zone_counties_locations["lat"]),
        "longitude"         : ",".join(str(lon) for lon in zone_counties_locations["lon"]),
        "start_date"        : start_date,
        "end_date"          : end_date,
        "hourly"            : ",".join(WEATHER_VARS),
        "temperature_unit"  : "fahrenheit",
        "timezone"          : "GMT",
        "models"            : "era5",   # pin one model so every year is consistent
    }
    r = requests.get(OPEN_METEO_ARCHIVE_ENDPOINT, params=params, timeout=timeout)
    r.raise_for_status()
    results = r.json()
    if isinstance(results, dict):   # a single location comes back as one object, not a list
        results = [results]

    # Make it into a Data Frame and export it as csv
    frames = []
    for loc, res in zip(zone_counties_locations.itertuples(), results):
        df = pd.DataFrame(res["hourly"])
        df["location"] = loc.location
        df["fips"] = loc.fips
        df["weight"] = loc.weight
        frames.append(df)

    out_dir.mkdir(parents=True, exist_ok=True)
    pd.concat(frames, ignore_index=True).to_csv(dest, index=False)
    print(f"Saved {dest.name}")
    return dest
    
def build_population_weighted_zone_weather(path: Path, zone: str) -> pd.DataFrame:
    """
    Weighted-average a zone's locations into one hourly weather series
    """
    df = pd.read_csv(path, dtype={"fips": str})
    df["datetime_utc"] = pd.to_datetime(df["time"], utc=True)

    # Radiation is the mean of the PRECEDING hour, so shift it to hour-beginning like the load
    df = df.sort_values(["location", "datetime_utc"])
    df["shortwave_radiation"] = df.groupby("location")["shortwave_radiation"].shift(-1)

    # Weighted mean across locations for each hour
    weighted = df[WEATHER_VARS].mul(df["weight"], axis=0)
    weighted["datetime_utc"] = df["datetime_utc"]
    weighted["weight"] = df["weight"]
    z = weighted.groupby("datetime_utc").sum(min_count=1)
    z[WEATHER_VARS] = z[WEATHER_VARS].div(z["weight"], axis=0)

    z = z.drop(columns="weight").reset_index()
    z["zone"] = zone
    return z

