"""
Downloading EIA-930 dataset script.

EIA data source: https://www.eia.gov/electricity/gridmonitor/dashboard/electric_overview/ 
    These files are updated every 6 months

Usage: python -m src.download 
    Uhhh, since stuff are kinda coupled to the src/data.py file
"""

from pathlib import Path
from datetime import date
import sys
import requests
import pandas as pd

from . import data

# ---------------------------------------------------
# EIA-930 data
# ---------------------------------------------------

# EIA data source metadata
BASE_URL = "https://www.eia.gov/electricity/gridmonitor/sixMonthFiles"
FILE_TEMPLATE = "EIA930_SUBREGION_{year}_{half}.csv"
HALVES = ("Jan_Jun", "Jul_Dec")
STARTING_POINT = (data.STARTING_YEAR, HALVES[0])
EXPECTED_HEADER = b'"Balancing Authority"'


def download_eia_930_year_data(
    year: int, 
    half: str, 
    out_dir: Path=data.RAW_DIR,
    overwrite: bool=False,
    timeout: int=120
) -> Path:
    """
    Download 1 year of EIA-930 data files
    """
    # Setting the template
    name = FILE_TEMPLATE.format(year=year, half=half)
    dest = out_dir/name

    # Overwrite checking 
    if dest.exists() and not overwrite:
        print(f"Skipping {name} cuz it's exists!", file=sys.stderr)
        return dest

    # Requesting the data
    r = requests.get(f"{BASE_URL}/{name}", timeout=timeout)
    r.raise_for_status()

    # EIA answers missing files with 200 + an HTML page, so check the content itself
    if not r.content.startswith(EXPECTED_HEADER):
        raise ValueError(f"{name} header does not match EIA-930 expected header")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(r.content)
    print(f"Save data to {out_dir/name}, {len(r.content) / 1e6:.1f} MB", file=sys.stderr)

    return dest

def _available_halves(year: int) -> list[str]:
    """
    The full halves of `year` that EIA has published
    """
    today = date.today()
    current = (today.year, 0 if (today.month <= 6) else 1)
    start = (STARTING_POINT[0], HALVES.index(STARTING_POINT[1]))
    
    available_halves = []
    for i, half in enumerate(HALVES):
        if start <= (year, i) <= current:
            available_halves.append(half)
    return available_halves

def _is_in_progress(year: int, half: str) -> bool:
    """
    Checking if current period is still in progress
        Mainly to flag if the data is still being updated or not 
    """
    today = date.today()
    return year == today.year and HALVES.index(half) == (0 if (today.month <= 6) else 1)

def download_eia_930_data(
    years: list[int],
    out_dir: Path=data.RAW_DIR,
    overwrite: bool=False,
    refresh_most_recent: bool=True,
    timeout: int=120
):
    """
    Download data for specified year range
    """
    for year in years:
        for half in _available_halves(year):
            refresh = overwrite or (refresh_most_recent and _is_in_progress(year, half))
            download_eia_930_year_data(year, half, out_dir, overwrite=refresh)

# ---------------------------------------------------
# EIA-861 data
# ---------------------------------------------------

EIA861_URL = "https://www.eia.gov/electricity/data/eia861/zip/f861{year}.zip"
EIA861_ARCHIVE_URL = "https://www.eia.gov/electricity/data/eia861/archive/zip/f861{year}.zip"

def download_eia_861_year_data(
    year: int, 
    half: str, 
    out_dir: Path=data.RAW_DIR,
    overwrite: bool=False,
    timeout: int=120
) -> Path:
    """
    Download 1 year of EIA-861 data
    """
    # Checking if the year exists locally
    name = f"eia_861_{year}.zip"
    dest = out_dir/name
    if dest.exists() and not overwrite:
        print(f"Skipping {name} cuz it's exists!", file=sys.stderr)
        return dest

    # Request the data   
    for url in (EIA861_URL, EIA861_ARCHIVE_URL):
        r = requests.get(url.format(year=year), timeout=timeout)
        r.raise_for_status()
        if r.content.startswith(b"PK"):      # real zip, not EIA's HTML "not found" page
            break
    else:
        raise ValueError(f"EIA-861 {year} not found (not published yet?)")
    
    # Write content
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(r.content)
    print(f"Save data to {out_dir/name}, {len(r.content) / 1e6:.1f} MB", file=sys.stderr)
    return dest

def download_eia_861_data(
    years: list[int],
    out_dir: Path=data.RAW_DIR,
    overwrite: bool=False,
    refresh_most_recent: bool=True,
    timeout: int=120
):
    """
    Download data for specified year range
    """
    for year in years:
        for half in _available_halves(year):
            refresh = overwrite or (refresh_most_recent and _is_in_progress(year, half))
            download_eia_861_year_data(year, half, out_dir, overwrite=refresh)

# ----------------------------------------
# Counties data
# ----------------------------------------

COUNTY_CODES_URL = "https://www2.census.gov/geo/docs/reference/codes2020/national_county2020.txt"

def download_county_codes(out_dir: Path=data.RAW_DIR, overwrite: bool=False, timeout: int=60, verbose: bool=False) -> Path:
    """
    Census county FIPS codes with full names
    """
    dest = out_dir/"census_county_codes_2020.txt"
    if dest.exists() and not overwrite:
        print(f"Skipping {dest.name}, already exists", file=sys.stderr)
        return dest
    r = requests.get(COUNTY_CODES_URL, timeout=timeout)
    r.raise_for_status()
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(r.content)

    if verbose:
        print(f"Wrote data to {dest}")
    return dest

CENPOP_DATA_URL = "https://www2.census.gov/geo/docs/reference/cenpop2020/county/CenPop2020_Mean_CO.txt"

def get_census_counties_data_parquet(out_path: Path=data.RAW_DIR/"census_counties_data.parquet", verbose: bool=False):
    # Download counties census data into a dataframe
    df = pd.read_csv(CENPOP_DATA_URL, dtype={"STATEFP": str, "COUNTYFP": str}, encoding="utf-8-sig")

    # Renaming the columns for usage
    df["fips"] = df["STATEFP"] + df["COUNTYFP"]
    df = df.rename(columns={
            "COUNAME": "county", 
            "STNAME": "state", 
            "POPULATION": "population",
            "LATITUDE": "lat", 
            "LONGITUDE": "lon",
        }
    )

    # Saving the dataframe
    df.to_parquet(path=out_path)
    if verbose:
        print(f"Counties data saved to {out_path}")


if __name__ == "__main__":
    year_range = range(STARTING_POINT[0], data.CURRENT_YEAR+1)
    download_eia_930_data(year_range, overwrite=False)
    download_eia_861_data(range(STARTING_POINT[0], data.CURRENT_YEAR), overwrite=False)
    download_county_codes(verbose=True)
    get_census_counties_data_parquet(out_path=data.RAW_DIR/"census_counties_data.parquet", verbose=True)