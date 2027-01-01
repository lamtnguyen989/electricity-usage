import pandas as pd

def _run_lengths(s: pd.Series) -> pd.Series:
    """
    Length of the run of identical consecutive values each element belongs to
    """
    run_id = (s != s.shift()).cumsum()
    return s.groupby(run_id).transform("size")


def flag_nonpositive(mw: pd.Series) -> pd.Series:
    """
    Zero or negative demand, physically impossible
    """
    return mw <= 0


def flag_spikes(mw: pd.Series, window: int=168, ratio: float=3.0) -> pd.Series:
    """
    Hours more than `ratio` times above (or below 1/ratio of) the centred weekly median
    """
    weekly_median = mw.rolling(window, center=True, min_periods=24).median()
    r = mw / weekly_median
    return (r > ratio) | (r < 1 / ratio)


def flag_frozen(mw: pd.Series, min_run: int=24) -> pd.Series:
    """
    Values repeated unchanged for at least `min_run` hours in a row (a stuck meter or feed)
    """
    return mw.notna() & (_run_lengths(mw) >= min_run)


def flag_short_gaps(mw: pd.Series, max_gap: int=3) -> pd.Series:
    """
    Missing hours that belong to a gap of at most `max_gap` hours
    """
    missing = mw.isna()
    return missing & (_run_lengths(missing) <= max_gap)


def fill_short_gaps(mw: pd.Series, max_gap: int=3) -> pd.Series:
    """
    Linearly interpolate gaps of at most `max_gap` hours; longer gaps stay NaN
    """
    short = flag_short_gaps(mw, max_gap)
    filled = mw.interpolate(limit_area="inside")   # never extrapolate past the ends
    return mw.where(~short, filled)


# ----------------------------------------
# Applying the rules to a zone-hourly frame
# ----------------------------------------

def clean_zone_load(
    z: pd.DataFrame,
    spike_ratio: float=3.0,
    frozen_hours: int=24,
    max_gap: int=3,
) -> pd.DataFrame:
    """
    Clean `mw` per zone and record what happened to every hour

    Order: nonpositive -> spikes -> frozen (all set to NaN), then short gaps filled.
    - `mw_raw`    : the original value
    - `mw_status` : why the original value was unusable (ok / missing / nonpositive / spike / frozen)
    - `mw_filled` : True where `mw` is an interpolated value
    """
    z = z.sort_values(["zone", "datetime_utc"]).reset_index(drop=True)
    z["mw_raw"] = z["mw"]
    status = pd.Series("ok", index=z.index)
    status[z["mw"].isna()] = "missing"
    if "mw_nonpositive" in z:                      # already set to NaN by data.clean_eia_frame
        status[z["mw_nonpositive"].astype(bool)] = "nonpositive"

    by_zone = lambda col: z.groupby("zone", observed=True)[col]

    # Remove bad values, one rule at a time (later rules see earlier removals as NaN)
    rules = [
        ("nonpositive", lambda s: flag_nonpositive(s)),
        ("spike",       lambda s: flag_spikes(s, ratio=spike_ratio)),
        ("frozen",      lambda s: flag_frozen(s, min_run=frozen_hours)),
    ]
    for name, rule in rules:
        mask = by_zone("mw").transform(rule).fillna(False).astype(bool)
        status[mask] = name
        z.loc[mask, "mw"] = float("nan")

    # Fill short gaps (including single removed spike hours)
    filled = by_zone("mw").transform(lambda s: fill_short_gaps(s, max_gap))
    z["mw_filled"] = z["mw"].isna() & filled.notna()
    z["mw"] = filled

    z["mw_status"] = pd.Categorical(status, categories=["ok", "missing", "nonpositive", "spike", "frozen"])
    return z


def correction_log(z: pd.DataFrame) -> pd.DataFrame:
    """
    Hours per zone and year: how many had each problem, how many were filled, how many remain NaN
    """
    year = z["datetime_utc"].dt.year.rename("year")
    log = (z.groupby(["zone", year, "mw_status"], observed=True).size()
            .unstack("mw_status", fill_value=0))
    log["filled"] = z.groupby(["zone", year], observed=True)["mw_filled"].sum()
    log["still_nan"] = z.groupby(["zone", year], observed=True)["mw"].apply(lambda s: s.isna().sum())
    return log