"""
Plots for the weather-normalization results
"""

import pandas as pd
import plotly.graph_objects as go

from .. import eda
from .features import MODEL_FEATURES
from .weather_normalization import change_with_normalization, BASELINE_YEAR, hourly_delta_confidence_interval

def plot_normalized_vs_raw(df: pd.DataFrame, preds: pd.DataFrame, years: list[int], zone: str="") -> go.Figure:
    """
    Mean load per year between raw and weather-normalized model
    """
    raw = df[df["usable"]].groupby("year")["mw"].mean().reindex(years)
    normalized = pd.Series({y: preds[f"mw_{y}"].mean() for y in years})

    fig = go.Figure([
        go.Scatter(
            x=years, y=raw.values, 
            name="Raw", 
            mode="lines+markers",
            line=dict(dash="dot"), marker=dict(size=8),
            hovertemplate="%{x} raw: %{y:,.0f} MW<extra></extra>",
        ),
        go.Scatter(
            x=years, 
            y=normalized.values, 
            name="Weather-normalized", mode="lines+markers",
            marker=dict(size=8),
            hovertemplate="%{x} normalized: %{y:,.0f} MW<extra></extra>",
        ),
    ])
    return fig.update_layout(
        title=f"{zone} mean load by year".strip(),
        xaxis=dict(dtick=1),
        yaxis_title="MW",
    )


def _transparent(rgb: str, alpha: float=0.2) -> str:
    """
    "rgb(r, g, b)" -> "rgba(r, g, b, alpha)" for confidence bands
    """
    return rgb.replace("rgb(", "rgba(").replace(")", f", {alpha})")

def plot_change_by_hour_with_bootstrapping(
    draws: pd.DataFrame,
    normalizations: pd.DataFrame,
    years: list[int],
    baseline: int,
    zone: str,
    confidence_level: float=0.95
) -> go.Figure:
    """
    Weather-normalized change vs the baseline year, by hour of day
    """
    years = [y for y in years if y != baseline]
    colors = eda.n_sequential_colors(len(years))

    fig = go.Figure()
    for year, color in zip(years, colors):
        # Deriving the confidence interval bands
        confidence_band = hourly_delta_confidence_interval(draws, normalizations, year, baseline, confidence_level)
        group = str(year)

        # Plot the weather-normalization and associated confidence interval bands
        fig.add_trace(go.Scatter(
            x=confidence_band.index, y=confidence_band["hi"], mode="lines", line=dict(width=0),
            legendgroup=group, showlegend=False, hoverinfo="skip",
        ))
        fig.add_trace(go.Scatter(
            x=confidence_band.index, y=confidence_band["lo"], mode="lines", line=dict(width=0),
            fill="tonexty", fillcolor=_transparent(color),
            legendgroup=group, showlegend=False, hoverinfo="skip",
        ))
        fig.add_trace(go.Scatter(
            x=confidence_band.index, y=confidence_band["normalized_delta"], name=group, line=dict(color=color),
            legendgroup=group,
            customdata=confidence_band[["lo", "hi"]].to_numpy(),
            hovertemplate=f"{year}, %{{x}}:00: %{{y:,.0f}} MW (%{{customdata[0]:,.0f}}-%{{customdata[1]:,.0f}})<extra></extra>",
        ))

    return fig.update_layout(
        title=f"{zone} weather-normalized change vs {baseline}, by hour of day with {confidence_level:.0%} CI".strip(),
        xaxis=dict(title="Hour (local)", dtick=3),
        yaxis=dict(title="Change in MW", rangemode="tozero"),
    )
