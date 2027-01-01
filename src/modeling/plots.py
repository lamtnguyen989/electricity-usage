"""
Plots for the weather-normalization results
"""

import pandas as pd
import plotly.graph_objects as go

from .. import eda
from .features import MODEL_FEATURES
from .weather_normalization import change_with_normalization, BASELINE_YEAR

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

def plot_change_by_hour(
    normalizations: pd.DataFrame,
    years: list[int],
    baseline: int,
    zone: str,
) -> go.Figure:
    """
    Weather-normalized change vs the baseline year, by hour of day
    """
    years = [y for y in years if y != baseline]
    colors = eda.n_sequential_colors(len(years))

    fig = go.Figure()
    for year, color in zip(years, colors):
        delta = change_with_normalization(normalizations, year, baseline)
        fig.add_trace(go.Scatter(
            x=delta.index, y=delta.values, 
            name=str(year), 
            line=dict(color=color),
            hovertemplate=f"{year}, %{{x}}:00: %{{y:,.0f}} MW<extra></extra>",
        ))
    return fig.update_layout(
        title=f"{zone} weather-normalized change vs {baseline}, by hour of day".strip(),
        xaxis=dict(title="Hour (local)", dtick=3),
        yaxis=dict(title="Change in MW", rangemode="tozero"),
    )
