"""Plotly figure builders. Observations are indigo, forecasts cyan, the trend baseline rust,
reference lines muted grey and dashed. Text never uses a series colour."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

import pandas as pd
import plotly.graph_objects as go

from app.ui import CYAN, GRID, INDIGO, MUTED, NAVY, RUST

FONT = dict(family="Inter, Segoe UI, system-ui, -apple-system, sans-serif", color=NAVY, size=13)


def _base(fig: go.Figure, *, height: int = 380, y_title: str | None = None, hover: str = "closest") -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=8, r=8, t=36, b=8),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=FONT,
        hovermode=hover,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, font=dict(color=MUTED, size=12)),
        hoverlabel=dict(bgcolor="#FFFFFF", bordercolor="#D7DEEC", font=dict(color=NAVY)),
    )
    fig.update_xaxes(showgrid=False, linecolor="#C9D2E5", tickfont=dict(color=MUTED), zeroline=False)
    fig.update_yaxes(gridcolor=GRID, linecolor="#C9D2E5", tickfont=dict(color=MUTED), zeroline=False,
                     title=dict(text=y_title, font=dict(color=MUTED, size=12)) if y_title else None)
    return fig


def _threshold(fig: go.Figure, threshold: float) -> None:
    fig.add_hline(
        y=threshold, line=dict(color="#94A3B8", width=1.5, dash="dash"),
        annotation_text=f"{threshold:.0f} mg/dL (experimental threshold)",
        annotation_position="top left", annotation_font=dict(color=MUTED, size=11),
    )


def twin_chart(
    history: pd.DataFrame,
    *,
    head: datetime | None,
    clock: datetime | None,
    forecast: dict[str, Any] | None,
    band: tuple[float, float] | None,
    threshold: float,
    horizon_min: int = 120,
) -> go.Figure:
    fig = go.Figure()
    if not history.empty:
        fig.add_trace(go.Scatter(
            x=history["timestamp"], y=history["glucose_mg_dl"], mode="lines+markers", name="Observed CGM",
            line=dict(color=INDIGO, width=2), marker=dict(size=5, color=INDIGO),
            hovertemplate="%{x|%H:%M}<br>%{y:.0f} mg/dL observed<extra></extra>",
        ))
    if head is not None:
        fig.add_vrect(
            x0=head, x1=head + timedelta(minutes=horizon_min), fillcolor="#ECFEFF", opacity=0.6, line_width=0,
            annotation_text="forecast horizon · not observed", annotation_position="top left",
            annotation_font=dict(color="#0E4F5E", size=11), layer="below",
        )
    if forecast is not None and head is not None:
        target = forecast["target_time"]
        latest = forecast["persistence_glucose"]
        if band is not None:
            lo, hi = forecast["predicted_glucose"] + band[0], forecast["predicted_glucose"] + band[1]
            fig.add_trace(go.Scatter(
                x=[target, target], y=[lo, hi], mode="lines", name="80% held-out error band",
                line=dict(color=CYAN, width=8), opacity=0.25,
                hovertemplate="held-out error band<br>%{y:.0f} mg/dL<extra></extra>",
            ))
        fig.add_trace(go.Scatter(
            x=[head, target], y=[latest, forecast["predicted_glucose"]], mode="lines+markers",
            name="2-hour forecast", line=dict(color=CYAN, width=2.5, dash="dot"),
            marker=dict(size=[0, 12], color=CYAN, line=dict(color="#FFFFFF", width=2)),
            hovertemplate="%{x|%H:%M}<br>%{y:.0f} mg/dL forecast<extra></extra>",
        ))
    if clock is not None:
        fig.add_vline(x=clock, line=dict(color=NAVY, width=1, dash="dot"))
        fig.add_annotation(x=clock, y=0, yref="paper", text=" twin clock", showarrow=False,
                           font=dict(color=MUTED, size=11), xanchor="left", yanchor="bottom")
    _threshold(fig, threshold)
    fig = _base(fig, height=420, y_title="Glucose (mg/dL)")
    fig.update_yaxes(range=[40, 360])
    return fig


def forecast_vs_actual(observed: pd.DataFrame, table: pd.DataFrame, threshold: float) -> go.Figure:
    fig = go.Figure()
    if not observed.empty:
        fig.add_trace(go.Scatter(
            x=observed["timestamp"], y=observed["glucose_mg_dl"], mode="lines", name="Observed CGM",
            line=dict(color=INDIGO, width=2), hovertemplate="%{x|%m-%d %H:%M}<br>%{y:.0f} mg/dL observed<extra></extra>",
        ))
    if not table.empty:
        fig.add_trace(go.Scatter(
            x=table["target_time"], y=table["predicted"], mode="markers", name="Forecast (made 2 h earlier)",
            marker=dict(size=8, color=CYAN, line=dict(color="#FFFFFF", width=1.5)),
            customdata=table[["input_cutoff_str", "actual_str"]],
            hovertemplate="target %{x|%m-%d %H:%M}<br>forecast %{y:.0f} mg/dL<br>made from %{customdata[0]}"
                          "<br>actual %{customdata[1]}<extra></extra>",
        ))
    _threshold(fig, threshold)
    return _base(fig, height=400, y_title="Glucose (mg/dL)")


def error_over_time(table: pd.DataFrame) -> go.Figure:
    done = table.dropna(subset=["error"])
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=done["target_time"], y=done["error"], name="Model error (forecast − actual)",
        marker=dict(color=CYAN), hovertemplate="%{x|%m-%d %H:%M}<br>error %{y:+.0f} mg/dL<extra></extra>",
    ))
    fig.add_hline(y=0, line=dict(color="#94A3B8", width=1))
    fig = _base(fig, height=260, y_title="Error (mg/dL)")
    fig.update_layout(bargap=0.15, showlegend=False)
    return fig


def baseline_bars(rows: list[dict[str, Any]], metric: str = "mae") -> go.Figure:
    frame = pd.DataFrame(rows)
    colors = {"model": CYAN, "persistence": INDIGO, "linear_trend": RUST}
    labels = {"model": "Model (HistGB)", "persistence": "Persistence", "linear_trend": "Linear trend"}
    split_names = {"patient_holdout": "Held-out patients", "temporal_check": "Temporal check"}
    fig = go.Figure()
    for method in ("model", "persistence", "linear_trend"):
        sub = frame[frame["method"] == method]
        if sub.empty:
            continue
        fig.add_trace(go.Bar(
            x=[split_names.get(s, s) for s in sub["split"]], y=sub[metric], name=labels[method],
            marker=dict(color=colors[method], cornerradius=4), text=[f"{v:.1f}" for v in sub[metric]],
            textposition="outside", textfont=dict(color=NAVY, size=12),
            customdata=sub[["n_samples", "n_patients"]],
            hovertemplate=f"{labels[method]}<br>{metric.upper()} %{{y:.2f}} mg/dL"
                          "<br>n=%{customdata[0]} windows, %{customdata[1]} patients<extra></extra>",
        ))
    fig = _base(fig, height=340, y_title=f"{metric.upper()} (mg/dL, lower is better)")
    fig.update_layout(barmode="group", bargap=0.3, bargroupgap=0.08)
    return fig


def confusion(cm: dict[str, int], title: str) -> go.Figure:
    z = [[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]]
    fig = go.Figure(go.Heatmap(
        z=z, x=["Predicted: no event", "Predicted: event"], y=["Actual: no event", "Actual: event"],
        colorscale=[[0, "#EEF2FF"], [1, INDIGO]], showscale=False, xgap=2, ygap=2,
        text=[[f"{v:,}" for v in row] for row in z], texttemplate="%{text}",
        textfont=dict(size=15), hovertemplate="%{y}<br>%{x}<br>%{z:,} windows<extra></extra>",
    ))
    fig = _base(fig, height=280)
    fig.update_layout(title=dict(text=title, font=dict(size=13, color=NAVY)), margin=dict(t=40))
    fig.update_yaxes(autorange="reversed", gridcolor="rgba(0,0,0,0)")
    return fig


def horizontal_bars(labels: list[str], values: list[float], *, x_title: str, signed: bool, height: int | None = None,
                    errors: list[float] | None = None) -> go.Figure:
    colors = [CYAN if (v >= 0 or not signed) else INDIGO for v in values]
    fig = go.Figure(go.Bar(
        x=values, y=labels, orientation="h", marker=dict(color=colors, cornerradius=4),
        error_x=dict(type="data", array=errors, color="#94A3B8", thickness=1.2) if errors else None,
        text=[f"{v:+.1f}" if signed else f"{v:.2f}" for v in values], textposition="outside",
        textfont=dict(color=NAVY, size=12), hovertemplate="%{y}<br>%{x:.2f}<extra></extra>",
    ))
    fig = _base(fig, height=height or 60 + 34 * len(labels))
    fig.update_xaxes(title=dict(text=x_title, font=dict(color=MUTED, size=12)), showgrid=True, gridcolor=GRID,
                     zeroline=True, zerolinecolor="#94A3B8")
    fig.update_yaxes(autorange="reversed", showgrid=False)
    # Leave room for the outside value labels so they are never clipped.
    hi = max([0.0, *[v + (e or 0) for v, e in zip(values, errors or [0] * len(values))]])
    lo = min([0.0, *values])
    span = (hi - lo) or 1.0
    fig.update_xaxes(range=[lo - (0.22 * span if lo < 0 else 0), hi + 0.22 * span])
    fig.update_layout(showlegend=False)
    return fig


def observations_chart(frame: pd.DataFrame, threshold: float) -> go.Figure:
    fig = go.Figure(go.Scatter(
        x=frame["timestamp"], y=frame["glucose_mg_dl"], mode="lines", name="Observed CGM",
        line=dict(color=INDIGO, width=1.6), hovertemplate="%{x|%Y-%m-%d %H:%M}<br>%{y:.0f} mg/dL<extra></extra>",
    ))
    _threshold(fig, threshold)
    fig = _base(fig, height=320, y_title="Glucose (mg/dL)")
    fig.update_layout(showlegend=False)
    return fig


def sparkline(frame: pd.DataFrame) -> go.Figure:
    fig = go.Figure(go.Scatter(
        x=frame["timestamp"], y=frame["glucose_mg_dl"], mode="lines", line=dict(color=INDIGO, width=1.6),
        fill="tozeroy", fillcolor="rgba(67,56,202,0.07)", hovertemplate="%{x|%m-%d %H:%M}<br>%{y:.0f} mg/dL<extra></extra>",
    ))
    fig = _base(fig, height=190)
    fig.update_layout(showlegend=False, margin=dict(l=4, r=4, t=8, b=4))
    fig.update_yaxes(range=[40, max(300, float(frame["glucose_mg_dl"].max()) + 10) if not frame.empty else 300])
    return fig


def whatif_chart(original: pd.DataFrame, scenario: pd.DataFrame, cutoff: datetime,
                 orig_pred: float, scen_pred: float, threshold: float, horizon_min: int = 120) -> go.Figure:
    target = cutoff + timedelta(minutes=horizon_min)
    fig = go.Figure()
    fig.add_vrect(x0=cutoff, x1=target, fillcolor="#ECFEFF", opacity=0.6, line_width=0, layer="below",
                  annotation_text="forecast horizon", annotation_position="top left",
                  annotation_font=dict(color="#0E4F5E", size=11))
    fig.add_trace(go.Scatter(x=original["timestamp"], y=original["glucose_mg_dl"], mode="lines+markers",
                             name="Observed window", line=dict(color=INDIGO, width=2), marker=dict(size=6),
                             hovertemplate="%{x|%H:%M}<br>%{y:.0f} mg/dL observed<extra></extra>"))
    fig.add_trace(go.Scatter(x=scenario["timestamp"], y=scenario["glucose_mg_dl"], mode="lines+markers",
                             name="Hypothetical window", line=dict(color=RUST, width=2, dash="dash"),
                             marker=dict(size=6, symbol="diamond"),
                             hovertemplate="%{x|%H:%M}<br>%{y:.0f} mg/dL hypothetical<extra></extra>"))
    fig.add_trace(go.Scatter(x=[target], y=[orig_pred], mode="markers", name="Original forecast",
                             marker=dict(size=13, color=CYAN, line=dict(color="#FFFFFF", width=2)),
                             hovertemplate="original forecast %{y:.0f} mg/dL<extra></extra>"))
    fig.add_trace(go.Scatter(x=[target], y=[scen_pred], mode="markers", name="Hypothetical forecast",
                             marker=dict(size=13, color=RUST, symbol="diamond", line=dict(color="#FFFFFF", width=2)),
                             hovertemplate="hypothetical forecast %{y:.0f} mg/dL<extra></extra>"))
    _threshold(fig, threshold)
    return _base(fig, height=380, y_title="Glucose (mg/dL)")
