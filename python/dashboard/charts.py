"""Plotly template and figure builders for the dashboard."""
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio

from theme import ACCENT, CPU_C, DEV_C, GPU_C, HYB_C, OP_COLORS


def register_template() -> None:
    pio.templates["warpdb"] = go.layout.Template(layout=dict(
        colorway=[CPU_C, GPU_C, ACCENT, HYB_C, "#FF6B6B", "#2DD4BF"],
        font=dict(family="Inter, Segoe UI, system-ui, sans-serif", size=13),
        xaxis=dict(gridcolor="rgba(148,163,184,.14)", zerolinecolor="rgba(148,163,184,.25)"),
        yaxis=dict(gridcolor="rgba(148,163,184,.14)", zerolinecolor="rgba(148,163,184,.25)"),
        legend=dict(orientation="h", y=1.12, x=0), hoverlabel=dict(font_size=12)))
    pio.templates.default = "warpdb"
