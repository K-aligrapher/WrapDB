"""Plotly template and figure builders for the dashboard."""
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio

from theme import (CPU_C, DEV_C, FONT_MONO, GPU_C, HYB_C, INK, INK_2, INK_3, OP_COLORS, PAPER, RULE, RULE_STRONG)


def register_template() -> None:
    pio.templates["warpdb"] = go.layout.Template(layout=dict(
        colorway=[GPU_C, CPU_C, HYB_C, OP_COLORS["join"], OP_COLORS["sort"], OP_COLORS["project"]],
        font=dict(family=f"{FONT_MONO}, Consolas, monospace", size=12, color=INK),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(showgrid=False, linecolor=RULE_STRONG, ticks="outside", tickcolor=RULE_STRONG, zeroline=False,
                   title_font=dict(size=11, color=INK_2), tickfont=dict(size=11, color=INK_2)),
        yaxis=dict(gridcolor=RULE, linecolor=RULE_STRONG, zerolinecolor=RULE_STRONG,
                   title_font=dict(size=11, color=INK_2), tickfont=dict(size=11, color=INK_2)),
        legend=dict(orientation="h", y=1.12, x=0, font=dict(size=11), bgcolor="rgba(0,0,0,0)"),
        hoverlabel=dict(font_size=12, font_family=FONT_MONO, bgcolor=PAPER, bordercolor=INK)))
    pio.templates.default = "warpdb"


def timeline_fig(stages: pd.DataFrame) -> go.Figure:
    st_ = stages.copy()
    st_["order"] = st_["op"].map(lambda o: -1 if o == "upload" else 0)  # the PCIe upload happens before the compute
    st_ = st_.sort_values("order", kind="stable")
    fig = go.Figure()
    t = 0.0
    for _, s in st_.iterrows():
        name = f"{s.op} {s.label}".strip()
        fig.add_trace(go.Bar(
            y=[f"{name} ({s.device})"], x=[max(s.ms, 0.001)], base=[t], orientation="h",
            marker_color=OP_COLORS["upload"] if s.op == "upload" else DEV_C.get(s.device, "#888"),
            text=f"{s.ms:.2f} ms", textposition="auto", insidetextanchor="start", name=s.op, showlegend=False,
            textfont=dict(color=PAPER, size=11), outsidetextfont=dict(color=INK, size=11), textangle=0,
            cliponaxis=False, marker_line_width=0,
            hovertemplate=f"{name}<br>{s.ms:.3f} ms<br>rows {s.rows_in:,.0f} → {s.rows_out:,.0f}<extra></extra>"))
        t += max(s.ms, 0.001)
    fig.update_layout(height=60 + 38 * len(st_), margin=dict(l=0, r=10, t=10, b=30), xaxis_title="ms (cumulative)",
                      yaxis=dict(autorange="reversed", gridcolor="rgba(0,0,0,0)"), bargap=0.35)
    return fig
