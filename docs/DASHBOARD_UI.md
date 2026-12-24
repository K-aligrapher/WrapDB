# Dashboard visual system

The Streamlit dashboard (`python/dashboard/`) is styled as a lab instrument rather than a SaaS dashboard.

| File | Role |
|---|---|
| `theme.py` | Colour and font tokens, `inject_css()` |
| `style.css` | The only stylesheet; every colour is a `:root` custom property |
| `widgets.py` | Pure HTML/SVG builders (masthead, two-lane pipeline, decision stamp, status line, ledger) |
| `charts.py` | Plotly template and the stage-timeline figure |
| `.streamlit/config.toml` | Light base theme (tracked in git) |

## Palette

Warm paper `#F1EEE6`, ink `#15181C`. The GPU is the only saturated colour (cobalt `#2437D9`), the CPU is neutral graphite,
and hybrid plans and PCIe hand-offs are marigold `#E3A400`. Errors are plum, never red.

## Type

Instrument Serif for headings, IBM Plex Sans for prose, IBM Plex Mono for every number and label (tabular figures).

## The pipeline trace

`widgets.pipeline_svg("cpu,gpu,gpu")` draws scan, join and tail on a CPU lane and a GPU lane. A change of device is a
marigold elbow labelled PCIe. Blocks draw in once per render and honour `prefers-reduced-motion`.

## Changing it

Edit a custom property in `style.css` (and its twin in `theme.py`); `tests/test_dashboard_theme.py` fails if they drift.
