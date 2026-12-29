"""HTML builders for the dashboard. Pure functions (no Streamlit) so they can be unit-tested."""
import html


def device_chip(dev: str) -> str:
    return f'<span class="chip {dev}">{dev.upper()}</span>'


def hero_html(gpu_name: str, has_gpu: bool, sf: float) -> str:
    """Editorial masthead: kicker, wordmark, standfirst, and a small spec sheet on the right."""
    gpu = html.escape(gpu_name) if has_gpu else "none (CPU only)"
    return (
        '<header class="wdb-hero"><div>'
        '<div class="wdb-kicker">GPU SQL engine &middot; hand-written CUDA kernels</div>'
        "<h1>WarpDB</h1>"
        '<p class="wdb-sub">NVRTC pipeline fusion, a calibrated cost model, and per-phase CPU/GPU placement. '
        "Every query shows where it ran and why.</p></div>"
        '<dl class="wdb-meta">'
        f"<dt>Device</dt><dd>{gpu}</dd>"
        f"<dt>Dataset</dt><dd>TPC-H SF{sf:g}</dd>"
        "<dt>Placement</dt><dd>cost-based</dd></dl></header>"
    )


def status_html(has_gpu: bool, gpu_name: str) -> str:
    """Sidebar device status: a square marker and two lines of mono type, instead of a green alert box."""
    if has_gpu:
        return (f'<div class="wdb-status gpu"><span class="mark"></span><div><b>GPU online</b>'
                f"<small>{html.escape(gpu_name)}</small></div></div>")
    return '<div class="wdb-status cpu"><span class="mark"></span><div><b>CPU only</b><small>no CUDA device found</small></div></div>'


def tables_ledger_html(tables: list) -> str:
    """Loaded tables as a right-aligned ledger (name ..... row count); tiny tables are left out."""
    rows = "".join(f"<li><span>{html.escape(str(t['name']))}</span><b>{t['rows']:,}</b></li>"
                   for t in tables if t["rows"] > 1000)
    return f'<ul class="wdb-ledger">{rows}</ul>'


_PHASES = ("Scan", "Join", "Tail")
_LANE_Y = {"cpu": 14, "gpu": 76}
_GUTTER, _SEG_W, _GAP, _LANE_H = 52, 190, 34, 34


def _connector(x1: float, y1: float, x2: float, y2: float, note: bool) -> str:
    """Link between two phases: a straight line on the same lane, an elbow across lanes."""
    if y1 == y2:
        return f'<line class="link" x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}"/>'
    mx = (x1 + x2) / 2
    path = f'<path class="link xfer" d="M{x1} {y1} H{mx} V{y2} H{x2}"/>'
    label = f'<text class="xfer-label" x="{mx}" y="{(y1 + y2) / 2 + 3}">PCIe</text>' if note else ""
    return path + label


def pipeline_svg(phase_devices: str, transfer_note: bool = True) -> str:
    """Two-lane trace of scan -> join -> tail: CPU on the upper lane, GPU on the lower one."""
    devs = [d if d in _LANE_Y else "cpu" for d in phase_devices.split(",")]
    width = _GUTTER + len(devs) * _SEG_W + (len(devs) - 1) * _GAP + 8
    out = [f'<div class="wdb-pipe"><svg viewBox="0 0 {width} 124" role="img" '
           f'aria-label="Execution phases: {html.escape(", ".join(f"{n} on {d.upper()}" for n, d in zip(_PHASES, devs)))}">']
    for lane, y in _LANE_Y.items():
        mid = y + _LANE_H / 2
        out.append(f'<text class="lane-label" x="0" y="{mid + 4}">{lane.upper()}</text>'
                   f'<line class="lane-guide" x1="{_GUTTER}" x2="{width}" y1="{mid}" y2="{mid}"/>')
    for i, (name, d) in enumerate(zip(_PHASES, devs)):
        x, y = _GUTTER + i * (_SEG_W + _GAP), _LANE_Y[d]
        if i:
            out.append(_connector(x - _GAP, _LANE_Y[devs[i - 1]] + _LANE_H / 2, x, y + _LANE_H / 2, transfer_note))
        out.append(f'<g class="seg {d}" style="animation-delay:{i * 120}ms">'
                   f'<rect x="{x}" y="{y}" width="{_SEG_W}" height="{_LANE_H}"/>'
                   f'<text x="{x + 12}" y="{y + _LANE_H / 2 + 4}">{name.upper()}</text></g>')
    out.append("</svg></div>")
    return "".join(out)


def decision_html(choice: str, sub: str) -> str:
    """The optimizer's verdict, set like a rubber stamp."""
    return (f'<div class="decision {html.escape(choice)}"><div class="sub">OPTIMIZER DECISION</div>'
            f'<div class="big">{html.escape(choice.upper())}</div><div class="sub">{html.escape(sub)}</div></div>')


def ooc_html(chunks: int, chunk_rows: int, table: str, table_rows: int) -> str:
    """Out-of-core note: one tick per chunk of the streamed table, so the row ranges read like a strip of film."""
    if chunks <= 0:
        return ""
    shown = min(chunks, 48)
    ticks = "".join('<i style="animation-delay:%dms"></i>' % (i * 25) for i in range(shown))
    more = f"<em>+{chunks - shown}</em>" if chunks > shown else ""
    return (f'<div class="wdb-ooc"><div class="strip">{ticks}{more}</div>'
            f"<p><b>Streamed in {chunks} chunk{'s' if chunks != 1 else ''}.</b> The columns this query reads from <code>{html.escape(table)}</code> "
            f"({table_rows:,} rows) did not fit in VRAM, so it went through the GPU {chunk_rows:,} rows at a time "
            f"and the partial results were merged exactly.</p></div>")
