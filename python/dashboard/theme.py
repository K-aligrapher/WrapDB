"""Design tokens for the WarpDB dashboard: one place for colours so charts, HTML widgets and CSS agree."""
import os

# --- paper and ink
PAPER = "#F1EEE6"  # warm paper background
PAPER_2 = "#E8E4D8"  # sidebar and raised surfaces
PAPER_3 = "#DDD8C9"  # hover and pressed surfaces
INK = "#15181C"  # primary text
INK_2 = "#4A4F57"  # secondary text
INK_3 = "#7C8087"  # tertiary text, axis labels
RULE = "rgba(21,24,28,.16)"  # hairline rule
RULE_STRONG = "rgba(21,24,28,.55)"  # emphasised rule
GOOD = "#2F6B4F"  # positive verdict, muted ink-green
BAD = "#7A2F57"  # misses and errors; plum, so the page never turns red

# --- type
FONT_SANS = "IBM Plex Sans"
FONT_MONO = "IBM Plex Mono"  # numerals, labels, code: figures line up in columns
FONT_SERIF = "Instrument Serif"  # headings
FONTS_URL = ("https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600"
             "&family=IBM+Plex+Sans:wght@400;500;600&family=Instrument+Serif:ital@0;1&display=swap")

# --- device and operator palette (replaced below)
CPU_C = "#6B7076"  # graphite: the CPU is the neutral baseline
GPU_C = "#2437D9"  # cobalt: the GPU is the subject, so it gets the one saturated colour
HYB_C = "#E3A400"  # marigold: hybrid plans and the PCIe hand-off
ACCENT = HYB_C
DEV_C = {"cpu": CPU_C, "gpu": GPU_C, "hybrid": HYB_C}
OP_COLORS = {
    "scan": "#6B7076",
    "join": "#0F7C8A",
    "aggregate": "#2437D9",
    "sort": "#7A5C2E",
    "project": "#A39E91",
    "upload": "#E3A400",
}


HERE = os.path.dirname(os.path.abspath(__file__))


def css_text() -> str:
    """Contents of style.css, the single stylesheet the dashboard injects."""
    with open(os.path.join(HERE, "style.css"), encoding="utf8") as f:
        return f.read()


def inject_css(st) -> None:
    st.markdown(f"<style>@import url('{FONTS_URL}');\n{css_text()}</style>", unsafe_allow_html=True)
