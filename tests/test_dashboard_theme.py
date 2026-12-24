"""Guards for the dashboard's visual system: the stylesheet, the Python tokens and the HTML must agree.

Run:  .\\.venv\\Scripts\\python -m pytest tests/test_dashboard_theme.py -q
"""
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DASH = os.path.join(ROOT, "python", "dashboard")
sys.path.insert(0, DASH)
import theme  # noqa: E402

CSS = theme.css_text()


def test_css_custom_properties_match_the_python_tokens():
    pairs = {"--paper": theme.PAPER, "--ink": theme.INK, "--gpu": theme.GPU_C, "--cpu": theme.CPU_C,
             "--hybrid": theme.HYB_C, "--good": theme.GOOD, "--bad": theme.BAD, "--rule": theme.RULE}
    for var, value in pairs.items():
        assert re.search(rf"{re.escape(var)}:\s*{re.escape(value)};", CSS, re.I), var


def test_no_gradients_and_no_legacy_neon_palette():
    assert "gradient" not in CSS
    for legacy in ("#76B900", "#4C9AFF", "#B794F6", "#FF6B6B", "148,163,184"):
        assert legacy.lower() not in CSS.lower()


def test_device_colours_are_distinct_and_never_red():
    cols = [theme.GPU_C, theme.CPU_C, theme.HYB_C]
    assert len(set(cols)) == 3
    for c in cols + list(theme.OP_COLORS.values()) + [theme.BAD]:
        r, g, b = (int(c[i:i + 2], 16) for i in (1, 3, 5))
        assert not (r > 1.6 * max(g, b) and r > 180), c


def test_dashboard_sources_have_no_emoji():
    emoji = re.compile("[\U0001F300-\U0001FAFF\u2600-\u27BF]")
    for f in ("app.py", "widgets.py", "charts.py", "style.css"):
        with open(os.path.join(DASH, f), encoding="utf8") as fh:
            assert not emoji.search(fh.read()), f
