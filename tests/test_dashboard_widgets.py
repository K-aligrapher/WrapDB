"""Unit tests for the dashboard's HTML builders (pure functions, no GPU or Streamlit needed).

Run:  .\\.venv\\Scripts\\python -m pytest tests/test_dashboard_widgets.py -q
"""
import os
import sys
import xml.etree.ElementTree as ET

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "python", "dashboard"))
import widgets  # noqa: E402


def _svg(phases, **kw):
    return ET.fromstring(widgets.pipeline_svg(phases, **kw))


def _cls(node, name):
    return [e for e in node.iter() if name in (e.get("class") or "").split()]


def test_pipeline_svg_is_well_formed_with_one_block_per_phase():
    root = _svg("cpu,gpu,gpu")
    assert len(_cls(root, "seg")) == 3


def test_pipeline_places_blocks_on_their_device_lane():
    root = _svg("cpu,gpu,cpu")
    ys = [float(g.find("{*}rect").get("y")) for g in _cls(root, "seg")]
    assert ys[0] == ys[2] < ys[1]  # cpu lane is above the gpu lane


def test_same_device_has_no_pcie_handoff():
    root = _svg("gpu,gpu,gpu")
    assert not _cls(root, "xfer") and "PCIe" not in widgets.pipeline_svg("gpu,gpu,gpu")


def test_device_change_draws_one_pcie_elbow_per_switch():
    assert len(_cls(_svg("cpu,gpu,gpu"), "xfer")) == 1
    assert len(_cls(_svg("cpu,gpu,cpu"), "xfer")) == 2
    assert widgets.pipeline_svg("cpu,gpu,gpu").count("PCIe") == 1


def test_transfer_note_can_be_turned_off():
    out = widgets.pipeline_svg("cpu,gpu,gpu", transfer_note=False)
    assert "PCIe" not in out and "xfer" in out


def test_hero_escapes_the_gpu_name_and_shows_the_dataset():
    out = widgets.hero_html("<b>RTX</b>", True, 1.0)
    assert "<b>RTX</b>" not in out and "&lt;b&gt;RTX" in out and "TPC-H SF1" in out
    assert "none (CPU only)" in widgets.hero_html("x", False, 0.01)


def test_status_line_reflects_the_device():
    assert "wdb-status gpu" in widgets.status_html(True, "RTX 4060")
    assert "wdb-status cpu" in widgets.status_html(False, "")


def test_tables_ledger_hides_tiny_tables_and_groups_digits():
    out = widgets.tables_ledger_html([{"name": "lineitem", "rows": 6001215}, {"name": "region", "rows": 5}])
    assert "6,001,215" in out and "region" not in out


def test_decision_stamp_carries_the_choice_class_and_label():
    out = widgets.decision_html("hybrid", "best mixed plan")
    assert 'class="decision hybrid"' in out and "OPTIMIZER DECISION" in out and ">HYBRID<" in out


def test_ooc_note_is_empty_when_nothing_was_streamed():
    assert widgets.ooc_html(0, 0, "lineitem", 6001215) == ""


def test_ooc_note_draws_one_tick_per_chunk_and_names_the_table():
    root = ET.fromstring(widgets.ooc_html(5, 1_200_000, "lineitem", 6_001_215))
    assert len(root.findall(".//{*}i")) == 5
    text = "".join(root.itertext())
    assert "Streamed in 5 chunks" in text and "6,001,215 rows" in text and "1,200,000 rows at a time" in text


def test_ooc_note_caps_the_strip_and_counts_the_rest():
    root = ET.fromstring(widgets.ooc_html(120, 50_000, "lineitem", 6_000_000))
    assert len(root.findall(".//{*}i")) == 48
    assert "+72" in "".join(root.itertext())


def test_ooc_note_escapes_the_table_name_and_uses_the_singular():
    out = widgets.ooc_html(1, 10, "<b>", 10)
    assert "&lt;b&gt;" in out and "Streamed in 1 chunk." in out
