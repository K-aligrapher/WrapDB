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
