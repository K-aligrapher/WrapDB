"""Out-of-core on real TPC-H data (SF0.1) with the VRAM budget capped below the working set: the optimizer prices the
chunked plan, `auto` runs whatever it picks, and the answers equal the CPU engine's.

Run:  .\\.venv\\Scripts\\python -m pytest tests/test_ooc_tpch.py -q
"""
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "python"))

warpdb = pytest.importorskip("warpdb", reason="build the extension first: .\\build.ps1")
from warpdb import queries  # noqa: E402

pytestmark = pytest.mark.skipif(0.1 not in warpdb.tpch.available_scale_factors(), reason="needs data/tpch_sf0.1")


@pytest.fixture(scope="module")
def db():
    d = warpdb.connect()
    if not d.has_gpu:
        pytest.skip("no GPU")
    warpdb.tpch.load(d, 0.1, generate=False)
    d.set_jit(True, min_rows=0)
    d.ensure_calibrated()
    yield d
    d.vram_budget_mb = 0


def one_line(q):
    return " ".join(q.split())


def frames_equal(a, b):
    assert list(a.columns) == list(b.columns) and len(a) == len(b)
    for c in a.columns:
        if a[c].dtype.kind == "f":
            np.testing.assert_allclose(a[c].to_numpy(), b[c].to_numpy(), rtol=1e-6)
        else:
            assert list(a[c]) == list(b[c]), c


@pytest.mark.parametrize("name", ["Q1 pricing summary", "Q3 shipping priority", "Q5 local supplier volume",
                                  "Q6 forecasting revenue", "Q12 shipping modes", "Q14 promotion effect"])
def test_streamed_tpch_query_matches_the_cpu(db, name):
    q = one_line(queries.TPCH[name])
    db.vram_budget_mb = 0
    ref = db.sql(q, device="cpu").to_pandas()
    db.vram_budget_mb = 8  # lineitem alone needs far more
    try:
        res = db.sql(q, device="gpu")
        assert res.chunks > 1, "expected the query to stream"
        frames_equal(res.to_pandas(), ref)
    finally:
        db.vram_budget_mb = 0


def test_auto_prices_the_chunked_plan_and_stays_correct(db):
    q = one_line(queries.TPCH["Q1 pricing summary"])
    db.vram_budget_mb = 0
    ref = db.sql(q, device="cpu").to_pandas()
    db.vram_budget_mb = 8
    try:
        est = db.estimate(q)
        assert est["ooc_chunks"] > 1 and est["gpu_feasible"] and est["ooc_ms"] > 0
        assert any("out-of-core" in l for l in est["lines"])
        res = db.sql(q, device="auto")
        frames_equal(res.to_pandas(), ref)
        if res.device == "gpu":
            assert res.chunks > 1
    finally:
        db.vram_budget_mb = 0


def test_explain_mentions_streaming(db):
    db.vram_budget_mb = 8
    try:
        text = db.explain(one_line(queries.TPCH["Q6 forecasting revenue"]))
        assert "out-of-core" in text
    finally:
        db.vram_budget_mb = 0
