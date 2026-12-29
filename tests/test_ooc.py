"""Out-of-core (chunked) execution: results must be identical to running the query in one piece.

Each test runs the same SQL twice on the same engine - once whole (`ooc="off"`) and once forced through small row chunks
(`ooc="force"`) - and compares the answers. Chunk execution runs on the CPU and, when present, on the GPU.

Run:  .\\.venv\\Scripts\\python -m pytest tests/test_ooc.py -q
"""
import os
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "python"))

warpdb = pytest.importorskip("warpdb", reason="build the extension first: .\\build.ps1")

N = 30000
CHUNK = 4000  # 8 chunks of the fact table


@pytest.fixture(scope="module")
def db():
    rng = np.random.default_rng(11)
    fact = pd.DataFrame({
        "id": np.arange(N),
        "k": rng.integers(0, 100, N),
        "g": rng.integers(0, 7, N),
        "x": np.round(rng.random(N) * 100, 3),
        "q": rng.integers(1, 50, N),
        "day": pd.to_datetime("2021-01-01") + pd.to_timedelta(rng.integers(0, 500, N), unit="D"),
        "tag": rng.choice(["alpha", "beta", "gamma", "delta", "epsilon"], N),
    })
    dim = pd.DataFrame({
        "k": np.arange(100),
        "region": rng.choice(["north", "south", "east", "west"], 100),
        "w": np.round(rng.random(100) * 10, 2),
    })
    d = warpdb.connect()
    d.set_jit(True, min_rows=0)
    d.load_dataframe("fact", fact)
    d.load_dataframe("dim", dim)
    d.ooc_chunk_rows = CHUNK
    return d


DEVICES = ["cpu"] + (["gpu"] if warpdb.connect().has_gpu else [])


def run(db, sql, device, mode):
    db.ooc = mode
    try:
        return db.sql(sql, device=device)
    finally:
        db.ooc = "auto"


def same_frames(a: pd.DataFrame, b: pd.DataFrame, ordered=True):
    assert list(a.columns) == list(b.columns)
    assert len(a) == len(b)
    if not ordered:
        cols = list(a.columns)
        a = a.sort_values(cols).reset_index(drop=True)
        b = b.sort_values(cols).reset_index(drop=True)
    for c in a.columns:
        if a[c].dtype.kind == "f":
            np.testing.assert_allclose(a[c].to_numpy(), b[c].to_numpy(), rtol=1e-9, atol=1e-9)
        else:
            assert list(a[c]) == list(b[c]), c


def check(db, sql, device, ordered=True, min_chunks=2):
    whole = run(db, sql, device, "off")
    chunked = run(db, sql, device, "force")
    assert chunked.chunks >= min_chunks, "the query was not streamed in chunks"
    assert whole.chunks == 0
    same_frames(whole.to_pandas(), chunked.to_pandas(), ordered)
    return whole, chunked


@pytest.mark.parametrize("device", DEVICES)
def test_group_by_with_every_aggregate(db, device):
    sql = ("select g, tag, count(*) as n, sum(x) as sx, min(x) as lo, max(x) as hi, avg(x) as ax, sum(q) as sq "
           "from fact group by g, tag order by g, tag")
    _, c = check(db, sql, device)
    assert c.chunk_table == "fact" and c.chunk_rows == CHUNK and c.chunks == (N + CHUNK - 1) // CHUNK


@pytest.mark.parametrize("device", DEVICES)
def test_global_aggregates(db, device):
    check(db, "select count(*) as n, sum(x) as s, avg(q) as a, min(day) as d0, max(day) as d1 from fact", device)


@pytest.mark.parametrize("device", DEVICES)
def test_global_aggregate_over_empty_input(db, device):
    # No row passes the filter in any chunk: the answer is the engine's answer for an empty input.
    check(db, "select count(*) as n, sum(x) as s from fact where x > 1000", device)


@pytest.mark.parametrize("device", DEVICES)
def test_filtered_group_by_drops_empty_groups(db, device):
    check(db, "select g, count(*) as n from fact where id >= 25000 and g < 3 group by g order by g", device)


@pytest.mark.parametrize("device", DEVICES)
def test_having_order_by_aggregate_and_limit(db, device):
    sql = ("select tag, sum(x) as sx, count(*) as n from fact group by tag "
           "having count(*) > 100 order by sum(x) desc limit 3")
    check(db, sql, device)


@pytest.mark.parametrize("device", DEVICES)
def test_expressions_over_aggregates(db, device):
    sql = ("select g, sum(x * q) / sum(q) as wavg, sum(x) / count(*) as mean, avg(x) * 2 + 1 as ax2 "
           "from fact group by g order by g")
    check(db, sql, device)


@pytest.mark.parametrize("device", DEVICES)
def test_group_by_expression_and_date_key(db, device):
    check(db, "select extract(year from day) as y, count(*) as n, sum(q) as s from fact group by y order by y", device)
    check(db, "select day, count(*) as n from fact group by day order by day limit 10", device)


@pytest.mark.parametrize("device", DEVICES)
def test_distinct(db, device):
    check(db, "select distinct g, tag from fact order by g, tag", device)


@pytest.mark.parametrize("device", DEVICES)
def test_join_streams_the_larger_table(db, device):
    sql = ("select region, count(*) as n, sum(x * w) as s, avg(q) as a from fact, dim "
           "where fact.k = dim.k and x < 80 group by region order by region")
    _, c = check(db, sql, device)
    assert c.chunk_table == "fact"


@pytest.mark.parametrize("device", DEVICES)
def test_rows_with_order_by_and_limit(db, device):
    check(db, "select id, x, tag from fact where g = 2 order by x desc, id limit 25", device)


@pytest.mark.parametrize("device", DEVICES)
def test_rows_without_order_by(db, device):
    check(db, "select id, x from fact where q = 7 and g = 1", device, ordered=False)


@pytest.mark.parametrize("device", DEVICES)
def test_limit_without_order_by_stops_early(db, device):
    whole = run(db, "select id from fact limit 5", device, "off")
    chunked = run(db, "select id from fact limit 5", device, "force")
    assert chunked.nrows == whole.nrows == 5
    assert chunked.chunks == 1  # the first chunk already holds enough rows


def test_chunks_are_independent_of_chunk_size(db):
    sql = "select g, sum(x) as s, count(*) as n from fact group by g order by g"
    ref = run(db, sql, "cpu", "off").to_pandas()
    for rows in (1, 997, 5000, N - 1, N, N * 3):
        db.ooc_chunk_rows = rows
        try:
            res = run(db, sql, "cpu", "force")
        finally:
            db.ooc_chunk_rows = CHUNK
        same_frames(ref, res.to_pandas())
        assert res.chunks == (N + min(rows, N) - 1) // min(rows, N)


def test_trace_describes_the_streaming(db):
    res = run(db, "select g, count(*) as n from fact group by g", "cpu", "force")
    t = "\n".join(res.trace)
    assert "out-of-core: streaming fact" in t and "chunk 1/8" in t and "merge:" in t


def test_off_mode_never_chunks(db):
    assert run(db, "select count(*) as n from fact", "cpu", "off").chunks == 0
    assert run(db, "select count(*) as n from fact", "cpu", "auto").chunks == 0  # fits: not needed


def test_invalid_mode_is_rejected(db):
    with pytest.raises(ValueError):
        db.ooc = "sometimes"


@pytest.mark.skipif("gpu" not in DEVICES, reason="needs a GPU")
class TestSmallVram:
    """A VRAM budget smaller than the working set turns on streaming by itself."""

    @pytest.fixture(autouse=True)
    def small_budget(self, db):
        default = db.vram_budget_mb
        db.ooc_chunk_rows = 0
        db.vram_budget_mb = 0.2  # the g and x columns need 0.36 MB, so the query cannot fit and chunk rows derive from this
        yield
        db.vram_budget_mb = 0
        db.ooc_chunk_rows = CHUNK
        assert abs(db.vram_budget_mb - default) < 1e-6

    def test_auto_mode_streams_when_the_data_does_not_fit(self, db):
        sql = "select g, sum(x) as s, count(*) as n from fact group by g order by g"
        res = db.sql(sql, device="gpu")
        assert res.chunks > 1
        db.vram_budget_mb = 0
        same_frames(db.sql(sql, device="gpu").to_pandas(), res.to_pandas())

    def test_off_mode_does_not_stream(self, db):
        # The columns are evicted and re-uploaded one by one (slow but correct); nothing is chunked.
        sql = "select g, sum(x) as s from fact group by g order by g"
        db.ooc = "off"
        try:
            res = db.sql(sql, device="gpu")
        finally:
            db.ooc = "auto"
        assert res.chunks == 0
        same_frames(res.to_pandas(), db.sql(sql, device="cpu").to_pandas())

    def test_optimizer_prices_the_chunked_plan(self, db):
        est = db.estimate("select g, sum(x) as s from fact group by g")
        assert est["ooc_chunks"] > 1 and est["gpu_feasible"]
