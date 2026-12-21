# WarpDB

A from-scratch GPU SQL engine (C++/CUDA, no libcudf) with JIT-fused pipelines and a
residency-aware CPU/GPU placement optimizer. See [docs/PRD.md](docs/PRD.md).

**Status:** Phase 7 — hybrid CPU+GPU execution, on top of the Python layer, dashboard, and JIT pipeline fusion.

```python
import sys; sys.path.insert(0, "python")
import warpdb
db = warpdb.connect()                 # CPU + GPU, cost-based placement (device="auto")
db.load_tpch(sf=1)                    # generates CSVs with DuckDB on first use
res = db.sql("select l_returnflag, sum(l_quantity) from lineitem group by l_returnflag")
res.to_pandas(), res.ms, res.device, res.stages     # pandas result + how it ran
print(db.explain("select ..."))       # per-stage CPU/GPU cost estimate and the decision
```
`.
un_dashboard.ps1` starts the Streamlit dashboard: run SQL with a stage timeline, inspect the optimizer's per-stage
CPU/GPU estimates and decision log (predicted vs actual), watch VRAM residency / allocator / JIT cache, A/B the JIT, and
run live benchmarks against DuckDB. Tests: `.\.venv\Scripts\python -m pytest tests` (Python API + headless dashboard).

**Hybrid CPU+GPU execution** (Phase 7). A query runs as three phases — *scan* (pushed-down filters), *join* (joins and
residual filters) and *tail* (aggregate, sort, limit, projection) — and each phase can run on a different device. The
phases hand over row-id relations (4 bytes per row per table), so a switch costs a small PCIe copy instead of a column
upload. The optimizer prices all six mixed assignments (including the upload of only the columns the GPU phases need,
plus the hand-off transfers) and picks one only if it beats the best single device by 20% and 0.5 ms.
`.device hybrid` forces the best mixed plan, `.device hybrid:gpu,gpu,cpu` forces a specific one (`db.sql(q, device="hybrid:...")`
in Python); `auto` considers hybrid by default. All 31 differential queries match DuckDB under all six mixed plans at SF0.1 and SF1.
On TPC-H SF1 a mixed plan beat the best single device on 8 of 48 query/residency cases, by 1.5-2.9x
(e.g. q6 cold: GPU 52 ms -> 18 ms; q14 cold: 47 -> 25 ms), mostly by keeping the big scans/joins on the GPU while the small
aggregate/sort tail runs on the CPU, or by uploading fewer columns. The optimizer finds some of these, not all —
see [docs/HYBRID_EVAL.md](docs/HYBRID_EVAL.md) for every case, including where it chose wrong. `python tests/eval_hybrid.py`.
Roadmap for what comes next (CPU-only build, Parquet, Linux/CI, morsel-split execution): [docs/ROADMAP_HYBRID_AND_OSS.md](docs/ROADMAP_HYBRID_AND_OSS.md).

**JIT fusion** (NVRTC): whole pipelines compile to ONE kernel at run time — `filter -> compact`, and
`scan -> filter -> group keys -> hash-table slot -> every aggregate update` — reading base columns directly. The generated
code reuses the same hand-written device primitives (look-back scan, warp-ballot compaction, group table), is cached in
memory and on disk (CUBIN), and falls back to the interpreted kernels for anything unsupported. TPC-H SF1 warm GPU:
**1.61x geomean (up to 3.1x)** over the unfused kernels; 30-530 ms one-off compile, ~1-30 ms when loaded from the disk
cache ([docs/BENCHMARKS_JIT.md](docs/BENCHMARKS_JIT.md)). `.jit on|off|stats` in the CLI; `python tests/bench_jit.py`.

**Phase 4** — cost-based CPU/GPU placement. `.device auto` picks, per query, the device with the lower
predicted cost: a calibrated model `time = a + b * work` per (stage, device), cardinalities from sampling and NDV
sketches, and the PCIe upload cost of every column that is not already resident in VRAM. `EXPLAIN <query>` prints the
per-stage estimate for both devices and the decision without executing; `EXPLAIN ANALYZE` also runs it. The model is
calibrated once per machine (~3 s, cached in `%LOCALAPPDATA%\warpdb\profile.json`) and keeps learning from every query.
Evaluation against an oracle (best of forced CPU / forced GPU) on TPC-H SF0.01 / 0.1 / 1, warm and cold
([docs/PLACEMENT_EVAL.md](docs/PLACEMENT_EVAL.md)): **95% hit rate, 97% on high-stakes decisions, 100% at SF1 with
8-9% mean regret**; a whole workload runs 8.9x faster than always-CPU and 16% faster than always-GPU.
`.\.venv\Scripts\python tests\eval_placement.py`. CLI: `.calibrate`, `.model`, `.decisions`.

**Phase 3** — SQL executes on the GPU. `.device gpu` in the CLI runs the same queries with CUDA kernels
(scan+filter, hash join, hash aggregate, radix sort, top-k) on top of a caching GPU allocator and a VRAM column cache.
All 31 differential queries match DuckDB on the GPU at SF0.1 and SF1. TPC-H SF1 (warm, columns resident in VRAM):
geomean **7.1 ms** on the GPU vs 190 ms on the CPU path (26.7x) vs 54 ms for DuckDB (7.6x) —
see [docs/BENCHMARKS_TPCH.md](docs/BENCHMARKS_TPCH.md). Cold runs include the PCIe upload of the needed columns.
`.\.venv\Scripts\python tests\diff_test.py --sf 1 --device gpu`, `.\.venv\Scripts\python tests\bench_tpch.py`.

**Phase 2** — hand-written GPU primitives done and benchmarked against CUB
([docs/BENCHMARKS_GPU_PRIMS.md](docs/BENCHMARKS_GPU_PRIMS.md)): single-pass decoupled look-back scan (parity with CUB),
fused warp-ballot compaction (parity or better, 3-5x faster than flags+scan+scatter), stable onesweep-style radix sort
(0.65-0.86x of CUB), lock-free open-addressing hash table (7-10x faster than sort-based distinct counting).
Run `.\build\release\warpdb_bench.exe`. Kernels live in `src/gpu/prims/`.

**Phase 1** — CPU engine complete: columnar storage, CSV ingest, SQL parser, vectorized multithreaded
executor (filter / hash join / hash aggregate / sort / top-k), verified against DuckDB on TPC-H.

```powershell
.\build\release\warpdb.exe
warpdb> .load lineitem data\tpch_sf1\lineitem.csv
warpdb> EXPLAIN SELECT l_returnflag, sum(l_quantity) FROM lineitem GROUP BY l_returnflag;
```

Differential tests vs DuckDB (generates TPC-H data on first run, 31 queries):
`.\.venv\Scripts\python tests\diff_test.py --sf 0.1`

Known v1 limits: no NULLs, inner equi-joins only, DECIMAL stored as DOUBLE, no subqueries / window functions.

## Build (native Windows)

Prerequisites: Visual Studio 2022/2026 (C++ workload), Windows SDK, CUDA Toolkit 13.x, Python 3.10+.

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\build.ps1 -Test          # configure + build + run tests
.\build\release\warpdb.exe # prints GPU info and runs the hello kernel
```

Notes: CMake is pinned to 3.31 (4.4.5 mis-generated Ninja rules in our setup). `-Clean` wipes the build dir.
