# WarpDB Roadmap: Hybrid Execution and Open-Source Readiness

Status: **Phase 7 (A1, per-stage hybrid placement) and A3 (larger-than-VRAM execution) are implemented** - see `docs/HYBRID_EVAL.md` and `docs/OUT_OF_CORE.md`. Everything else is still planned.

Implementation note for A1: phases are scan / join(+residual) / tail rather than every individual stage, which keeps hand-offs
to two cut points (a row-id relation per table after the scans, one joined relation after the joins). Single-table aggregates
are never split, because the GPU runs them as one fused scan+aggregate kernel. A1 also fixed a CSV bug found on the way
(a final CRLF line turned float columns into VARCHAR).

## 1. Where we are

- The optimizer (Phase 4) prices every stage (scan, join, aggregate, sort) on both CPU and GPU with a calibrated cost model (`src/optimizer/cost_model.cpp`, `src/exec/placement.cpp`).
- It then picks **one device for the whole query** (`device_used` is `"cpu"` or `"gpu"`). The per-stage numbers are computed but only used to sum two totals.
- Result: no query ever uses both devices. The CPU sits idle during GPU queries, and a table that does not fit in VRAM cannot use the GPU at all.
- Distribution: build needs CUDA + MSVC + CMake on Windows. SQL coverage has gaps (see Track C). Input is CSV only.

## 2. Goals

1. **Hybrid execution:** queries can use CPU and GPU together, with the optimizer deciding how.
2. **Usable by strangers:** installable in minutes, works without an NVIDIA GPU, reads common formats, covers the SQL people actually write.
3. **Trustworthy:** correctness is continuously verified against DuckDB, and performance claims are reproducible.

## 3. Track A: Hybrid execution

### A1. Per-stage placement (build first)

Each stage runs on its cheaper device; data moves between devices only when it pays off.

- Extend the plan so every stage has a `device` field, not just the query.
- Replace "sum all stages per device and compare" with a dynamic program over the stage chain:
  `best[stage][device] = stage_cost(device) + min over prev_device ( best[prev][prev_device] + transfer_cost(prev -> device, rows_out * row_bytes) )`.
- Add a transfer-cost term to the cost model (PCIe bandwidth and latency, calibrated alongside the existing parameters). Columns already resident in VRAM keep their zero upload cost.
- Add device-boundary operators in the executor: `GpuToCpu` (download intermediate result) and `CpuToGpu` (upload). Intermediate results use the existing columnar `Value`/table types so the CPU and GPU executors can hand off.
- Typical wins: big scan+filter+partial aggregate on GPU, then a small final join/sort/top-k on CPU, or the reverse when a small dimension table is filtered on CPU and probed from GPU.
- `EXPLAIN` shows the device per stage and each transfer; the dashboard timeline colours stages by device.
- Keep `.device cpu|gpu|auto` working. Add `hybrid` as a mode (and make `auto` consider it) so the old behaviour is still testable.

**Acceptance:** all 31 differential queries still match DuckDB in hybrid mode. On the placement evaluation set, hybrid regret is no worse than whole-query placement and at least a few queries are strictly faster than min(CPU, GPU). Reported honestly even if only a few queries benefit.

### A2. Data-parallel split (morsel-driven)

Split the rows of the driving table between CPU and GPU, run both at the same time, merge results.

- Partition the scan into row ranges ("morsels"). The GPU takes `p` of the rows, the CPU takes `1 - p`.
- Aggregations merge partial group tables (sum, count, min, max merge directly; avg is sum+count). Filters and top-k merge by concatenation or merging sorted partials. Joins: build side is shared, only the probe side is split.
- Choose `p` from the calibrated throughputs, so both finish at about the same time. Adapt with a work-queue: both devices pull morsels, so a wrong estimate self-corrects.
- Cold-data benefit: the CPU processes its share while the GPU's columns are still uploading over PCIe (overlap).
- Falls back to single-device when the split would not help (small inputs, unsupported operators).

**Acceptance:** results identical to DuckDB, speedup measured vs best single device at SF1 and SF10 cold and warm.

### A3. Larger-than-VRAM execution

- Stream a table through the GPU in chunks with double buffering (copy chunk N+1 while computing chunk N, using CUDA streams).
- Aggregates keep a resident group table and update it per chunk. Joins whose build side fits stay on the GPU; otherwise the optimizer routes that stage to the CPU (A1) or partitions the join.
- Optimizer awareness: the cost model knows VRAM capacity and never plans a GPU stage that cannot fit.

**Acceptance:** SF10 or larger runs on a 4-8 GB laptop GPU without out-of-memory errors.

**Implemented (see `docs/OUT_OF_CORE.md`):** the largest table is streamed in row chunks, each chunk runs the normal GPU
pipeline as a partial query, and the partials merge exactly on the CPU. The cost model prices the chunked plan and the
optimizer will not plan a GPU stage whose columns cannot fit. Verified by shrinking the VRAM budget (all 31 differential
queries match DuckDB at SF1 with a 150 MB budget). Not done yet: a measured SF10 run (needs more host RAM than the
development machine has), overlapping chunk uploads with compute on CUDA streams, joins whose smaller side also exceeds
VRAM (partitioned hash join), and combining streaming with hybrid placement.

### A4. Smarter VRAM residency

- Replace the simple column cache policy with a cost-aware eviction (frequency x upload cost x size).
- Optional pre-warm of columns seen in recent queries (the decision log already records them).

### Dependencies

A1 first (reuses the existing model and executors). A3 benefits from A1. A2 is independent but the largest effort; do it after A1.

## 4. Track B: Distribution and onboarding

| # | Item | Why |
|---|------|-----|
| B1 | **CPU-only build** (`-DWARPDB_CUDA=OFF`, runtime detection of missing GPU/driver, `device="cpu"` forced with a clear message) | Most GitHub visitors have no NVIDIA GPU; this is the biggest adoption blocker |
| B2 | Cross-platform build: Linux + Windows, CMake presets, no PowerShell-only steps | Currently Windows-centric (`build.ps1`, `run_dashboard.ps1`) |
| B3 | Prebuilt wheels (`pip install warpdb`) for CPU, and a CUDA variant | Removes the toolchain requirement |
| B4 | Dockerfile (CPU image and CUDA image) | One-command demo |
| B5 | GitHub Actions: CPU build, unit tests, differential tests at small SF on every push | Contributor confidence |
| B6 | `LICENSE`, `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, issue templates, 5-minute quickstart in README | Standard open-source hygiene |
| B7 | GPU compatibility matrix (compute capabilities tested, minimum driver/CUDA) and graceful error if unsupported | Avoids "it crashes on my GPU" issues |
| B8 | Pin or document dependencies; make the DuckDB dependency optional (only needed for TPC-H data generation and tests) | Smaller install |

## 5. Track C: Usability and SQL coverage

### Data in/out
- **Parquet and Arrow** readers (CSV only today). Projection pushdown so only needed columns are read.
- **pandas / Polars / Arrow zero-copy:** `db.register("t", df)`, `db.sql(...).to_arrow()`.
- Export results to CSV / Parquet.

### SQL features (from the PRD stretch list; ordered by how often users hit them)
1. `HAVING`, `LIMIT/OFFSET`, `ORDER BY` on expressions, `DISTINCT`
2. `COUNT(DISTINCT)`
3. `LEFT JOIN` (and RIGHT/FULL if cheap)
4. `LIKE 'prefix%'` and general `LIKE` on dictionary-encoded strings
5. `IN (list)` and uncorrelated `IN (subquery)`
6. CTEs (`WITH`)
7. Window functions (stretch)

Each feature ships on CPU first, then GPU, with differential tests. Anything unsupported on the GPU falls back to CPU for that stage (A1 makes this natural).

### Errors and fallback
- Clear "unsupported feature X" messages with the line/column.
- Optional automatic fallback to DuckDB for queries WarpDB cannot parse (off by default, opt-in flag), so users are never blocked.

## 6. Track D: Correctness and credibility

- **Differential fuzzer:** random query generator over the supported grammar, compares with DuckDB (float tolerance, order-insensitive unless `ORDER BY`), auto-shrinks failing queries. Run in CI at small scale.
- **Reproducible benchmarks:** a single script that prints hardware, driver, CUDA version, SF, warm/cold, and writes `docs/BENCHMARKS_*.md`. Always state the machine (laptop GPU numbers are not datacenter numbers).
- **"When is the GPU worth it" guide:** crossover points and decision rules taken from `docs/PLACEMENT_EVAL.md`, plain language.
- **Hybrid evaluation:** extend `tests/eval_placement.py` with hybrid and morsel modes, oracle = best of all modes.

## 7. Suggested order and rough effort

| Phase | Contents | Effort | Outcome |
|-------|----------|--------|---------|
| 7 | A1 per-stage hybrid placement + dashboard/EXPLAIN updates | 1-2 weeks | Demo of real hybrid execution |
| 8 | B1, B2, B5, B6 (CPU-only build, Linux, CI, license/docs) | 1-2 weeks | Anyone can build and run it |
| 9 | C: Parquet/Arrow/pandas + SQL features 1-5 | 2-3 weeks | Useful on real data |
| 10 | B3, B4 (wheels, Docker), B7 | 1 week | One-command install |
| 11 | A3 larger-than-VRAM | 2 weeks | Works on laptop GPUs with big data |
| 12 | A2 morsel split | 2-3 weeks | CPU+GPU truly parallel |
| 13 | D fuzzer + public benchmark page, then announce | 1-2 weeks | Credible launch |

Estimates are for one person working part time; adjust to your deadline. If time is short, **Phases 7 and 8 alone** give a hybrid demo plus an installable repo.

## 8. Risks

- **Hybrid may not win much on this hardware.** On a laptop GPU the PCIe transfer can eat the gain; some queries will correctly stay single-device. The evaluation will report this honestly rather than cherry-pick.
- **Transfer-cost calibration** is the weak point of A1: a bad PCIe estimate causes bad splits. Mitigation: calibrate it with the existing online learner and log predicted vs actual transfer time.
- **Result merging** in A2 is easy for sum/count/min/max but needs care for avg, distinct counts and top-k.
- **Cross-platform CUDA builds** (wheels, CI with GPUs) are fiddly; CI will test CPU-only, GPU tests stay manual.
- **Scope creep:** SQL features are a bottomless pit. Stop at the list in Track C.

## 9. Decisions needed from you

1. Which phases to include (all, or just 7 + 8)?
2. Target platforms: Windows only, or Windows + Linux?
3. License (MIT or Apache-2.0 suggested).
4. Is the CPU-only build in scope (recommended)?
5. Parquet/pandas support: yes or leave for later?
6. Deadline, if any, that sets the cut line.

## 10. What I will NOT do without being asked

- Run any git write operation (you commit and push yourself per milestone).
- Change existing benchmark results or docs claims; new numbers go into new sections.
