<div align="center">

# ⚡ WarpDB

### A from-scratch GPU SQL engine in C++/CUDA, with JIT-fused kernels and a cost-based CPU/GPU placement optimizer

![C++](https://img.shields.io/badge/C++-20-00599C?logo=cplusplus&logoColor=white)
![CUDA](https://img.shields.io/badge/CUDA-13.x-76B900?logo=nvidia&logoColor=white)
![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![Platform](https://img.shields.io/badge/Platform-Windows-0078D6?logo=windows&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)
![PRs welcome](https://img.shields.io/badge/PRs-welcome-brightgreen)

<img src="docs/images/q1-hybrid.png" alt="WarpDB dashboard running TPC-H Q1 in hybrid mode: a two-lane CPU/GPU trace with two PCIe hand-offs" width="100%">

*TPC-H Q1 at scale factor 1 in hybrid mode: scan and tail on the GPU, join phase on the CPU, two PCIe hand-offs.*

</div>

---

## ✨ Highlights

- **Everything is hand-written.** No libcudf, no Thrust in the engine path: a look-back scan, warp-ballot compaction,
  radix sort and a lock-free hash table, benchmarked against NVIDIA CUB.
- **Two engines, one SQL front end.** A vectorized multithreaded CPU executor and a CUDA executor run the same plans.
- **JIT pipeline fusion (NVRTC).** Whole `scan → filter → group → aggregate` pipelines compile to one kernel at run
  time, with an on-disk CUBIN cache. **1.61x geomean (up to 3.1x)** over unfused kernels on TPC-H SF1.
- **Cost-based placement.** A calibrated cost model picks CPU, GPU or a **hybrid** plan per query, accounting for the
  PCIe upload of columns that are not already in VRAM. **95% hit rate** against an oracle, 100% at SF1.
- **Hybrid CPU+GPU execution.** Scan, join and tail phases can each run on a different device, handing over row-id
  relations instead of columns.
- **Larger than VRAM.** When a query's columns do not fit on the GPU, the biggest table is streamed through in chunks and
  the partial results are merged exactly (`docs/OUT_OF_CORE.md`). Answers are identical; only the time changes.
- **Verified against DuckDB.** 31 differential queries match under CPU, GPU and every mixed plan at SF0.1 and SF1.
- **A dashboard that explains itself.** Run SQL, see where each phase ran, inspect the optimizer's predicted-vs-actual
  decisions, watch VRAM residency and the JIT cache, and benchmark live against DuckDB.

## 📊 Performance at a glance

TPC-H scale factor 1, warm GPU (columns resident in VRAM), RTX 5050 Laptop GPU (8 GB), geometric mean over the seven
benchmark queries:

| Engine | Geomean | Relative to WarpDB GPU |
|---|---|---|
| **WarpDB GPU** | **7.1 ms** | 1x |
| DuckDB (CPU) | 54 ms | 7.6x slower |
| WarpDB CPU path | 190 ms | 26.7x slower |

Cold runs include the PCIe upload. Full tables and methodology: [docs/BENCHMARKS_TPCH.md](docs/BENCHMARKS_TPCH.md),
[docs/BENCHMARKS_GPU_PRIMS.md](docs/BENCHMARKS_GPU_PRIMS.md), [docs/BENCHMARKS_JIT.md](docs/BENCHMARKS_JIT.md),
[docs/PLACEMENT_EVAL.md](docs/PLACEMENT_EVAL.md), [docs/HYBRID_EVAL.md](docs/HYBRID_EVAL.md). These are laptop-GPU
numbers; results on other hardware will differ, and benchmark contributions are welcome.

## 📸 Dashboard

<table>
  <tr>
    <td width="50%"><img src="docs/images/dashboard-home.png" alt="Dashboard home page"><br><sub><b>Home:</b> scale factor, GPU status, example picker, device selector, SQL editor</sub></td>
    <td width="50%"><img src="docs/images/q1-cpu.png" alt="TPC-H Q1 on the CPU"><br><sub><b>CPU:</b> Q1 forced onto the CPU, 483.0 ms</sub></td>
  </tr>
  <tr>
    <td width="50%"><img src="docs/images/q1-gpu.png" alt="TPC-H Q1 on the GPU"><br><sub><b>GPU:</b> the same query, 31.3 ms (15.4x faster)</sub></td>
    <td width="50%"><img src="docs/images/q1-hybrid.png" alt="TPC-H Q1 in hybrid mode"><br><sub><b>Hybrid:</b> 71.9 ms. Q1 has no join, so the hand-offs only add cost; auto mode keeps it on the GPU</sub></td>
  </tr>
</table>

## 🚀 Quick start

> Windows 10/11 with an **NVIDIA GPU** is required today. A CPU-only build and Linux support are on the
> [roadmap](docs/ROADMAP_HYBRID_AND_OSS.md) and are great places to contribute.

### 1. Install the prerequisites with winget

Open PowerShell and install the toolchain (skip anything you already have):

```powershell
winget install --id Git.Git -e
winget install --id Python.Python.3.10 -e
winget install --id Microsoft.VisualStudio.Community -e      # then add the "Desktop development with C++" workload
winget install --id Nvidia.CUDA -e                           # CUDA Toolkit
```

Notes:

- In the Visual Studio Installer, tick **Desktop development with C++** (this provides the MSVC compiler and the
  Windows SDK that `nvcc` needs).
- The project was developed with Visual Studio 2026, CUDA 13.2 and Python 3.10. Visual Studio 2022 should also work.
- You also need a recent NVIDIA driver. Check it with `nvidia-smi`.
- Restart the terminal after installing so `python` and `nvcc` are on your `PATH`.

### 2. Clone and build

```powershell
git clone https://github.com/K-aligrapher/WrapDB.git
cd WrapDB

python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt

.\build.ps1 -Test            # configure, build and run the native tests
.\build\release\warpdb.exe   # prints GPU info and runs a hello kernel
```

`build.ps1` loads the MSVC environment for you. CMake is pinned to 3.31 through `requirements.txt` (4.4.5
mis-generated Ninja rules in our setup). Use `-Clean` to wipe the build directory.

### 3. Run a query

**From Python**

```python
import sys; sys.path.insert(0, "python")
import warpdb

db = warpdb.connect()                 # CPU + GPU, cost-based placement (device="auto")
db.load_tpch(sf=1)                    # generates CSVs with DuckDB on first use
res = db.sql("select l_returnflag, sum(l_quantity) from lineitem group by l_returnflag")

res.to_pandas()                       # the result as a DataFrame
res.ms, res.device, res.stages        # how long it took and where it ran
print(db.explain("select ..."))       # per-stage CPU/GPU estimate and the decision
```

**From the command line**

```powershell
.\build\release\warpdb.exe
warpdb> .load lineitem data\tpch_sf1\lineitem.csv
warpdb> EXPLAIN SELECT l_returnflag, sum(l_quantity) FROM lineitem GROUP BY l_returnflag;
warpdb> .device gpu
warpdb> SELECT l_returnflag, sum(l_quantity) FROM lineitem GROUP BY l_returnflag;
```

**With the dashboard**

```powershell
.\run_dashboard.ps1           # opens http://localhost:8501
```

### Data larger than VRAM

Nothing to configure: when the columns a query reads exceed the GPU's column budget, WarpDB streams the largest table
through the GPU in chunks and merges the partial results. To see it on a small dataset, shrink the budget:

```python
db = warpdb.connect()
db.load_tpch(sf=1)
db.vram_budget_mb = 40                 # pretend the GPU has 40 MB for columns (the query reads 72 MB)
res = db.sql("select l_returnflag, sum(l_quantity) from lineitem group by l_returnflag", device="gpu")
res.chunks, res.chunk_rows, res.chunk_table   # (5, 1398101, 'lineitem'): streamed, same answer as the one-piece run
```

See [docs/OUT_OF_CORE.md](docs/OUT_OF_CORE.md) for how it works and its limits.

## 🧭 CLI reference

| Command | What it does |
|---|---|
| `.load <table> <file> [delim] [noheader]` | Load a CSV file as a table |
| `.device cpu\|gpu\|auto\|hybrid` | Choose where queries run (`auto` = cost-based placement) |
| `.device hybrid:<scan>,<join>,<tail>` | Force a specific mixed plan, e.g. `hybrid:gpu,gpu,cpu` |
| `EXPLAIN <query>` / `EXPLAIN ANALYZE <query>` | Per-stage CPU/GPU estimates and the decision, without or with running it |
| `.calibrate` | Re-measure this machine and refit the cost model (about 3 s) |
| `.model` | Show the fitted cost model |
| `.decisions` | Audit log of automatic placement decisions (predicted vs actual) |
| `.jit on\|off\|stats` | Control NVRTC pipeline fusion |
| `.gpustats` | VRAM column cache and allocator statistics |
| `.vram <MB>\|default` | Cap the VRAM column budget (emulates a smaller GPU) |
| `.ooc auto\|off\|force` | Out-of-core mode: stream the largest table in chunks when it does not fit (`auto`), never, or always |
| `.ooc rows <N>` | Fix the rows per chunk (0 = derive from the VRAM budget) |
| `.quit` | Exit |

In Python, `db.sql(q, device="hybrid:gpu,cpu,gpu")` forces a placement for one query.

## 🧠 How it works

```
 SQL ─► parser ─► plan ─► placement optimizer ──► CPU executor (vectorized, multithreaded)
                              │                └─► GPU executor (CUDA + NVRTC JIT fusion)
                              └─ calibrated cost model: time = a + b·work per (stage, device),
                                 cardinalities from sampling and NDV sketches, PCIe upload cost
```

- **Hybrid execution.** A query runs as three phases: *scan* (pushed-down filters), *join* (joins and residual
  filters) and *tail* (aggregate, sort, limit, projection). Each phase can use a different device. Phases hand over
  row-id relations (4 bytes per row per table), so a switch costs a small PCIe copy rather than a column upload.
  The optimizer prices all six mixed assignments and picks one only if it beats the best single device by 20% and
  0.5 ms. On TPC-H SF1 a mixed plan beat the best single device on 8 of 48 query/residency cases, by 1.5-2.9x. The
  optimizer finds some of these but not all; [docs/HYBRID_EVAL.md](docs/HYBRID_EVAL.md) lists every case, including
  where it chose wrong.
- **JIT fusion.** NVRTC compiles `filter → compact` and `scan → filter → group keys → hash slot → aggregate update`
  into a single kernel that reads base columns directly. Generated code reuses the same device primitives, is cached
  in memory and on disk (CUBIN), and falls back to interpreted kernels for anything unsupported. One-off compile cost
  is 30-530 ms; loading from the disk cache takes 1-30 ms.
- **GPU primitives.** Single-pass decoupled look-back scan (parity with CUB), fused warp-ballot compaction (parity or
  better, 3-5x faster than flags+scan+scatter), stable onesweep-style radix sort (0.65-0.86x of CUB), lock-free
  open-addressing hash table (7-10x faster than sort-based distinct counting). Sources are in `src/gpu/prims/`.
- **Memory.** A caching GPU allocator and a VRAM column cache keep hot columns resident, so repeat queries skip the
  upload. Cold uploads are staged through double-buffered pinned memory (about 6 GB/s instead of 1.6 GB/s from pageable
  memory on the development laptop).
- **Out-of-core.** If the columns a query reads exceed the VRAM budget, `Engine::plan_ooc` picks the largest table and a
  chunk size, each chunk runs through the normal GPU pipeline as a partial query (aggregates are decomposed, e.g.
  `avg` into `sum` and `count`), and a final CPU query merges the partials exactly. In `auto` placement the optimizer
  prices this chunked plan against the CPU. Try it without a huge dataset: `.vram 75` then run any query.

The full design is in [docs/PRD.md](docs/PRD.md).

## 🗂 Project layout

```
src/
  sql/          SQL parser and AST
  storage/      columnar tables, CSV ingest
  exec/         CPU executor, placement and hybrid execution, calibration, out-of-core chunking (ooc.cpp)
  optimizer/    cost model
  gpu/          CUDA backend, allocator, column cache
    prims/      hand-written scan / compaction / radix sort / hash table
    jit/        NVRTC pipeline fusion
  python/       pybind11 module
  cli/          interactive shell (warpdb.exe)
python/
  warpdb/       Python API (connect, sql, explain, load_tpch)
  dashboard/    Streamlit dashboard
tests/          native tests, Python tests, differential tests vs DuckDB, evaluations
bench/          benchmark programs
docs/           PRD, benchmark and evaluation write-ups, roadmap
```

## ✅ Testing

```powershell
.\build.ps1 -Test                                                     # native C++/CUDA tests
.\.venv\Scripts\python -m pytest tests                                # Python API and headless dashboard tests
.\.venv\Scripts\python tests\diff_test.py --sf 0.1 --device gpu       # 31 queries compared with DuckDB
.\.venv\Scripts\python tests\diff_test.py --sf 1 --device hybrid      # also: cpu, auto, hybrid:gpu,cpu,gpu
.\.venv\Scripts\python tests\eval_placement.py                        # optimizer vs oracle
.\.venv\Scripts\python tests\eval_hybrid.py                           # hybrid plans vs best single device
.\.venv\Scripts\python tests\bench_tpch.py                            # TPC-H benchmark
.\.venv\Scripts\python tests\bench_jit.py                             # JIT on vs off
.\.venv\Scripts\python tests\diff_test.py --sf 1 --device gpu --vram 150   # 31 queries streamed in chunks
.\.venv\Scripts\python tests\bench_ooc.py                             # shrinking VRAM budget sweep
```

Differential tests generate TPC-H data with DuckDB on first run.

## 🧯 Troubleshooting

| Symptom | Fix |
|---|---|
| `nvcc` or `cl.exe` not found | Install the Visual Studio **Desktop development with C++** workload and the CUDA Toolkit, then reopen the terminal. Run builds through `.\build.ps1`, which loads the MSVC environment. |
| CMake or Ninja errors on configure | Use the venv's CMake (pinned to 3.31 in `requirements.txt`) and rerun with `-Clean`. |
| Python module fails to import | Rebuild with `.\build.ps1` using the same Python as `.venv` (the module is built for Python 3.10). |
| `_warpdb...pyd` cannot be replaced during a build | Close any running dashboard, CLI or Python session that has it loaded. |
| GPU path is much slower the first time | The first run uploads columns and compiles kernels. Re-run, or check `.jit stats` and `.gpustats`. |

## ⚠️ Current limitations

No NULLs, inner equi-joins only, DECIMAL stored as DOUBLE, no subqueries or window functions, CSV input only, Windows
and NVIDIA only. One table can be streamed through VRAM, but the other tables a query reads must fit in half of the
budget, and the data must fit in host RAM. Out-of-core has been verified by shrinking the VRAM budget on small data,
not yet on a dataset larger than 8 GB. See the roadmap for the plan.

## 🤝 Contributing

WarpDB is open source and contributions are welcome, from bug reports and benchmark runs on other GPUs to new SQL
features and engine work.

1. Read [CONTRIBUTING.md](CONTRIBUTING.md).
2. Pick something from the [roadmap](docs/ROADMAP_HYBRID_AND_OSS.md): a CPU-only build, Parquet input, Linux and CI
   support, NULL handling, subqueries, window functions, morsel-split hybrid execution.
3. Fork, branch, make your change with tests, and open a pull request.

Found a bug or have an idea? [Open an issue](https://github.com/K-aligrapher/WrapDB/issues) with your GPU, driver and
CUDA versions and the SQL you ran.

## 📚 Documentation

| Document | Contents |
|---|---|
| [docs/PRD.md](docs/PRD.md) | Product requirements and design decisions |
| [docs/ROADMAP_HYBRID_AND_OSS.md](docs/ROADMAP_HYBRID_AND_OSS.md) | Hybrid execution and open-source readiness plan |
| [docs/DASHBOARD_UI.md](docs/DASHBOARD_UI.md) | Dashboard visual system |
| [docs/BENCHMARKS_TPCH.md](docs/BENCHMARKS_TPCH.md) | TPC-H results: CPU, GPU, DuckDB |
| [docs/BENCHMARKS_GPU_PRIMS.md](docs/BENCHMARKS_GPU_PRIMS.md) | Hand-written primitives vs CUB |
| [docs/BENCHMARKS_JIT.md](docs/BENCHMARKS_JIT.md) | JIT fusion speed-ups |
| [docs/OUT_OF_CORE.md](docs/OUT_OF_CORE.md) | Chunked execution for data larger than VRAM: design, controls, limits |
| [docs/BENCHMARKS_OOC.md](docs/BENCHMARKS_OOC.md) | TPC-H with the VRAM budget shrunk from 4.2 GB to 60 MB |
| [docs/PLACEMENT_EVAL.md](docs/PLACEMENT_EVAL.md) | Optimizer vs oracle |
| [docs/HYBRID_EVAL.md](docs/HYBRID_EVAL.md) | Hybrid plans vs single device |

## 📄 License

Released under the [MIT License](LICENSE).

<div align="center"><sub>Built with C++, CUDA and a lot of PCIe traffic</sub></div>
