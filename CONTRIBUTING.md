# Contributing to WarpDB

Thanks for your interest. WarpDB is a from-scratch GPU SQL engine, and contributions of every size are welcome:
bug reports, benchmarks on other GPUs, docs, tests, and engine work.

## Getting set up

Follow **Build from source** in the [README](README.md). You need a CUDA-capable NVIDIA GPU, Windows, Visual Studio
(C++ workload), the CUDA Toolkit and Python 3.10+.

## Before you open a pull request

1. Build and run the native tests: `.\build.ps1 -Test`
2. Run the Python and dashboard tests: `.\.venv\Scripts\python -m pytest tests`
3. If you touched the SQL path (parser, CPU or GPU executor, optimizer, JIT), run the differential test against DuckDB:
   `.\.venv\Scripts\python tests\diff_test.py --sf 0.1 --device gpu` (also `--device cpu` and `--device hybrid`).
4. If you touched memory management, uploads or the chunked path, also run the out-of-core checks:
   `.\.venv\Scripts\python -m pytest tests/test_ooc.py tests/test_ooc_tpch.py` and
   `.\.venv\Scripts\python tests\diff_test.py --sf 1 --device gpu --vram 150`.
5. If you make a performance claim, include the command and the numbers. Benchmark tables live in `docs/`.

## Guidelines

- Keep changes focused: one topic per pull request, with a short description of what and why.
- Correctness comes first. A query must match DuckDB before it is allowed to be fast.
- New SQL features need a differential-test query; new engine behaviour needs a test in `tests/`.
- Report results honestly, including cases where your change is slower or the optimizer picks the wrong device.
- Do not commit build output, virtual environments, generated data, or documents (`.pdf`, `.docx`).

## Good first areas

See [docs/ROADMAP_HYBRID_AND_OSS.md](docs/ROADMAP_HYBRID_AND_OSS.md). Open items in out-of-core execution (partitioned
join for two large tables, upload/compute overlap, a measured SF10 run) are listed in
[docs/OUT_OF_CORE.md](docs/OUT_OF_CORE.md). Other areas: a CPU-only build (no NVIDIA GPU required), Parquet
input, Linux and CI support, NULL handling, subqueries and window functions, and morsel-split hybrid execution.

## Reporting issues

Open a GitHub issue with your GPU and driver, CUDA and Visual Studio versions, the SQL you ran, and the output of
`.device auto` / `EXPLAIN <query>` if placement is involved.
