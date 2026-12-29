"""Out-of-core benchmark: TPC-H queries on the GPU with a shrinking VRAM budget.

Shrinking the budget emulates a GPU with less memory: once the columns a query reads no longer fit, the largest
table is streamed through the GPU in chunks. For every budget the script reports the chunk count and the median time,
checks the answer against the CPU engine, and compares with the CPU engine and DuckDB.

Usage: python tests/bench_ooc.py [--sf 1] [--runs 5] [--budgets 0,300,150,75,40] [--out docs/BENCHMARKS_OOC.md]
       (budget 0 = the real VRAM budget of this GPU)
"""
import argparse
import os
import statistics
import sys
import time

import duckdb
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "python"))
import warpdb  # noqa: E402
from warpdb import queries  # noqa: E402


def median_ms(fn, runs):
    xs = []
    for _ in range(runs):
        t = time.perf_counter()
        fn()
        xs.append((time.perf_counter() - t) * 1000)
    return statistics.median(xs)


def same(a, b):
    if a.shape != b.shape:
        return False
    for c in a.columns:
        if a[c].dtype.kind == "f":
            if not np.allclose(a[c].to_numpy(), b[c].to_numpy(), rtol=1e-6, atol=1e-6):
                return False
        elif list(a[c]) != list(b[c]):
            return False
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sf", type=float, default=1)
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--budgets", default="0,300,150,75,40", help="comma-separated VRAM budgets in MB (0 = real)")
    ap.add_argument("--out", default=os.path.join(ROOT, "docs", "BENCHMARKS_OOC.md"))
    args = ap.parse_args()
    budgets = [float(b) for b in args.budgets.split(",")]

    db = warpdb.connect()
    if not db.has_gpu:
        sys.exit("this benchmark needs a CUDA GPU")
    warpdb.tpch.load(db, args.sf, generate=True)
    db.set_jit(True, min_rows=0)
    real_mb = db.vram_budget_mb

    duck = duckdb.connect()
    duck.execute("INSTALL tpch")
    duck.execute("LOAD tpch")
    duck.execute(f"CALL dbgen(sf={args.sf})")

    qs = {n: " ".join(q.split()) for n, q in queries.TPCH.items()}
    ref, cpu_ms, duck_ms = {}, {}, {}
    for n, q in qs.items():
        db.ooc = "off"
        r = db.sql(q, device="cpu")
        ref[n] = r.to_pandas()
        cpu_ms[n] = median_ms(lambda: db.sql(q, device="cpu"), args.runs)
        duck_ms[n] = median_ms(lambda: duck.execute(q).fetchall(), args.runs)
        db.ooc = "auto"

    table = {n: {} for n in qs}
    bad = []
    for b in budgets:
        db.vram_budget_mb = b
        label = f"{db.vram_budget_mb:.0f}"
        for n, q in qs.items():
            db.drop_cache()
            db.sql(q, device="gpu")  # warm-up: JIT compiles, resident columns upload
            res = db.sql(q, device="gpu")
            ok = same(res.to_pandas(), ref[n])
            if not ok:
                bad.append((n, label))
            ms = median_ms(lambda: db.sql(q, device="gpu"), args.runs)
            table[n][label] = (ms, res.chunks, ok)
            print(f"{n:<26} budget {label:>6} MB  {res.chunks:>3} chunks  {ms:9.1f} ms  {'ok' if ok else 'MISMATCH'}")
    db.vram_budget_mb = 0

    labels = [f"{(real_mb if b == 0 else b):.0f}" for b in budgets]
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf8") as f:
        f.write(f"# Out-of-core execution - TPC-H SF{args.sf:g}, shrinking VRAM budget\n\n")
        f.write(f"GPU: {db.gpu_name}. Median of {args.runs} warm runs, milliseconds. Each GPU cell is `time (chunks)`; ")
        f.write("`-` means the query fit in VRAM and ran in one piece. The budget column header is the VRAM available for ")
        f.write("resident columns, in MB (the first one is this GPU's real budget); lowering it emulates a smaller GPU. ")
        f.write("The streamed table's columns are re-uploaded on every query, which is the price of not fitting. ")
        f.write("Every answer was checked against the CPU engine.\n\n")
        f.write("| query | " + " | ".join(f"GPU @ {l} MB" for l in labels) + " | WarpDB CPU | DuckDB |\n")
        f.write("|---|" + "---|" * (len(labels) + 2) + "\n")
        for n in qs:
            cells = []
            for l in labels:
                ms, ch, ok = table[n][l]
                cells.append(f"{ms:.1f} ({ch})" if ch else f"{ms:.1f} (-)")
            f.write(f"| {n} | " + " | ".join(cells) + f" | {cpu_ms[n]:.1f} | {duck_ms[n]:.1f} |\n")
        gm = statistics.geometric_mean
        f.write("| **geomean** | " + " | ".join(f"{gm([table[n][l][0] for n in qs]):.1f}" for l in labels) +
                f" | {gm(cpu_ms.values()):.1f} | {gm(duck_ms.values()):.1f} |\n")
        f.write(f"\nAnswers matching the CPU engine: {sum(1 for n in qs for l in labels if table[n][l][2])}/{len(qs) * len(labels)}.\n")
    print(f"wrote {args.out}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
