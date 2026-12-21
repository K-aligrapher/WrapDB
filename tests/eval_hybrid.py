"""Evaluates hybrid (mixed CPU/GPU) execution.

For every (scale factor, query, residency state) it measures forced CPU, forced GPU, all six mixed phase
assignments (scan,join,tail each on cpu|gpu), and the optimizer's own choice (`auto`, which may now pick a hybrid
plan). It reports where a mixed plan beats the best single device and what auto did.

Usage: python tests/eval_hybrid.py [--sf 0.1 1] [--runs 3] [--out docs/HYBRID_EVAL.md]
"""
import argparse
import itertools
import os
import statistics
import sys

import duckdb

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import diff_test as dt  # noqa: E402
from eval_placement import QUERIES, ensure_data, timed  # noqa: E402

MIXES = [m for m in itertools.product(("cpu", "gpu"), repeat=3) if len(set(m)) > 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sf", type=float, nargs="+", default=[0.1, 1])
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--exe", default=os.path.join(dt.ROOT, "build", "release", "warpdb.exe"))
    ap.add_argument("--out", default=os.path.join(dt.ROOT, "docs", "HYBRID_EVAL.md"))
    args = ap.parse_args()

    duck = duckdb.connect()
    duck.execute("INSTALL tpch")
    duck.execute("LOAD tpch")
    rows = []  # dict per (sf, state, query)
    for sf in args.sf:
        ddir = ensure_data(duck, sf)
        w = dt.Warp(args.exe)
        for t in dt.TABLES:
            w.run(f".load {t} {os.path.join(ddir, t + '.csv')}")
        w.run(".device auto")
        w.query("select count(*) from region")  # calibration + GPU warm-up outside the timings
        for state in ("warm", "cold"):
            for name, sql in QUERIES.items():
                s = sql.strip().rstrip(";")
                cold = state == "cold"
                r = {"sf": sf, "state": state, "q": name}
                r["cpu"], _ = timed(w, s, "cpu", cold, args.runs)
                r["gpu"], _ = timed(w, s, "gpu", cold, args.runs)
                best = None
                for m in MIXES:
                    ms, _ = timed(w, s, "hybrid:" + ",".join(m), cold, args.runs)
                    if best is None or ms < best[0]:
                        best = (ms, ",".join(m))
                r["mix"], r["mix_plan"] = best
                r["auto"], r["chose"] = timed(w, s, "auto", cold, args.runs)
                rows.append(r)
                single = min(r["cpu"], r["gpu"])
                print(f"sf{sf:<5g} {state:<4} {name:<18} cpu {r['cpu']:8.2f} gpu {r['gpu']:8.2f} "
                      f"best-mix {r['mix']:8.2f} [{r['mix_plan']}] ({single / r['mix']:.2f}x)  auto {r['auto']:8.2f} ({r['chose']})",
                      flush=True)
        w.close()

    def single(r):
        return min(r["cpu"], r["gpu"])

    wins = [r for r in rows if r["mix"] < 0.9 * single(r) and single(r) - r["mix"] > 0.5]
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf8") as f:
        f.write("# Hybrid (mixed CPU/GPU) execution evaluation\n\n")
        f.write("A query runs as three phases: **scan** (pushed-down filters), **join** (joins + residual filters) and "
                "**tail** (aggregate, sort, limit, projection). Each phase can run on the CPU or the GPU; row-id "
                "relations are handed over between devices. *best mix* = fastest of the six mixed assignments, found by "
                "brute force; *auto* = what the optimizer chose without being told. Client-side wall-clock ms, median of "
                f"{args.runs} runs.\n\n")
        f.write(f"**Mixed plans beating the best single device by >10% and >0.5 ms: {len(wins)} of {len(rows)} "
                f"(query, state) cases.**\n\n")
        f.write("| scale | state | queries | best-mix wins | auto picked hybrid | auto total ms | oracle(single) total | oracle(single+mix) total |\n|---|---|---|---|---|---|---|---|\n")
        for g in sorted({(r["sf"], r["state"]) for r in rows}):
            rs = [r for r in rows if (r["sf"], r["state"]) == g]
            f.write(f"| {g[0]:g} | {g[1]} | {len(rs)} | {sum(r in wins for r in rs)} | {sum(r['chose'] == 'hybrid' for r in rs)} | "
                    f"{sum(r['auto'] for r in rs):.0f} | {sum(single(r) for r in rs):.0f} | "
                    f"{sum(min(single(r), r['mix']) for r in rs):.0f} |\n")
        f.write("\n## Per query\n\n| SF | state | query | CPU | GPU | best mix | plan (scan,join,tail) | mix vs best single | auto | auto chose |\n|---|---|---|---|---|---|---|---|---|---|\n")
        for r in rows:
            f.write(f"| {r['sf']:g} | {r['state']} | {r['q']} | {r['cpu']:.2f} | {r['gpu']:.2f} | {r['mix']:.2f} | {r['mix_plan']} | "
                    f"{single(r) / r['mix']:.2f}x | {r['auto']:.2f} | {r['chose']} |\n")
    print(f"\n{len(wins)}/{len(rows)} cases where a mixed plan beats the best single device; wrote {args.out}")


if __name__ == "__main__":
    main()
