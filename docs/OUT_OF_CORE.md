# Out-of-core execution

Status: implemented (roadmap item A3). Source: `src/exec/ooc.cpp`.

A GPU engine normally needs every column a query reads to sit in VRAM. WarpDB can now run a query whose columns do
**not** fit: it streams the largest table through the GPU in row chunks, runs the ordinary GPU pipeline on each chunk,
and merges the partial results exactly. The answer is identical to the one-piece run; only the time changes.

## When it happens

| Setting | Behaviour |
|---|---|
| `auto` (default) | Stream only when the columns the query reads exceed the VRAM column budget. In `device = auto` the optimizer also prices the chunked GPU plan against the CPU and picks the cheaper one. |
| `off` | Never stream. |
| `force` | Always stream, on the chosen device (`cpu` works too, which is how the merge logic is tested without a GPU). |

The VRAM column budget is 60% of the free VRAM at start-up. It can be lowered to emulate a smaller GPU.

```text
warpdb> .vram 75              -- pretend the GPU has 75 MB for columns
warpdb> .device gpu
warpdb> EXPLAIN ANALYZE SELECT l_returnflag, sum(l_quantity) FROM lineitem GROUP BY l_returnflag;
execution (gpu):
  out-of-core: streaming lineitem (6001215 rows, 168 MB referenced) in 9 chunks of 1123474 rows on the gpu; ...
  chunk 1/9: 1123474 rows -> 4 partial rows (14.55 ms on the gpu, waited 8.95 ms for the copy)
  ...
  merge: 36 partial rows -> 4 rows (0.16 ms)
```

Other controls: `.ooc auto|off|force`, `.ooc rows N` (fixed chunk size), Python `db.ooc`, `db.ooc_chunk_rows`,
`db.vram_budget_mb`, and the dashboard sidebar (Out-of-core). Results report `res.chunks`, `res.chunk_rows` and
`res.chunk_table`.
