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
warpdb> .vram 40              -- pretend the GPU has 40 MB for columns (this query reads 72 MB)
warpdb> .device gpu
warpdb> EXPLAIN ANALYZE SELECT l_returnflag, sum(l_quantity) FROM lineitem GROUP BY l_returnflag;
execution (gpu):
  out-of-core: streaming lineitem (6001215 rows, 72 MB referenced) in 5 chunks of 1398101 rows on the gpu; 0 MB of other tables stay resident
  chunk 1/5: 1398101 rows -> 3 partial rows (11.83 ms on the gpu, waited 3.17 ms for the copy)
  chunk 2/5: 1398101 rows -> 3 partial rows (5.60 ms on the gpu, waited 0.01 ms for the copy)
  ...
  merge: 15 partial rows -> 3 rows (0.07 ms: 0.01 ms stacking the chunks, 0.05 ms in the final query)
  total: 3 rows in 35.22 ms
```

Other controls: `.ooc auto|off|force`, `.ooc rows N` (fixed chunk size), Python `db.ooc`, `db.ooc_chunk_rows`,
`db.vram_budget_mb`, and the dashboard sidebar (Out-of-core). Results report `res.chunks`, `res.chunk_rows` and
`res.chunk_table`.

## How it works

1. **Plan** (`Engine::plan_ooc`). The table whose referenced columns take the most bytes is the one streamed. Every
   other table must stay resident, so the plan is refused if those columns need more than half of the budget. Chunk
   rows = 40% of the budget left after the resident tables, divided by the streamed table's bytes per row. The rest
   of VRAM is working memory for the chunk's join outputs, hash tables and sort buffers.
2. **Chunk.** `slice_table` copies rows `[begin, end)` of only the referenced columns into a table with the same
   column layout, so the bound query runs on it unchanged. VARCHAR columns keep their whole dictionary, so codes from
   different chunks stay comparable. The next chunk is copied on a worker thread while the current one runs.
3. **Partial query.** Each chunk runs a rewritten query on the ordinary GPU pipeline:
   * aggregate queries return the group keys, one partial per aggregate, and a hidden `count(*)`;
   * plain row queries return the select items plus the ORDER BY expressions, with ORDER BY and LIMIT kept (a
     chunk's own top-k always contains its share of the global top-k).
4. **Merge.** The partial rows of all chunks are stacked into one small table and a final query runs on the CPU
   engine. HAVING, ORDER BY, LIMIT and DISTINCT are applied once, here.
5. **Release.** After each chunk its columns are evicted from the VRAM column cache, so the next chunk has room.

### Why the merge is exact

| Original | Per chunk | Merge |
|---|---|---|
| `sum(x)` | `sum(x)` | `sum` of the partial sums |
| `count(x)`, `count(*)` | `count` | `sum` of the partial counts |
| `min(x)`, `max(x)` | `min`, `max` | `min`, `max` of the partials |
| `avg(x)` | `sum(x)` and `count(x)` | total sum divided by total count |
| expression over aggregates (`sum(a)/sum(b)`) | partials of each aggregate | the same expression over the merged aggregates |
| group key | group key | group key |

Groups that no row reached (a chunk whose filter removed everything) are dropped through the hidden count. A global
aggregate whose input is empty in every chunk keeps the engine's own empty-input answer. Floating-point sums add in a
different order than a one-piece run, so they can differ in the last digits; the tests compare with a 1e-9 relative
tolerance.

## Cost and what the optimizer assumes

The chunked GPU plan is priced as: the same stage work as the one-piece plan, plus the fixed per-stage overhead once
per extra chunk, plus the PCIe upload of the whole streamed table (chunk columns are never cached, so this is paid on
every query), plus the cold columns of the resident tables, plus a CPU aggregate for the merge. It is chosen only if
that beats the CPU estimate. `EXPLAIN` marks such plans as out-of-core.

Large uploads go through `PinnedUploader` (`src/gpu/memory.cuh`): two 8 MiB pinned buffers, filled by the CPU while the
DMA engine sends the other one. Copying straight from pageable memory ran at about 1.6 GB/s on the development laptop;
the staged path reaches about 6 GB/s, which cut the per-chunk time 3x. All cold column uploads use it.

## Results

[docs/BENCHMARKS_OOC.md](BENCHMARKS_OOC.md): TPC-H SF1 with the VRAM budget shrunk from 4.2 GB to 60 MB on an RTX 5050
Laptop GPU. Every answer matches the CPU engine. When the data stops fitting, a query pays for re-uploading the streamed
table: Q6 goes from about 1 ms to 55-70 ms, still about 2.5x faster than the CPU engine and about 5x slower than
DuckDB. Once streaming, the other queries run 2-4x faster than the CPU engine. Q10 gains least (about 1.9x): its
partial results are about 45,000 rows with seven group keys, four of them strings, and merging them on the CPU takes
roughly 65 of its 150 ms. The timings vary by a few tens of percent from run to run on a laptop.

## Honest limits

* **Emulated, not measured at scale.** The development machine has 8 GB of VRAM and 23 GB of RAM, so SF10 does not fit
  in host memory either. The benchmark shrinks the VRAM budget instead of growing the data. The mechanism is the same;
  a real SF10+ run on a larger machine would be a valuable contribution.
* One table is streamed. If the other tables' referenced columns need more than half of the budget, the query is not
  chunked (`device = gpu` reports why; `auto` falls back to the CPU).
* Dimension-table hash tables are rebuilt for every chunk.
* The upload of chunk *k+1* does not overlap the compute of chunk *k*; only the host-side copy and the pinned staging
  overlap. For scan-heavy queries the upload dominates anyway, so the gain would be small.
* Hybrid CPU+GPU execution is not combined with streaming; a streamed query runs entirely on one device.
* Aggregates that do not decompose (`count(distinct ...)`) are not supported by the engine at all yet.
* The merge runs on the CPU. Queries with very many groups produce large partial results.
