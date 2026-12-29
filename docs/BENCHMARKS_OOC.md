# Out-of-core execution - TPC-H SF1, shrinking VRAM budget

GPU: NVIDIA GeForce RTX 5050 Laptop GPU. Median of 5 warm runs, milliseconds. Each GPU cell is `time (chunks)`; `-` means the query fit in VRAM and ran in one piece. The budget column header is the VRAM available for resident columns, in MB (the first one is this GPU's real budget); lowering it emulates a smaller GPU. The streamed table's columns are re-uploaded on every query, which is the price of not fitting. Every answer was checked against the CPU engine.

| query | GPU @ 4242 MB | GPU @ 300 MB | GPU @ 150 MB | GPU @ 75 MB | GPU @ 60 MB | WarpDB CPU | DuckDB |
|---|---|---|---|---|---|---|---|
| Q1 pricing summary | 11.2 (-) | 11.5 (-) | 97.1 (5) | 123.1 (9) | 201.2 (11) | 381.9 | 52.6 |
| Q3 shipping priority | 6.4 (-) | 6.7 (-) | 59.8 (3) | 83.8 (7) | 82.5 (10) | 173.8 | 66.1 |
| Q5 local supplier volume | 8.2 (-) | 8.6 (-) | 60.6 (3) | 92.0 (7) | 71.1 (9) | 217.1 | 51.5 |
| Q6 forecasting revenue | 1.3 (-) | 0.6 (-) | 59.9 (3) | 68.2 (6) | 57.5 (7) | 156.6 | 12.5 |
| Q10 returned items | 6.9 (-) | 6.0 (-) | 130.3 (3) | 147.4 (7) | 139.2 (9) | 243.1 | 200.8 |
| Q12 shipping modes | 4.8 (-) | 3.7 (-) | 3.8 (-) | 79.3 (5) | 58.6 (6) | 208.2 | 60.5 |
| Q14 promotion effect | 1.2 (-) | 1.4 (-) | 1.5 (-) | 56.5 (5) | 55.3 (6) | 141.9 | 40.0 |
| **geomean** | 4.4 | 3.9 | 28.5 | 88.6 | 84.4 | 206.9 | 52.4 |

Answers matching the CPU engine: 35/35.
