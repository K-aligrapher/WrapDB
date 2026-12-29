# Out-of-core execution - TPC-H SF1, shrinking VRAM budget

GPU: NVIDIA GeForce RTX 5050 Laptop GPU. Median of 5 warm runs, milliseconds. Each GPU cell is `time (chunks)`; `-` means the query fit in VRAM and ran in one piece. The budget column header is the VRAM available for resident columns, in MB (the first one is this GPU's real budget); lowering it emulates a smaller GPU. The streamed table's columns are re-uploaded on every query, which is the price of not fitting. Every answer was checked against the CPU engine.

| query | GPU @ 4242 MB | GPU @ 300 MB | GPU @ 150 MB | GPU @ 75 MB | GPU @ 60 MB | WarpDB CPU | DuckDB |
|---|---|---|---|---|---|---|---|
| Q1 pricing summary | 15.3 (-) | 13.4 (-) | 88.6 (5) | 94.8 (9) | 111.4 (11) | 334.8 | 55.5 |
| Q3 shipping priority | 18.0 (-) | 10.4 (-) | 52.2 (3) | 67.1 (7) | 71.5 (10) | 168.2 | 61.4 |
| Q5 local supplier volume | 29.3 (-) | 6.9 (-) | 57.7 (3) | 66.3 (7) | 92.8 (9) | 192.8 | 47.9 |
| Q6 forecasting revenue | 1.3 (-) | 1.3 (-) | 55.9 (3) | 58.6 (6) | 61.4 (7) | 145.6 | 11.9 |
| Q10 returned items | 7.4 (-) | 4.9 (-) | 178.6 (3) | 191.2 (7) | 240.5 (9) | 198.9 | 140.9 |
| Q12 shipping modes | 9.9 (-) | 3.2 (-) | 4.8 (-) | 79.9 (5) | 79.6 (6) | 183.1 | 49.8 |
| Q14 promotion effect | 4.3 (-) | 0.9 (-) | 1.2 (-) | 51.7 (5) | 62.3 (6) | 107.8 | 30.7 |
| **geomean** | 8.5 | 4.1 | 28.6 | 79.2 | 91.6 | 180.3 | 45.7 |

Answers matching the CPU engine: 35/35.
