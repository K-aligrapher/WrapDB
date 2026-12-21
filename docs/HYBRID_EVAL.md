# Hybrid (mixed CPU/GPU) execution evaluation

A query runs as three phases: **scan** (pushed-down filters), **join** (joins + residual filters) and **tail** (aggregate, sort, limit, projection). Each phase can run on the CPU or the GPU; row-id relations are handed over between devices. *best mix* = fastest of the six mixed assignments, found by brute force; *auto* = what the optimizer chose without being told. Client-side wall-clock ms, median of 3 runs.

**Mixed plans beating the best single device by >10% and >0.5 ms: 14 of 96 (query, state) cases.**

| scale | state | queries | best-mix wins | auto picked hybrid | auto total ms | oracle(single) total | oracle(single+mix) total |
|---|---|---|---|---|---|---|---|
| 0.1 | cold | 24 | 4 | 4 | 124 | 128 | 108 |
| 0.1 | warm | 24 | 2 | 3 | 35 | 39 | 34 |
| 1 | cold | 24 | 7 | 4 | 479 | 678 | 515 |
| 1 | warm | 24 | 1 | 0 | 168 | 138 | 128 |

## Per query

| SF | state | query | CPU | GPU | best mix | plan (scan,join,tail) | mix vs best single | auto | auto chose |
|---|---|---|---|---|---|---|---|---|---|
| 0.1 | warm | q1 | 79.65 | 3.84 | 5.47 | gpu,cpu,gpu | 0.70x | 4.02 | gpu |
| 0.1 | warm | q3 | 31.32 | 4.26 | 1.89 | gpu,gpu,cpu | 2.26x | 3.92 | gpu |
| 0.1 | warm | q5 | 55.93 | 3.32 | 3.39 | gpu,gpu,cpu | 0.98x | 2.71 | hybrid |
| 0.1 | warm | q6 | 31.87 | 0.81 | 0.85 | gpu,gpu,cpu | 0.95x | 0.52 | gpu |
| 0.1 | warm | q10 | 32.01 | 4.36 | 4.37 | gpu,gpu,cpu | 1.00x | 4.74 | hybrid |
| 0.1 | warm | q12 | 48.64 | 3.49 | 1.04 | gpu,gpu,cpu | 3.36x | 1.31 | hybrid |
| 0.1 | warm | q14 | 23.64 | 1.20 | 1.52 | gpu,gpu,cpu | 0.79x | 0.80 | gpu |
| 0.1 | warm | count_star | 3.43 | 0.34 | 1.89 | cpu,gpu,gpu | 0.18x | 0.37 | gpu |
| 0.1 | warm | min_max_date | 18.52 | 0.54 | 1.88 | cpu,cpu,gpu | 0.28x | 0.72 | gpu |
| 0.1 | warm | distinct | 17.58 | 3.01 | 3.32 | cpu,gpu,gpu | 0.91x | 1.97 | gpu |
| 0.1 | warm | having | 19.30 | 2.89 | 3.73 | cpu,gpu,gpu | 0.77x | 2.46 | gpu |
| 0.1 | warm | extract_group | 6.81 | 1.61 | 2.05 | cpu,gpu,gpu | 0.79x | 1.49 | gpu |
| 0.1 | warm | order_alias_limit | 3.46 | 2.22 | 2.11 | cpu,gpu,gpu | 1.05x | 1.63 | gpu |
| 0.1 | warm | join_alias | 0.21 | 2.45 | 0.78 | gpu,cpu,cpu | 0.27x | 0.20 | cpu |
| 0.1 | warm | three_way | 0.15 | 3.41 | 0.70 | gpu,cpu,cpu | 0.21x | 0.23 | cpu |
| 0.1 | warm | multi_key_join | 44.22 | 1.13 | 4.69 | cpu,gpu,gpu | 0.24x | 2.65 | gpu |
| 0.1 | warm | agg_in_arith | 17.54 | 2.03 | 4.06 | cpu,cpu,gpu | 0.50x | 2.19 | gpu |
| 0.1 | warm | like_mid | 0.25 | 0.45 | 0.31 | gpu,cpu,cpu | 0.80x | 0.21 | cpu |
| 0.1 | warm | between_dates | 18.72 | 0.68 | 1.50 | gpu,cpu,gpu | 0.45x | 0.62 | gpu |
| 0.1 | warm | or_and | 23.92 | 0.95 | 1.64 | gpu,cpu,gpu | 0.58x | 0.39 | gpu |
| 0.1 | warm | in_list_int | 12.94 | 0.60 | 0.28 | gpu,cpu,cpu | 2.14x | 0.58 | gpu |
| 0.1 | warm | count_expr | 19.52 | 0.40 | 4.26 | gpu,cpu,gpu | 0.09x | 0.99 | gpu |
| 0.1 | warm | select_star_limit | 0.13 | 1.88 | 0.14 | gpu,gpu,cpu | 0.92x | 0.09 | cpu |
| 0.1 | warm | str_range | 0.38 | 0.78 | 0.45 | gpu,gpu,cpu | 0.85x | 0.35 | cpu |
| 0.1 | cold | q1 | 76.33 | 12.81 | 26.04 | gpu,cpu,gpu | 0.49x | 13.41 | gpu |
| 0.1 | cold | q3 | 31.71 | 16.42 | 7.60 | gpu,gpu,cpu | 2.16x | 8.35 | hybrid |
| 0.1 | cold | q5 | 70.70 | 11.98 | 11.21 | gpu,gpu,cpu | 1.07x | 11.15 | hybrid |
| 0.1 | cold | q6 | 28.96 | 6.61 | 9.28 | gpu,cpu,cpu | 0.71x | 12.42 | gpu |
| 0.1 | cold | q10 | 37.31 | 10.86 | 7.47 | gpu,gpu,cpu | 1.45x | 7.65 | hybrid |
| 0.1 | cold | q12 | 30.33 | 8.79 | 6.55 | gpu,gpu,cpu | 1.34x | 7.11 | gpu |
| 0.1 | cold | q14 | 22.21 | 7.51 | 3.25 | gpu,gpu,cpu | 2.31x | 3.31 | hybrid |
| 0.1 | cold | count_star | 4.02 | 0.52 | 2.48 | cpu,gpu,gpu | 0.21x | 0.85 | gpu |
| 0.1 | cold | min_max_date | 20.84 | 4.86 | 9.24 | cpu,cpu,gpu | 0.53x | 6.64 | gpu |
| 0.1 | cold | distinct | 15.44 | 5.42 | 7.83 | cpu,cpu,gpu | 0.69x | 4.36 | gpu |
| 0.1 | cold | having | 17.38 | 5.47 | 7.58 | cpu,gpu,gpu | 0.72x | 7.16 | gpu |
| 0.1 | cold | extract_group | 6.54 | 2.79 | 3.21 | cpu,cpu,gpu | 0.87x | 2.56 | gpu |
| 0.1 | cold | order_alias_limit | 3.76 | 2.96 | 3.10 | cpu,gpu,gpu | 0.96x | 3.93 | gpu |
| 0.1 | cold | join_alias | 0.29 | 3.73 | 0.61 | cpu,gpu,cpu | 0.48x | 0.70 | cpu |
| 0.1 | cold | three_way | 0.26 | 4.03 | 0.49 | gpu,cpu,cpu | 0.53x | 0.36 | cpu |
| 0.1 | cold | multi_key_join | 51.37 | 7.10 | 10.58 | cpu,gpu,gpu | 0.67x | 7.78 | gpu |
| 0.1 | cold | agg_in_arith | 17.27 | 7.24 | 8.42 | cpu,cpu,gpu | 0.86x | 6.55 | gpu |
| 0.1 | cold | like_mid | 0.28 | 0.47 | 0.39 | cpu,gpu,cpu | 0.72x | 0.33 | cpu |
| 0.1 | cold | between_dates | 19.52 | 3.71 | 4.27 | gpu,cpu,cpu | 0.87x | 6.09 | gpu |
| 0.1 | cold | or_and | 26.76 | 6.71 | 7.59 | gpu,gpu,cpu | 0.88x | 6.87 | gpu |
| 0.1 | cold | in_list_int | 10.64 | 1.68 | 1.20 | gpu,gpu,cpu | 1.40x | 1.45 | gpu |
| 0.1 | cold | count_expr | 23.92 | 2.86 | 6.01 | gpu,cpu,gpu | 0.48x | 4.21 | gpu |
| 0.1 | cold | select_star_limit | 0.08 | 2.01 | 0.27 | gpu,cpu,cpu | 0.30x | 0.17 | cpu |
| 0.1 | cold | str_range | 0.56 | 1.00 | 0.60 | gpu,cpu,gpu | 0.94x | 0.53 | cpu |
| 1 | warm | q1 | 343.40 | 16.69 | 70.39 | gpu,cpu,gpu | 0.24x | 12.47 | gpu |
| 1 | warm | q3 | 138.87 | 19.51 | 21.65 | gpu,gpu,cpu | 0.90x | 21.47 | gpu |
| 1 | warm | q5 | 172.04 | 7.63 | 31.35 | gpu,gpu,cpu | 0.24x | 31.55 | gpu |
| 1 | warm | q6 | 134.93 | 0.94 | 1.66 | gpu,cpu,gpu | 0.56x | 1.18 | gpu |
| 1 | warm | q10 | 176.86 | 5.24 | 44.23 | gpu,gpu,cpu | 0.12x | 14.05 | gpu |
| 1 | warm | q12 | 143.16 | 10.45 | 12.39 | gpu,gpu,cpu | 0.84x | 10.92 | gpu |
| 1 | warm | q14 | 98.01 | 6.58 | 11.20 | gpu,gpu,cpu | 0.59x | 4.37 | gpu |
| 1 | warm | count_star | 25.28 | 0.61 | 16.61 | cpu,cpu,gpu | 0.04x | 0.95 | gpu |
| 1 | warm | min_max_date | 89.30 | 4.42 | 25.32 | cpu,gpu,gpu | 0.17x | 8.57 | gpu |
| 1 | warm | distinct | 82.79 | 7.06 | 21.62 | cpu,gpu,gpu | 0.33x | 4.61 | gpu |
| 1 | warm | having | 143.68 | 6.26 | 28.74 | cpu,cpu,gpu | 0.22x | 6.30 | gpu |
| 1 | warm | extract_group | 32.36 | 2.93 | 7.34 | cpu,cpu,gpu | 0.40x | 2.22 | gpu |
| 1 | warm | order_alias_limit | 21.39 | 32.14 | 11.13 | cpu,cpu,gpu | 1.92x | 5.12 | gpu |
| 1 | warm | join_alias | 0.84 | 2.80 | 1.13 | gpu,cpu,cpu | 0.74x | 0.81 | cpu |
| 1 | warm | three_way | 0.52 | 2.39 | 1.16 | cpu,gpu,cpu | 0.45x | 0.91 | cpu |
| 1 | warm | multi_key_join | 285.22 | 8.22 | 28.23 | cpu,gpu,gpu | 0.29x | 29.41 | gpu |
| 1 | warm | agg_in_arith | 106.53 | 8.19 | 15.92 | gpu,cpu,gpu | 0.51x | 6.14 | gpu |
| 1 | warm | like_mid | 4.97 | 0.79 | 0.79 | gpu,gpu,cpu | 1.00x | 0.47 | gpu |
| 1 | warm | between_dates | 81.94 | 2.80 | 7.89 | gpu,cpu,gpu | 0.36x | 2.85 | gpu |
| 1 | warm | or_and | 96.00 | 4.78 | 11.47 | gpu,gpu,cpu | 0.42x | 0.97 | gpu |
| 1 | warm | in_list_int | 52.67 | 0.60 | 0.55 | gpu,gpu,cpu | 1.08x | 0.76 | gpu |
| 1 | warm | count_expr | 69.50 | 0.95 | 22.00 | gpu,cpu,gpu | 0.04x | 0.96 | gpu |
| 1 | warm | select_star_limit | 0.06 | 1.13 | 0.34 | gpu,cpu,cpu | 0.17x | 0.14 | cpu |
| 1 | warm | str_range | 7.18 | 0.74 | 1.25 | gpu,cpu,gpu | 0.59x | 0.42 | gpu |
| 1 | cold | q1 | 359.63 | 92.61 | 114.81 | cpu,cpu,gpu | 0.81x | 94.27 | gpu |
| 1 | cold | q3 | 170.59 | 70.76 | 41.48 | gpu,gpu,cpu | 1.71x | 44.06 | hybrid |
| 1 | cold | q5 | 190.98 | 79.91 | 54.36 | gpu,gpu,cpu | 1.47x | 31.68 | hybrid |
| 1 | cold | q6 | 121.76 | 52.26 | 18.17 | gpu,gpu,cpu | 2.88x | 20.81 | gpu |
| 1 | cold | q10 | 175.73 | 65.49 | 69.65 | gpu,gpu,cpu | 0.94x | 65.51 | hybrid |
| 1 | cold | q12 | 152.18 | 52.49 | 48.53 | gpu,gpu,cpu | 1.08x | 18.13 | gpu |
| 1 | cold | q14 | 93.74 | 47.48 | 24.87 | gpu,gpu,cpu | 1.91x | 28.47 | hybrid |
| 1 | cold | count_star | 23.35 | 0.81 | 16.36 | cpu,gpu,gpu | 0.05x | 0.88 | gpu |
| 1 | cold | min_max_date | 101.80 | 25.21 | 42.13 | cpu,gpu,gpu | 0.60x | 26.18 | gpu |
| 1 | cold | distinct | 72.75 | 19.04 | 38.28 | cpu,cpu,gpu | 0.50x | 17.96 | gpu |
| 1 | cold | having | 148.88 | 51.18 | 23.63 | cpu,cpu,gpu | 2.17x | 27.54 | gpu |
| 1 | cold | extract_group | 45.41 | 7.89 | 12.13 | cpu,gpu,gpu | 0.65x | 7.95 | gpu |
| 1 | cold | order_alias_limit | 22.98 | 38.81 | 10.51 | gpu,cpu,gpu | 2.19x | 6.20 | gpu |
| 1 | cold | join_alias | 0.71 | 2.81 | 1.33 | gpu,gpu,cpu | 0.53x | 0.94 | cpu |
| 1 | cold | three_way | 0.98 | 3.17 | 1.21 | gpu,gpu,cpu | 0.81x | 0.67 | cpu |
| 1 | cold | multi_key_join | 278.67 | 16.29 | 31.24 | cpu,gpu,gpu | 0.52x | 18.40 | gpu |
| 1 | cold | agg_in_arith | 95.84 | 18.12 | 28.50 | cpu,cpu,gpu | 0.64x | 20.39 | gpu |
| 1 | cold | like_mid | 5.07 | 0.88 | 0.87 | gpu,gpu,cpu | 1.01x | 1.31 | gpu |
| 1 | cold | between_dates | 78.90 | 8.71 | 20.71 | gpu,cpu,cpu | 0.42x | 24.00 | gpu |
| 1 | cold | or_and | 115.55 | 32.36 | 24.76 | gpu,gpu,cpu | 1.31x | 10.86 | gpu |
| 1 | cold | in_list_int | 54.02 | 2.70 | 2.49 | gpu,cpu,cpu | 1.09x | 2.57 | gpu |
| 1 | cold | count_expr | 71.57 | 8.26 | 22.35 | gpu,cpu,gpu | 0.37x | 8.65 | gpu |
| 1 | cold | select_star_limit | 0.07 | 1.47 | 0.43 | gpu,cpu,cpu | 0.17x | 0.08 | cpu |
| 1 | cold | str_range | 8.13 | 1.15 | 1.73 | gpu,cpu,gpu | 0.67x | 1.22 | gpu |
