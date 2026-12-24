# PR #3619 Evidence Bundle (`62a3710b7` vs `156a9ec66`)

Raw quality outputs, per-conversation paired breakdown (including the 7 precision-crossover conversations), and raw ABBA timing arms + engine logs with analytical peer-balance rates for https://github.com/jesdga95/basalt/pull/3619.

## Reference & Revisions
- **BF16 Reference:** `ref_qwen4_35b_assistant.safetensors`
- **BF16 Reference SHA256:** `6ad492ae43420865c5fa0fb73b1fab16a71a2c285f7ed9028a2293cf3dee3957`
- **Baseline:** `62a3710b7`
- **Candidate:** `156a9ec66` *(Note: `cand_156a9ec66.json` and the `B1`/`B2` timing JSONs record `engine_info.commit=8caae0d915-dirty` because they were executed on the exact working tree immediately before committing `156a9ec66`; the analytical balancer code is unchanged through `8b4ef9868` and `7d5e31152`.)*
- **Hardware:** RTX 5090 (600 W, `sm_120`, main) + RTX 4090 (450 W, `sm_89`, peer), CUDA driver 13.3 / toolkit 13.2.51.

## Paired 417-Conversation Quality Suite (`B=2000` conversation bootstrap)

| Slice | Convs | Rows | Metric | Baseline (`62a3710b7`) | Candidate (`156a9ec66`) | Paired Diff (`cand - base`) |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| All assistant | 417 | 205459 | KLD | 0.071879 ± 0.003808 | 0.071594 ± 0.003802 | `-0.000285 ± 0.000254` |
| All assistant | 417 | 205459 | Top-1 (%) | 93.625 ± 0.250 | 93.642 ± 0.256 | `+0.017 ± 0.034 pp` |
| All assistant | 417 | 205459 | ln(PPL ratio) | 0.046080 ± 0.002591 | 0.046507 ± 0.002631 | `+0.000427 ± 0.000413` |
| All assistant | 417 | 205459 | PPL ratio | 1.047158 ± 0.002713 | 1.047606 ± 0.002756 | `+0.000448 ± 0.000433` |
| Crossover (`prefix >= 1024`) | 7 | 4011 | KLD | 0.059969 ± 0.002451 | 0.056612 ± 0.003455 | `-0.003357 ± 0.001949` |
| Crossover (`prefix >= 1024`) | 7 | 4011 | Top-1 (%) | 94.191 ± 0.315 | 94.216 ± 0.246 | `+0.025 ± 0.410 pp` |
| Crossover (`prefix >= 1024`) | 7 | 4011 | ln(PPL ratio) | 0.037014 ± 0.007089 | 0.038014 ± 0.007078 | `+0.001000 ± 0.005038` |
| Crossover (`prefix >= 1024`) | 7 | 4011 | PPL ratio | 1.037708 ± 0.007362 | 1.038746 ± 0.007357 | `+0.001038 ± 0.005241` |

## The 7 Precision-Crossover Conversations (`prefill_prefix_tokens >= 1024`)

Full 417-conversation breakdown is in `quality/per_conversation_417.csv`.

| `conv_id` | Total tokens | Prefill prefix | Scored rows | Base KLD | Cand KLD | dKLD | Base Top-1 (%) | Cand Top-1 (%) | dTop-1 (pp) | Base PPL ratio | Cand PPL ratio | dPPL ratio |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 410 | 8507 | 8095 | 411 | 0.05504 | 0.04197 | -0.01307 | 93.67 | 94.40 | +0.73 | 1.05450 | 1.02555 | -0.02894 |
| 411 | 13279 | 12678 | 600 | 0.06364 | 0.06266 | -0.00098 | 92.83 | 95.17 | +2.33 | 1.02497 | 1.02826 | +0.00330 |
| 412 | 16860 | 16259 | 600 | 0.05102 | 0.04330 | -0.00772 | 94.00 | 94.00 | +0.00 | 1.03002 | 1.03484 | +0.00481 |
| 413 | 21038 | 20437 | 600 | 0.06673 | 0.05801 | -0.00871 | 94.50 | 94.33 | -0.17 | 1.07270 | 1.05970 | -0.01300 |
| 414 | 24969 | 24368 | 600 | 0.06559 | 0.06777 | +0.00218 | 94.17 | 93.33 | -0.83 | 1.01501 | 1.01941 | +0.00439 |
| 415 | 28773 | 28172 | 600 | 0.06469 | 0.06534 | +0.00065 | 94.17 | 93.50 | -0.67 | 1.05114 | 1.07584 | +0.02470 |
| 416 | 32128 | 31527 | 600 | 0.05153 | 0.05262 | +0.00109 | 95.83 | 94.83 | -1.00 | 1.02214 | 1.02471 | +0.00258 |

## Raw ABBA Timing Arms & Analytical Peer Splits

### Qwen4-35B-A3B NVFP4 (50/50 placement, `--expert-cache 5120`, swaps off)
- `basalt prefill: peer balance (links 27.9/26.3 GB/s; peer mmq 6.5 us + 0.19 us/row; main fp4 2.0 us + 0.01 us/row; main mmq 2.5 us + 0.05 us/row)`
- `basalt prefill: peer GPU 1 computes balanced experts' rows of routed chunks up to 6143 tokens (launch_rows 1024), with compact group buffers; 6270 MiB left free on it`

| Test | A1 (`62a3710b7`) | B1 (`156a9ec66`) | B2 (`156a9ec66`) | A2 (`62a3710b7`) | A mean | B mean | Delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pp512` | 5342.7 | 5390.6 | 5407.8 | 5291.1 | 5316.9 | 5399.2 | +1.55% |
| `pp768` | 4709.2 | 8435.3 | 8348.2 | 4724.0 | 4716.6 | 8391.8 | +77.92% |
| `pp1024` | 5844.8 | 10458.5 | 10458.5 | 5870.3 | 5857.5 | 10458.5 | +78.55% |
| `pp2048` | 8631.8 | 13317.0 | 13256.6 | 8850.9 | 8741.3 | 13286.8 | +52.00% |
| `pp4096` | 14930.4 | 17348.8 | 17348.8 | 15010.4 | 14970.4 | 17348.8 | +15.89% |
| `pp5120` | 17920.9 | 19419.2 | 19214.1 | 17872.7 | 17896.8 | 19316.7 | +7.93% |
| `pp6144` | 15843.3 | 16424.4 | 16235.5 | 16293.7 | 16068.5 | 16330.0 | +1.63% |

### Qwen3.8-FN NVFP4-DQ6_K (swaps off, 256K)
- `basalt prefill: peer balance (links 27.9/26.3 GB/s; peer mmq 8.5 us + 0.29 us/row; main fp4 2.5 us + 0.02 us/row; main mmq 3.0 us + 0.07 us/row)`
- `basalt prefill: peer GPU 1 computes balanced experts' rows of routed chunks up to 6143 tokens (launch_rows 1024), with compact group buffers; 594 MiB left free on it`

| Test | A1 (`62a3710b7`) | B1 (`156a9ec66`) | B2 (`156a9ec66`) | A2 (`62a3710b7`) | A mean | B mean | Delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pp512` | 1253.7 | 1259.2 | 1257.0 | 1251.0 | 1252.3 | 1258.1 | +0.46% |
| `pp768` | 1327.4 | 2112.6 | 2109.7 | 1329.5 | 1328.4 | 2111.2 | +58.92% |
| `pp1024` | 1618.5 | 2623.3 | 2623.3 | 1617.3 | 1617.9 | 2623.3 | +62.15% |
| `pp2048` | 2376.3 | 3646.7 | 3643.1 | 2376.3 | 2376.3 | 3644.9 | +53.38% |
| `pp4096` | 3746.6 | 5067.8 | 5049.5 | 3746.6 | 3746.6 | 5058.6 | +35.02% |
| `pp5120` | 4218.6 | 5510.2 | 5439.1 | 4235.6 | 4227.1 | 5474.6 | +29.51% |
| `pp6144` | 3425.4 | 3430.1 | 3430.1 | 3431.1 | 3428.3 | 3430.1 | +0.05% |
| `tg struct` | 335.2 | 336.1 | 335.8 | 335.2 | 335.2 | 335.9 | +0.21% |

### Qwen3.8-FN NVFP4-DQ6_K (262K, swaps on — includes `pp16384` and `pp65536`)
- `basalt prefill: peer balance (links 27.9/26.3 GB/s; peer mmq 8.5 us + 0.29 us/row; main fp4 2.5 us + 0.02 us/row; main mmq 3.0 us + 0.07 us/row)`
- `basalt prefill: peer GPU 1 computes balanced experts' rows of routed chunks up to 6143 tokens (launch_rows 1024), with compact group buffers; 588 MiB left free on it`

| Test | A1 (`62a3710b7`) | B1 (`156a9ec66`) | B2 (`156a9ec66`) | A2 (`62a3710b7`) | A mean | B mean | Delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pp4096` | 2825.8 | 3757.7 | 3776.0 | 2816.8 | 2821.3 | 3766.9 | +33.51% |
| `pp8192` | 4411.4 | 4413.7 | 4409.1 | 4412.6 | 4412.0 | 4411.4 | -0.01% |
| `pp16384` | 7818.1 | 7823.6 | 7823.6 | 7831.0 | 7824.5 | 7823.6 | -0.01% |
| `pp65536` | 10457.9 | 10449.7 | 10452.2 | 10453.0 | 10455.5 | 10451.0 | -0.04% |
| `tg struct` | 674.9 | 672.5 | 671.8 | 672.8 | 673.9 | 672.2 | -0.25% |

