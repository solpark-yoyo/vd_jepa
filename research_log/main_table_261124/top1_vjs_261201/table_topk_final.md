| row | VideoPhy SA↑ | VideoPhy PC↑ | VideoPhy-2 SA↑ (≥4, mean) | VideoPhy-2 PC↑ (≥4, mean) |
|---|---|---|---|---|
| base | 0.43 | 0.19 | 0.64 (3.85) | 0.73 (4.00) |
| WMReward | 0.39 | 0.17 | 0.65 (3.83) | 0.74 (3.96) |
| ours (Full VJS) | 0.46 | 0.18 | 0.65 (3.88) | 0.72 (3.97) |
| ours (VoE) | 0.35 | 0.15 | 0.67 (3.85) | 0.68 (3.89) |
| ours (Top-1 VJS) | 0.42 | 0.08 | 0.65 (3.87) | 0.63 (3.81) |
| ours (Top-2 VJS) | 0.39 | 0.08 | 0.66 (3.87) | 0.65 (3.82) |
| ours (Top-4 VJS) | 0.42 | 0.10 | 0.68 (3.88) | 0.67 (3.86) |

Paired diff on VideoPhy-2 PC (prompt 단위 n=100, bootstrap 10k 95% CI, two-sided sign test on non-ties)
| diff | metric | mean | 95% CI | win/tie/loss | sign p |
|---|---|---|---|---|---|
| Top-1 VJS − base | PC≥4 | -0.100 | [-0.190, -0.010] | 6/78/16 | 0.052 |
| Top-1 VJS − base | PC mean | -0.190 | [-0.310, -0.070] | 9/66/25 | 0.009 |
| Top-1 VJS − WMReward | PC≥4 | -0.110 | [-0.200, -0.020] | 6/77/17 | 0.035 |
| Top-1 VJS − WMReward | PC mean | -0.150 | [-0.270, -0.030] | 10/68/22 | 0.050 |
| Top-2 VJS − base | PC≥4 | -0.080 | [-0.170, +0.010] | 7/78/15 | 0.134 |
| Top-2 VJS − base | PC mean | -0.180 | [-0.300, -0.060] | 9/66/25 | 0.009 |
| Top-2 VJS − WMReward | PC≥4 | -0.090 | [-0.180, +0.000] | 7/77/16 | 0.093 |
| Top-2 VJS − WMReward | PC mean | -0.140 | [-0.260, -0.020] | 10/68/22 | 0.050 |
| Top-4 VJS − base | PC≥4 | -0.060 | [-0.150, +0.030] | 8/78/14 | 0.286 |
| Top-4 VJS − base | PC mean | -0.140 | [-0.260, -0.020] | 10/68/22 | 0.050 |
| Top-4 VJS − WMReward | PC≥4 | -0.070 | [-0.160, +0.020] | 8/77/15 | 0.210 |
| Top-4 VJS − WMReward | PC mean | -0.100 | [-0.220, +0.020] | 12/68/20 | 0.215 |
ours (Top-1 VJS): picks ≠ Full VJS 63/100; determinism check 107 shared (prompt, arm) videos, max |score diff| = 0
ours (Top-2 VJS): picks ≠ Full VJS 60/100; determinism check 114 shared (prompt, arm) videos, max |score diff| = 0
ours (Top-4 VJS): picks ≠ Full VJS 56/100; determinism check 124 shared (prompt, arm) videos, max |score diff| = 0
