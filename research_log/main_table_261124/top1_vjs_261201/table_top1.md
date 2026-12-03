| row | VideoPhy SA↑ | VideoPhy PC↑ | VideoPhy-2 SA↑ (≥4, mean) | VideoPhy-2 PC↑ (≥4, mean) |
|---|---|---|---|---|
| base | 0.43 | 0.19 | 0.64 (3.85) | 0.73 (4.00) |
| WMReward | 0.39 | 0.17 | 0.65 (3.83) | 0.74 (3.96) |
| ours (Full VJS) | 0.46 | 0.18 | 0.65 (3.88) | 0.72 (3.97) |
| ours (VoE) | 0.35 | 0.15 | 0.67 (3.85) | 0.68 (3.89) |
| ours (Top-1 VJS) | 0.42 | 0.08 | 0.65 (3.87) | 0.63 (3.81) |

Paired diff on VideoPhy-2 PC (prompt 단위 n=100, bootstrap 10k 95% CI, two-sided sign test on non-ties)
| diff | metric | mean | 95% CI | win/tie/loss | sign p |
|---|---|---|---|---|---|
| Top-1 VJS − base | PC≥4 | -0.100 | [-0.190, -0.010] | 6/78/16 | 0.052 |
| Top-1 VJS − base | PC mean | -0.190 | [-0.310, -0.070] | 9/66/25 | 0.009 |
| Top-1 VJS − WMReward | PC≥4 | -0.110 | [-0.200, -0.020] | 6/77/17 | 0.035 |
| Top-1 VJS − WMReward | PC mean | -0.150 | [-0.270, -0.030] | 10/68/22 | 0.050 |
ours (Top-1 VJS): picks ≠ Full VJS 63/100; determinism check 107 shared (prompt, arm) videos, max |score diff| = 0
