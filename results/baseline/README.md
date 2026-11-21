# Baseline: GoalPlanningAgent (README config)

candidates=16, generate=16, execute=1, tau=0.25 (agent defaults; file names say `default`).
300 val scenes (start seed 100000), target 4, horizon 1795, policy seeds 0/2/3.
Run on Presto (RTX A6000 x2, torch 2.14.0+cu126), 2026-11-20.

| seed | >=1 | >=2 | >=3 | 4 | grasp | mean boxes |
|---|---|---|---|---|---|---|
| 0 | 83.3% | 37.7% | 8.3% | 1.0% | 99.0% | 1.303 |
| 2 | 87.0% | 42.7% | 10.7% | 1.7% | 99.7% | 1.420 |
| 3 | 85.7% | 39.0% | 10.7% | 1.7% | 100% | 1.370 |
| **avg** | **85.3%** | **39.8%** | **9.9%** | **1.4%** | **99.6%** | **1.364** |

README reports 1.41 for the same config; use 1.364 as our comparison baseline.
