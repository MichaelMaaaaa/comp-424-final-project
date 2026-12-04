# Results

The final agent is **B190**, with a nominal 1.9-second budget and a 0.05-second internal reserve. This page contains the findings used to explain the final design and the final agent's measured performance.

## Budget-study performance

In the budget study, B190 was evaluated in 96 games across 24 starting configurations, with both seats against each opponent. The recorded study environment was Python 3.11.5, NumPy 1.26.4, and an AMD EPYC 9654 processor.

| Opponent | Games | W / D / L | Win rate | Score |
|---|---:|---|---:|---:|
| B160 | 48 | 8 / 36 / 4 | 16.67% | 54.17% |
| Local AB | 48 | 36 / 11 / 1 | 75.00% | 86.46% |

Win rate is `W / N`; score is `(W + 0.5D) / N`. B160 is the 1.6-second version of the same optimized agent. [Local AB](../baselines/ab_baseline_agent.py) is the study's depth-3, 1.5-second comparison opponent. It is distinct from the course's [AlphaBeta](../agents/alphabeta_agent.py) and [MCTS](../agents/mcts_agent.py) files.

The 321 fixed-position calls and 3,415 in-game calls give **3,736 B190 measurements**. Maximum recorded agent time was **1.857615 seconds**, leaving **142.385 ms** below the referee limit. No B190 timing or technical failures were recorded. This describes the measured workload and machine, rather than guaranteeing timing on every environment. The 1.85-second cooperative search deadline allows final processing before the complete step returns.

## Course baseline check

A separate local check with the course validator and supplied baselines was reported on **December 3, 2026**, under `COMP424_Official_Grading_Check_B190`, job **28425035**. Its terminal summary reported **Local 60% gate — PASS** and **Official validator PASS (2 warnings)**.

| Opponent | Games | W / D / L | Win rate | Score | Maximum reported student step |
|---|---:|---|---:|---:|---:|
| Random | 3 | 3 / 0 / 0 | 100.00% | 100.00% | 1.850253 s |
| Course AlphaBeta | 20 | 10 / 10 / 0 | 50.00% | 75.00% | 1.850727 s |

The AlphaBeta check completed 10 seat-swapped pairs. The summary reported zero strikes and forfeits. The validator warnings concerned existing import-time computation and a slowest step close to the time limit. Its internal games are distinct from the three-game random check above. Passing this local gate is separate from the final tournament score.

**Evidence source:** the terminal summary posted by the team for `results/check_28425035.zip`. The original ZIP and its measured-source hash were not provided for this repository review, so these figures are transcribed summary results rather than independently re-audited game records. They are not merged into the budget-study CSVs.

## Comparisons supporting the design

These are selected aggregates from the controlled comparisons used during development. Their tested versions and settings are stated below; the CSV files in this folder contain the final B190 records only.

| Comparison | Recorded finding | Implication |
|---|---|---|
| Alpha-beta versus plain negamax, cold depth 3, before LUT optimization | 14.518× median paired speedup; 88.88% fewer visited nodes | Pruning reduced search work on the tested positions. |
| Eager ordering added to that alpha-beta baseline | 82.28% fewer nodes, but 0.757× median paired speedup | Preparing and scoring children can cost more than the saved nodes; the final search handles the preferred child before the remaining ordering work. |
| Exact state-computation configuration versus its frozen pre-LUT BASE | 2.285× fixed-depth speedup, adjusted interval [2.220, 2.355]; +0.775 mean completed depth at 1.6 seconds | Incremental updates and exact tables made equivalent computations cheaper. |

The LUT comparison retained the search policy and E1 evaluation. Its tables encode finite stack operations and winning-line tests, rather than recommended moves for known positions. Fixed-depth output comparisons agreed on the tested fixtures. The speed and depth gains did not establish conclusive playing-strength improvement in the accompanying game comparison.

## Why B190

The budget comparison varied the nominal budget while retaining the optimized agent and the 50 ms reserve. Each direct matchup and each local-AB matchup used 24 configurations in both seats. The fixed-position primary estimate averages repeats within roots, roots within phase/configuration groups, phases within configurations, and configurations equally.

| Budget | W / D / L against B160 | W / D / L against local AB | Mean completed depth | Maximum observed step time |
|---|---|---|---:|---:|
| 1.6 s | Reference | 37 / 11 / 0 | 4.569 | 1.568709 s |
| 1.7 s | 5 / 38 / 5 | 38 / 9 / 1 | 4.618 | 1.661535 s |
| 1.8 s | 7 / 37 / 4 | 40 / 7 / 1 | 4.670 | 1.755021 s |
| **1.9 s** | **8 / 36 / 4** | **36 / 11 / 1** | **4.681** | **1.857615 s** |
| 2.0 s | 6 / 37 / 5 | 37 / 10 / 1 | 4.700 | 1.959725 s |

All five candidates recorded zero timing or technical failures. B190 had the highest direct score point estimate against B160, while B180 led against local AB. The adjusted score-difference intervals included zero. For B190, the direct score gain was 0.041667 with interval [-0.020833, 0.114583]; its paired local-AB difference from B160 was -0.020833 with interval [-0.114583, 0.072917]. These are 98.75% intervals from configuration-cluster bootstrap comparisons.

The original conservative automated selection retained **B160**. The maintainer chose **B190** after considering its greater depth, direct point estimate, and observed timing margin. This is a deployment choice under uncertainty; it does not establish a statistically best budget. No direct B180-versus-B190 comparison was run.

## Variation across the final-agent panel

### Seats

| Opponent | B190 seat | Games | W / D / L | Score |
|---|---:|---:|---|---:|
| B160 | 1 | 24 | 4 / 18 / 2 | 54.17% |
| B160 | 2 | 24 | 4 / 18 / 2 | 54.17% |
| Local AB | 1 | 24 | 17 / 7 / 0 | 85.42% |
| Local AB | 2 | 24 | 19 / 4 / 1 | 87.50% |

These totals describe this panel and do not establish a general seat advantage.

### Obstacles and initial reserves

| Starting-position group | Games per opponent | Score against B160 | Score against local AB |
|---|---:|---:|---:|
| Corner obstacle | 6 | 50.00% | 83.33% |
| Edge obstacle | 28 | 55.36% | 85.71% |
| Interior obstacle | 14 | 53.57% | 89.29% |
| Small piece removed | 16 | 50.00% | 87.50% |
| Medium piece removed | 16 | 50.00% | 75.00% |
| Large piece removed | 16 | 62.50% | 96.88% |

These are descriptive subgroup associations. Obstacle coverage is unequal, and the other starting-position factors vary; the table does not isolate causal effects.

### Game phase and depth

| Phase | Primary roots | Configurations | Calls | Raw mean completed depth |
|---|---:|---:|---:|---:|
| Early | 48 | 24 | 144 | 4.361 |
| Middle | 47 | 24 | 141 | 4.979 |
| Late | 10 | 5 | 30 | 5.000 |

This table uses the 315 primary calls; six supplemental near-cap calls are excluded. Its raw phase means use different weights from the formal overall estimate of 4.681. Late positions cover only five configurations. A completed iteration has a nominal depth target, while terminal states, alpha-beta cutoffs, and transposition reuse give branches different amounts of actual expansion.

## Final data

| File | Contents |
|---|---|
| [games.csv](games.csv) | All 96 B190 games, with opponent, seat, outcome, strikes, and explicit obstacle/reserve metadata |
| [positions.csv](positions.csv) | All 321 B190 fixed-position calls, including primary/supplemental labels, repeated measurements, depth, time, and validity fields |
| [moves.csv](moves.csv) | All 3,415 B190 in-game calls, including timing, depth, flags, and forfeits |

These are B190-only extracts of the existing measurements. Selection uses agent identity, with no filtering on wins, speed, or success. `score_left` and `left_seat` in `games.csv` refer to B190. The explicit configuration metadata supports grouping without decoding configuration names. For phase summaries, filter `primary_eligible == True` in `positions.csv`.

The CSV panel measures B160 and local AB opponents. The separate course-baseline check above is recorded from its posted summary. Predictions about average humans or classmates must be labeled as predictions.
