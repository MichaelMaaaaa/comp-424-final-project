# Results

Our final agent uses a nominal move budget of **1.9 s**, with a **50 ms internal reserve**. This page contains the findings used to explain the final design and the agent's measured performance.

## Budget-study performance

In the time-budget study, the agent was evaluated in 96 games across 24 starting configurations, with both seats against each opponent. Each starting configuration specifies the obstacle position and the size of the initially removed piece. A seat-swapped pair consists of two games from the same starting configuration, with the agents exchanging Player 1 and Player 2; Player 1 moves first. The recorded study environment was Python 3.11.5, NumPy 1.26.4, and an AMD EPYC 9654 processor.

| Opponent | Games | W / D / L | Win rate (%) | Score (%) |
|---|---:|---|---:|---:|
| Our agent, 1.6 s | 48 | 8 / 36 / 4 | 16.7 | 54.2 |
| Local alpha-beta baseline | 48 | 36 / 11 / 1 | 75.0 | 86.5 |

Win rate is `W / N`; score is `(W + 0.5D) / N`, where `W`, `D`, `L` and `N` denote wins, draws, losses and games. The 1.6 s configuration is the same agent with a 1.6 s budget. The [local alpha-beta baseline](../baselines/ab_baseline_agent.py) searches at most 3 plies with a 1.5 s budget. It is distinct from the depth-2 [course alpha-beta baseline](../agents/alphabeta_agent.py) and the [Monte Carlo tree search (MCTS) baseline](../agents/mcts_agent.py). Each comparison used 48 games (24 seat-swapped pairs).

The 321 fixed-position calls and 3,415 in-game calls give **3,736 move-selection calls** for the final agent. Move time measures a complete `step()` call. Maximum observed move time was **1.857615 s**, giving a **142.385 ms minimum observed time margin** below the 2 s referee time limit. No timing or technical failures were recorded for the final agent. The study checks for initialization failures, crashes, illegal moves, exceptions, time-limit violations, input mutation and invalid search traces. The search deadline is 1.85 s after the move call begins, allowing final processing before the complete call returns.

## Course baseline check

A separate local check with the course validator and course baselines was reported on **December 3, 2026**, under `COMP424_Official_Grading_Check_B190`, job **28425035**. Its terminal summary reported a **local 60% check: PASS** and a **course validation result: PASS (2 warnings)**.

| Opponent | Games | W / D / L | Win rate (%) | Score (%) | Maximum reported move time (s) |
|---|---:|---|---:|---:|---:|
| Random baseline | 3 | 3 / 0 / 0 | 100.0 | 100.0 | 1.850 |
| Course alpha-beta baseline | 20 | 10 / 10 / 0 | 50.0 | 75.0 | 1.851 |

The check against the course alpha-beta baseline completed 10 seat-swapped pairs. The summary reported zero strikes and forfeits. The validator warnings concerned existing import-time computation and a slowest move-selection call close to the time limit. Its internal games are distinct from the three-game random check above. Passing this local check is separate from the final tournament score.

**Source:** the course-baseline results are taken from the team's terminal summary for `results/check_28425035.zip`. The accompanying CSV files contain the separate time-budget study.

## Comparisons supporting the design

These are selected aggregates from the controlled comparisons used during development. Their tested versions and settings are stated below; the CSV files in this folder contain the final agent's records only. The earlier implementation, identified as `BASE` in the original comparison, predates the incremental updates and precomputed rule tables.

| Comparison | Recorded finding | Implication |
|---|---|---|
| Alpha-beta versus plain negamax, cold-start benchmark at depth 3, before the rule-table optimization | 14.52× median paired speedup; 88.88% fewer visited search nodes | Pruning reduced search work on the tested positions. |
| Eager ordering added to that alpha-beta baseline | 82.28% fewer visited search nodes, but 0.76× median paired speedup | Constructing and scoring successor states before searching can cost more than the saved nodes; the final search handles the successor of the preferred move before the remaining ordering work. |
| Rule tables and incremental updates versus the earlier implementation | 2.28× fixed-depth speedup, adjusted interval [2.220, 2.355]; +0.78 mean completed search depth (plies) at 1.6 s | Incremental updates and precomputed rule tables made equivalent computations cheaper. |

The rule-table comparison retained the search policy and evaluation based on line counts and piece size. Its tables encode finite stack operations and winning-line checks, rather than recommended moves for known positions. Fixed-depth output comparisons agreed on the test positions. The speed and depth gains did not establish conclusive playing-strength improvement in the accompanying game comparison.

## Choosing the time budget

The time-budget comparison varied the nominal move budget while retaining the optimized agent and the 50 ms internal reserve. Each direct matchup and each matchup against the local alpha-beta baseline used 24 starting configurations in both seats. The main fixed-position estimate averages repeated measurements within test positions, positions within phase/configuration groups, phases within starting configurations, and starting configurations equally.

| Nominal budget (s) | W / D / L against our agent, 1.6 s | W / D / L against the local alpha-beta baseline | Mean completed search depth (plies) | Maximum observed move time (s) |
|---|---|---|---:|---:|
| 1.6 | Reference | 37 / 11 / 0 | 4.57 | 1.569 |
| 1.7 | 5 / 38 / 5 | 38 / 9 / 1 | 4.62 | 1.662 |
| 1.8 | 7 / 37 / 4 | 40 / 7 / 1 | 4.67 | 1.755 |
| **1.9** | **8 / 36 / 4** | **36 / 11 / 1** | **4.68** | **1.858** |
| 2.0 | 6 / 37 / 5 | 37 / 10 / 1 | 4.70 | 1.960 |

All five agent configurations recorded zero timing or technical failures. The 1.9 s configuration had the highest direct score point estimate against the 1.6 s configuration, while the 1.8 s configuration led against the local alpha-beta baseline. The adjusted score-difference intervals included zero. For the 1.9 s configuration, the direct score gain was 4.1667 percentage points with interval [-2.0833, 11.4583] percentage points; its paired score difference from the 1.6 s configuration against the local alpha-beta baseline was -2.0833 percentage points with interval [-11.4583, 7.2917] percentage points. These are 98.75% bootstrap intervals, calculated by resampling starting configurations and keeping their associated observations together.

The preset selection rule retained the **1.6 s configuration**. We chose the **1.9 s budget** after considering its greater completed search depth, direct score point estimate, and minimum observed time margin. No direct comparison between the 1.8 s and 1.9 s configurations was run.

## Variation across the final agent's recorded games and test positions

### Seats

| Opponent | Our agent's seat | Games | W / D / L | Score (%) |
|---|---:|---:|---|---:|
| Our agent, 1.6 s | Player 1 | 24 | 4 / 18 / 2 | 54.2 |
| Our agent, 1.6 s | Player 2 | 24 | 4 / 18 / 2 | 54.2 |
| Local alpha-beta baseline | Player 1 | 24 | 17 / 7 / 0 | 85.4 |
| Local alpha-beta baseline | Player 2 | 24 | 19 / 4 / 1 | 87.5 |

### Obstacles and initial reserves

| Starting-configuration group | Games per opponent | Score against our agent, 1.6 s (%) | Score against the local alpha-beta baseline (%) |
|---|---:|---:|---:|
| Corner obstacle | 6 | 50.0 | 83.3 |
| Edge obstacle | 28 | 55.4 | 85.7 |
| Interior obstacle | 14 | 53.6 | 89.3 |
| Small piece removed | 16 | 50.0 | 87.5 |
| Medium piece removed | 16 | 50.0 | 75.0 |
| Large piece removed | 16 | 62.5 | 96.9 |

These are descriptive subgroup associations. Obstacle coverage is unequal, and the other starting-configuration factors vary; the table does not isolate causal effects.

### Game phase and depth

| Phase | Test positions | Starting configurations | Move-selection calls | Unweighted mean completed search depth (plies) |
|---|---:|---:|---:|---:|
| Early | 48 | 24 | 144 | 4.36 |
| Middle | 47 | 24 | 141 | 4.98 |
| Late | 10 | 5 | 30 | 5.00 |

This table uses the 105 test positions included in the main depth analysis, with three repeated measurements per position (315 calls); six additional calls on two positions near the 100-ply limit are excluded. Its unweighted phase means use different weights from the overall estimate of 4.68 plies. The late-game group contains positions from five starting configurations. Completed search depth is the target depth of the last completed iteration; terminal states, alpha-beta cutoffs, and transposition reuse give branches different amounts of actual expansion.

## Final data

| File | Contents |
|---|---|
| [games.csv](games.csv) | All 96 games of the final agent, with opponent, seat, outcome, strikes, and explicit obstacle/reserve metadata |
| [positions.csv](positions.csv) | All 321 fixed-position calls of the final agent, including primary/supplemental labels, repeated measurements, completed search depth, move time, and validity fields |
| [moves.csv](moves.csv) | All 3,415 in-game calls of the final agent, including move time, completed search depth, flags, and forfeits |

These files contain all recorded measurements for the final agent. The data identifiers `B160`, `B170`, `B180`, `B190` and `B200` denote the 1.6, 1.7, 1.8, 1.9 and 2.0 s configurations, respectively; `B190` is the final agent. `LOCAL_AB` denotes the local alpha-beta baseline, and the evaluation identifier `E1` denotes evaluation based on line counts and piece size. `S4_E1_N` is the final implementation's retained internal variant label. `score_left` and `left_seat` in `games.csv` refer to the final agent. The explicit starting-configuration metadata supports grouping without decoding configuration names. For phase summaries, filter `primary_eligible == True` in `positions.csv`.

The CSV files record games against the 1.6 s configuration and the local alpha-beta baseline. The separate course-baseline check above is recorded from the team's terminal summary.
