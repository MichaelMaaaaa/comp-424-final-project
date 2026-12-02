# Experimental results — Steps 0–6

> Historical results: all selections, artifact hashes, held-out labels, and pending-test statements below describe the original Steps 0–6 study. The current agent includes later repetition handling, the [selected LUT implementation](lut_study/RESULTS.md), and the [B190 deployment at 1.9 seconds](budget_study/RESULTS.md). The original numerical results are preserved.

**Selected configuration: S4/E1/N.** No position book is used. The development study contains 672 distinct strict comparison games and 72 separate book-collection games. Reused panels are not new games. Scores are (W + 0.5D)/games. D0 and D1 each contain 12 configurations played in both seats; the 24 held-out T configurations remain unused. All formal comparisons use the local 1.5-second AB opponent, not the official hidden grader.

## Step 0 — Baseline and positions

S0/E1/N on D0: **7W / 16D / 1L**, score **0.6250** (24 games). All 16 draws reached 100 plies. The candidate scored 0.5833 as first player and 0.6667 as second player. Collected 53 of 54 target diagnostic positions; one late-game stratum lacked a second distinct game.

## Step 1 — Search components

53 positions, depths 2 and 3, three repetitions. All 2,968 measurements matched the 106 exact reference values and optimal-action sets (742 instrumented measurements). Median uninstrumented time in milliseconds:

| Component | Cold d=2 | Cold d=3 | Iterative d=2 | Iterative d=3 |
|---|---:|---:|---:|---:|
| C0 Negamax | 28.080 | 1106.136 | — | — |
| C1 + alpha-beta | 5.474 | 86.837 | 6.172 | 94.075 |
| C2 + ordering | 29.331 | 112.971 | 30.321 | 128.038 |
| C3 + TT | 29.405 | 113.726 | 30.512 | 128.894 |

At cold depth 3, alpha-beta reduced nodes by 88.88% and achieved a median paired speedup of 14.518×. Ordering reduced nodes by a further 82.28%, but its eager scoring increased work on shallow positions: the median paired depth-3 speedup was 0.757×, whereas aggregate search-time speedup was 1.152×. The TT had zero numeric hits in 22,091 shallow probes; this does not imply no benefit at deeper depths. S0 was carried forward as prescribed. See [timings](component_timings.csv) and [contrasts](component_contrasts.csv).

## Step 2 — Search optimization

14,575 new measurements (12,826 fixed and 1,749 online); 96 development games. Every candidate passed its fixed-depth correctness checks.

| Optimization | Tested parent | Decision |
|---|---|---|
| S1 Preferred-child-first | S0 | Keep |
| S2 Result reuse | S1 | Keep |
| S3 Compact TT keys | S2 | Reject |
| S4 Symmetry | S2 | Keep |

| Search | W | D | L | Score |
|---|---:|---:|---:|---:|
| S0 | 11 | 36 | 1 | 0.60417 |
| S4 | 14 | 33 | 1 | **0.63542** |

S4 − S0 = +0.03125, paired 95% interval [0, 0.0625]. Retain S4; alternate S0. [Selection gates](search_gates.csv) records each repetition and its depth/time comparison.

## Step 3 — Evaluation selection

264 distinct games. D0 screening (24 games per row):

| Lambda | Size weights | W/D/L | Score |
|---:|---|---|---:|
| 0 | (1,20,100) | 8/15/1 | 0.64583 |
| 1 | (1,20,100) | 8/16/0 | **0.66667** |
| 2 | (1,20,100) | 8/15/1 | 0.64583 |
| 5 | (1,20,100) | 8/15/1 | 0.64583 |
| 10 | (1,20,100) | 8/15/1 | 0.64583 |
| 1 | (1,50,100) | 8/15/1 | 0.64583 |
| 1 | (1,80,100) | 7/16/1 | 0.62500 |
| 1 | (20,50,100) | 7/16/1 | 0.62500 |

The prescribed tie rule advanced lambda 2 as runner-up. Q0 won; no additional interaction panel was needed. Full development (48 games per finalist):

| Evaluation | W/D/L | Score |
|---|---|---:|
| E0 | 14/32/2 | 0.62500 |
| Lambda 2, Q0 | 15/32/1 | 0.64583 |
| E1 | 16/32/0 | **0.66667** |

E1 − E0 = +0.04167, 95% interval [−0.05208, 0.12500]; E1 − runner-up = +0.02083, interval [−0.02083, 0.06250]. Select E1 (lambda 1, weights 1,20,100).

## Step 4 — Search/evaluation recheck

2,014 fresh measurements. S4/E1 completed mean depth 4.0980 on each of three repetitions over 51 eligible positions; S0/E1 reached 3.9020, 3.9216, 3.9020. Median paired fixed-depth S0/S4 time ratios were 1.409, 1.419, 1.419. S4/E1 stayed selected. Its fresh D1 reference was 5W/19D/0L, score 0.60417. No conditional switch or evaluation recheck was triggered.

## Step 5 — Position book

72 distinct collection games (48 self-play, 12 greedy, 12 AB). B1 reused 24 self-play games; B2 reused B1's state pool. Across 1,800 candidate memberships, 1,094 distinct states were analyzed once (10 seconds each). Deduplication saved 706 analyses (39.22%).

| Source | Candidate states | Accepted | Common K | W/D/L at K | Score |
|---|---:|---:|---:|---|---:|
| B0 | 600 | 453 | 444 | 7/16/1 | **0.62500** |
| B1 | 600 | 458 | 444 | 6/17/1 | 0.60417 |
| B2 | 600 | 444 | 444 | 5/18/1 | 0.58333 |

All three sources matched 28/1,024 fixed D1 queryable turns. B0 won the source comparison. Size comparison:

| B0 entries | Replay matches | Live hits/queries | W/D/L | Score |
|---:|---:|---:|---|---:|
| 128 | 21/1024 | 21/993 | 5/18/1 | 0.58333 |
| 256 | 28/1024 | 26/1032 | 5/19/0 | **0.60417** |
| 444 | 28/1024 | 26/928 | 7/16/1 | 0.62500 |

444 added no coverage over 256, so the prescribed coverage filter excluded it before size ranking. **Select B0/256**, not 600. 600 is the pre-screening candidate count per source. All hits were early; middle and late coverage was zero.

| Representation | Entries | Encoded bytes | Decoded bytes | Lookup (µs) |
|---|---:|---:|---:|---:|
| D4 / compact / zlib | 256 | 2,572 | 23,068 | 171.48 |
| Expanded / compact / zlib | 2,008 | 17,716 | 182,728 | 6.53 |
| D4 / tuple / zlib | 256 | 2,900 | 135,708 | 170.99 |
| D4 / compact / raw | 256 | 5,804 | 23,068 | 173.62 |

All layouts returned identical moves in the three repetitions. D4 reduced encoded size by 85.48%; compact keys reduced decoded memory by 82.99% compared with tuple keys; zlib reduced encoded size by 55.69%. The selected provider was 3,357 bytes. [Book comparisons](book_comparisons.csv) and [representation benchmarks](book_representation.csv).

## Step 6 — Book mode selection

144 fresh strict games; 300 controlled all-miss observations. The same B0/256 book was used by D (direct returns) and H (first root iteration ordering hint). N does not load or query a book.

| Mode | D1 W/D/L | D1 score | Full development W/D/L | Full score |
|---|---|---:|---|---:|
| N | 5/19/0 | 0.60417 | 13/34/1 | **0.62500** |
| D | 5/19/0 | 0.60417 | 9/39/0 | 0.59375 |
| H | 6/17/1 | 0.60417 | 11/36/1 | 0.60417 |

All modes tied on D1, so both book modes advanced to full development. D1 games are included in the full panel, not counted twice. H − N = −0.02083, paired 95% interval [−0.10417, 0.05208]; D − N = −0.03125, interval [−0.10417, 0.03125]. The differences do not establish book superiority or harm. H was retained as the eligible book control. No second-source H comparison was triggered.

| Development efficiency | N | D | H |
|---|---:|---:|---:|
| Candidate turns | 1,943 | 2,103 | 2,002 |
| Book matches | 0 | 54 | 54 |
| Hit rate (queries) | — | 2.568% | 2.697% |
| Mean step (s) | 1.495645 | 1.455688 | 1.497650 |
| Mean depth on searched turns | 4.0432 | 4.1088 | 4.0694 |
| Total candidate step time (s) | 2,906.038 | 3,061.311 | 2,998.296 |
| Maximum step (s) | 1.553333 | 1.566301 | 1.563491 |

D/H matched 40/48 games; all 54 hits occurred before ply 10 (54/240 early queries; no middle/late hits). D saved 2.67% mean step time but consumed 5.34% more total candidate time; different trajectories confound causal efficiency comparisons. On 50 fixed all-miss states, 3 repetitions per mode, both N and D averaged depth 4.04. Median whole-step times were 1.550128309 s and 1.550131807 s, a difference of 3.497 µs. Median D lookup alone was 179.577 µs. All observations and games were eligible; no technical or budget failures in the completed Step 6 run.

**Select N: no book.** [Paired contrasts](mode_paired.csv), [efficiency](mode_telemetry.csv), [phase coverage](mode_phases.csv).

## Historical Step 6 agent

| Setting | Value |
|---|---|
| Search | Iterative-deepening negamax, alpha-beta, move ordering, preferred-child-first, result reuse, symmetry |
| Transposition table | Tuple keys, 50,000-entry capacity |
| Evaluation | E1: lambda 1; size weights (1,20,100); line weight 1000 |
| Terminal utility | Win 100000−ply; loss −100000+ply; draw 0 |
| Step budget | 1.6 s; internal reserve 0.05 s |
| Depth cap | None |
| Telemetry | Enabled (unchanged from measured agent) |
| Book | Disabled; zero loaded entries |

Historical Step 6 artifact: 47,928 bytes. SHA-256: `961d37ff3138db937c68aa4e6d9bbd543377e3802e6cb42c75bbbbbf70b2f84f`. This identifies the archived Step 6 source, not the current `agents/student_agent.py`. See [current B190 deployment and provenance](budget_study/RESULTS.md) and the [earlier LUT results](lut_study/RESULTS.md).

Paired confidence intervals use the original bootstrap (2,000 resamples, seed 20261125), treating both seats of an opening as one observation. These are development results and do not establish the globally optimal configuration. The full verified source archive contains all original records and reducers; the lightweight repository retains aggregate results only. At the close of this historical study, Step 7 held-out evaluation was pending.
