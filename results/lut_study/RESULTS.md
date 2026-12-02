# Exact LUT study — historical 1.6-second selection and results

**LUT-study selection: `T1_Wlut_Carithmetic_Adelta_Slut`, at 1.6 seconds.** This page records the original confirmed LUT artifact and its results. The current [student agent](../../agents/student_agent.py) is the later, exact tested **B190** budget variant of that artifact; see the [1.9-second deployment and budget study](../budget_study/RESULTS.md). Both retain S4/E1 search, the existing repetition handling, and no position book. The original LUT confirmation measured **2.285× fixed-depth speedup** and **+0.775 mean completed depth** versus the frozen BASE. Playing-strength improvement remains inconclusive on the 144-game panel.

## Files and provenance

| File | Contents |
|---|---|
| [summary.json](summary.json) | Unmodified formal output: preflight, artifact manifest, all screen rankings and factorial effects, confirmation, frozen decision, and game summaries |
| [performance.csv](performance.csv) | Independently recomputed estimates: 48 SCREEN candidates and 3 CONFIRM finalists; BASE is the implicit 1× speed / 0-depth-difference reference |
| [games.csv](games.csv) | Independently audited records for all 144 games, including seats, outcomes, termination, and repeated-state counts |

The JSON was copied verbatim from `COMP424_LUT_Study/runs/formal_review_v9/summary.json`. The two CSVs were copied without modification from the independent audit outputs `candidate_estimates.csv` and `game_level.csv`; they do not represent additional runs. Full inputs and raw records remain in `COMP424_LUT_results.zip`.

| Identity | Value |
|---|---|
| Request | `e15a9c964ac5239d827d319b7ec293d2c57b8801b2a985efe300d34366b45405` |
| Run | `runs/formal_review_v9` |
| Status | Formal; confirmed; completed through games; eligible |
| Slurm job | Rorqual `28291589`, 4 workers |
| Formal runtime | Python 3.11.5; NumPy 1.26.4; AMD EPYC 9654; numerical-library thread limits set to 1 |
| Frozen BASE | 49,275 bytes; SHA-256 `cab876b7b76840f761ba87b87f6227a2712def73986ecc906dedb87e95e59257` |
| Historical 1.6-second LUT selection | 193,721 bytes; SHA-256 `3250cb9a28a5dab147a0314368f432ac13a90ca98792fb239111be775ef601e0` |
| Source results archive | SHA-256 `5a63cd36bda10807f0958f574c842283b9579293e9bb6f40a152e75822119cee` |

The BASE hash identifies `agents/student_agent.py` before the earlier LUT update. That study's selected 1.6-second file is preserved in the full LUT archive and as B160 in the later budget archive; the repository now deploys B190. The existing telemetry label remains `S4_E1_N`; use the source hash and `LUT_EXPERIMENT_FACTORS` to distinguish the artifacts. The original LUT identities and decision remain unchanged in [summary.json](summary.json).

## What is included in the agent

| Factor | Selected setting | Implementation |
|---|---|---|
| T | `T1` | Update cached top owners and sizes only for cells changed by a move |
| W | `Wlut` | Maintain player occupancy masks and look up exact length-3 / length-4 line flags |
| C | `Carithmetic` | Compute E1 cell contributions with the original arithmetic |
| A | `Adelta` | Update the cached E1 sum by subtracting old and adding new contributions on changed cells |
| S | `Slut` | Use exact local stack tables for top decoding and pop/push transitions |

Search policy, move ordering, transposition-table keys and 50,000-entry capacity, symmetry, repetition handling, E1 weights `(1,20,100)` with line weight 1000, and the no-book setting are retained. Source changes are restricted to the derived state in `GameState`, `apply_move`, `has_line`, and `evaluate`, plus embedded table constants and the standard-library `InitVar` import. Fixed-depth behavior was checked against BASE; equal time budgets can now allow deeper search and different moves.

### How the tables were built

The team's offline generator is `lut_experiments/variants.py` in the full results archive, specifically `generated_tables()` and `_table_source()`. It enumerates the game's finite local domains directly from the rules.

1. **Stack tables:** each of the three size slots has state empty / player 1 / player 2, giving `3^3 = 27` ordinary stacks. For each stack, enumerate the top owner/size, the 3 possible removals, and the 2 players × 3 possible insertions. This produces 27 ordinary top entries, 81 pop outcomes, and 162 push outcomes. Add one obstacle top entry for `(3,3,3)`. The existing move generator still determines which transitions are legal.
2. **Win table:** enumerate all `2^16 = 65,536` occupancy masks of the 4×4 board. Enumerate straight horizontal, vertical, and diagonal lines of lengths 3 and 4. Each mask gets one byte: bit 0 says whether a length-3 line is contained in the mask; bit 1 does the same for length 4. Player occupancy masks exclude the obstacle, so a line passing through it cannot be completed by that player.
3. **Embedding:** write the stack dictionaries as literals and the 65,536-byte win payload as hexadecimal text inside `student_agent.py`. Import decodes that text with `bytes.fromhex`; it does not enumerate all masks online. The agent reads no auxiliary files and imports no experiment module. The selected configuration does not include the optional contribution lookup table.

These are exact rule-derived tables, not stored choices for previously played positions. The source file remains below the 2,000,000-byte submission limit. Table domains were exhaustively checked in the formal preflight; whole-game equivalence checks use finite fixtures rather than an exhaustive enumeration of all game states. See `preflight` in [summary.json](summary.json); the generator and fixtures remain in the full archive.

## Experimental design and selection

The screen tested the full `2 × 3 × 2 × 2 × 2 = 48` factor grid plus the untouched BASE. The five factors are T, W, C, A, and S as above. The all-off grid cell is a fused E1 implementation, so it is a separate control rather than the literal BASE.

| Stage | Configurations | Positions / games | Role |
|---|---:|---|---|
| SCREEN | 12 | 51 primary roots; all 48 candidates plus BASE | Exploratory ranking and interactions |
| CONFIRM | 12 | 54 primary roots plus 2 supplemental roots; 3 finalists plus BASE | Confirm speed and depth gates; freeze selection |
| GAMES | 24 | 3 matchups × 2 seats × 24 configurations = 144 games | Evaluate the frozen selection |

The configuration sets are disjoint **within this LUT campaign**. Earlier project experiments may have used some of them; these labels do not establish a project-wide untouched test set. No selection switch was made after the game panel.

Fixed-depth measurements pair the same root, history, and depth with a fresh transposition table. Depths are set by the BASE pilot. Performance estimates aggregate paired log-time ratios across repetitions, then roots within observed phase, phases within configuration, and equally weighted configurations. Intervals resample whole configurations with 5,000 bootstrap draws, seed `2026120104`. CONFIRM applies Bonferroni `alpha = 0.05 / 3`; SCREEN intervals are exploratory. Source: `screen`, `confirm`, `shortlist`, and `decision` in [summary.json](summary.json).

All frozen measurement cells completed, but the desired phase coverage was not fully populated: SCREEN has 24 early, 23 middle, and 4 late roots; CONFIRM has 24 early, 24 middle, and 6 late primary roots. The small late-game sample limits generalization. The 2 supplemental CONFIRM roots are excluded from the primary estimates and reported separately in the original summary.

The declared gate requires a fixed-depth speedup lower bound of at least 1.05, nondecreasing mean completed depth, and passing correctness/runtime checks. Within a 2% practical tie, prefer fewer mechanisms, then the stable variant ID.

## Confirmation results

Speedup is BASE elapsed time divided by candidate elapsed time, aggregated as described above. The intervals below use the three-comparison adjustment, not ordinary individual 95% intervals.

| Finalist | Speedup | Adjusted interval | Mean completed-depth gain | Depth interval | Complexity |
|---|---:|---|---:|---|---:|
| **`T1_Wlut_Carithmetic_Adelta_Slut`** | **2.284959×** | **[2.220413, 2.354718]** | **+0.775463** | **[0.625, 0.9375]** | **5** |
| `T1_Wlut_Clut_Adelta_Slut` | 2.279619× | [2.221165, 2.343143] | +0.775463 | [0.625, 0.9375] | 6 |
| `T1_Wlut_Carithmetic_Adelta_Sscan` | 2.177943× | [2.117046, 2.243226] | +0.770833 | [0.625, 0.9375] | 4 |

All three finalists passed the gates. The arithmetic and contribution-LUT finalists were practically tied; the arithmetic version has fewer mechanisms and was selected. The no-stack-table finalist is more than 2% slower than the top estimate. The experiment therefore supports this choice under the declared rule, not a claim that every alternative has been statistically separated. Source: CONFIRM rows in [performance.csv](performance.csv) and the frozen `decision` in [summary.json](summary.json).

For the selected candidate, the 162 paired primary timed observations include 44 unchanged completed depths, 112 gains of one ply, and 6 gains of two plies, with no observed depth regressions. These are repeated observations nested within 12 configurations, not 162 independent experimental units.

### Component effects and stacking

SCREEN's selected candidate reached 2.244371× versus BASE. The fused all-off control reached 1.043962×, so attributing the entire improvement solely to table lookups would include a small unrelated implementation change.

| Factor contrast | Exploratory elapsed-time multiplier |
|---|---:|
| T: full top scan → incremental top | 0.858974 |
| W: scan → mask | 0.717190 |
| W: scan → LUT | 0.627758 |
| W: mask → LUT | 0.875303 |
| C: arithmetic → contribution LUT | 1.005176 |
| A: scan sum → delta sum | 0.932690 |
| S: stack scan → stack LUT | 0.895551 |

Values below 1 mean less time; these average over the other factor settings. The win lookup had the largest average benefit. The contribution table did not improve the average time. Effects are not independent: the T×S interaction multiplier is 1.161233, indicating overlapping savings, while T×W-LUT is 0.929854, indicating complementary savings on the defined multiplicative scale. Do not multiply marginal gains to predict a combination. The full factorial comparison directly measured combinations. All effect intervals and pairwise interactions are in `factors` in [summary.json](summary.json).

## Full-game results

Every matchup used the same 24 configurations in both seats. Score is `(wins + 0.5 × draws) / games`. The local AB was unchanged, with depth cap 3 and a 1.5-second budget; it is not the official hidden grading agent.

| Matchup | W / D / L | Score | Individual 95% cluster-bootstrap interval |
|---|---|---:|---|
| Selected LUT vs BASE | 4 / 42 / 2 | 0.520833 | [0.479167, 0.562500] |
| Selected LUT vs LOCAL_AB | 34 / 14 / 0 | 0.854167 | [0.791667, 0.916667] |
| BASE vs LOCAL_AB | 26 / 22 / 0 | 0.770833 | [0.697917, 0.843750] |

The head-to-head score difference from 0.5 is **+0.020833**, interval **[−0.020833, +0.062500]**. The configuration-paired score gain against LOCAL_AB is **+0.083333**, interval **[0, +0.166667]**. Neither interval has a strictly positive lower bound, so superiority remains inconclusive. These game intervals are individual 95% intervals, without the CONFIRM performance adjustment. The panel also does not establish the prespecified practical gain of 5 percentage points, and it was not a formal noninferiority test. Source: `games` in [summary.json](summary.json), with individual outcomes in [games.csv](games.csv).

There were 66 line wins and 78 draws. All 78 draws ended at the 100-ply cap. Of the 78 capped draws, 57 contained an exact repeated state; repetition itself was not the referee's draw condition. Head-to-head had 42 draws out of 48 games, limiting its ability to distinguish the agents. The repetition columns in [games.csv](games.csv) describe this behavior without adding new games or changing the recorded outcomes.

## Verification and reproduction scope

The formal audit checked archive integrity, frozen input hashes, regenerated summaries, and the candidate's source identity. All 8,184 fixed-depth and 2,616 diagnostic candidate-versus-BASE output comparisons agreed; diagnostic counters also matched. The 2,952 timed candidate-versus-BASE trace pairs passed their validity checks. Local-table domains were exhaustively checked; this does not prove every possible complete game state equivalent.

The 144-game panel had **zero technical failures** and zero nominal 1.6-second budget overruns for either selected LUT or BASE. The selected agent's maximum recorded turn time was 1.561899 seconds. LOCAL_AB had 333 tiny overruns of its own 1.5-second nominal budget (24–208 microseconds); they were not candidate overruns or referee failures. All 10,761 ordinary timed turns were below 1.6 seconds. The original summary retains the LOCAL_AB overrun counts explicitly.

The selected file passes the supplied static validator. Its formal import-plus-initialization measurement was approximately 0.166 seconds; decoding the embedded bytes counts toward startup. A compatibility check against the current GitHub framework also loaded the exact candidate and returned legal moves through the public `step()` API for both movement settings and both win lengths. That local check used Python 3.12.16 / NumPy 2.3.5; it supplements the formal Python 3.11.5 / NumPy 1.26.4 evidence rather than replacing it.

Historical tests and builders require care. The inspected `tests/test_original_search.py` check already fails against the frozen BASE; when pointed at this LUT artifact, it passes an old modular `GameState` directly into private inlined functions and lacks the new `owner_masks` field. The observation-array `StudentAgent.step()` path constructs its own compatible state. No claim is made that the historical modular test suite passes for the new standalone artifact, and those old builders should not be used to regenerate this exact file. The full LUT archive contains the relevant generator, equivalence checks, measurements, and verification workflow.

For the compact CSVs, `performance.csv` reports 51 candidate-stage rows and inherits the stage-specific interval rules above. In `games.csv`, `score` is from `left_variant`'s perspective, `left_seat` identifies its seat, and `winner_seat = 0` means a draw. Repeated-state counts are derived from complete game trajectories. Keep the raw archive for reconstruction of those counts and for reproducing the whole study.
