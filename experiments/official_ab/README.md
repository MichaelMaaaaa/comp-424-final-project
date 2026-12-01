# Course alpha-beta baseline: every start configuration, and the E2 test

The course released its grading baselines on 2026-11-28 (course repository,
commit d2bfba5). agents/alphabeta_agent.py searches a fixed 2 plies with
alpha-beta (1.5 s cap) and scores open lines, i.e. lines with top pieces of
only one player, 1/5/25 for 1/2/3 pieces. It breaks ties between equally good
moves at random, with a fresh seed every game (BASELINE_SEED fixes it). Its
strength does not depend on the computer. Our .gitignore keeps the baseline
files out of this repository; experiments/official_b/README.md shows how to
copy them.

Grading (Ed #170): the 60% level needs a score of at least 50% (a draw counts
half) over 20 games (10 pairs) against this baseline, or a tournament rating
above it.

## Setup

All 48 start configurations (16 obstacle squares x 3 removed sizes), one pair
per configuration with seats swapped: 96 games, `--strict`, two games at a
time on this laptop (i5-3230M, 2 cores).

    python experiments/official_ab/play_all_configs.py --out <folder> [--agent <file>] [--baseline <file>]
    python experiments/official_ab/summarize.py <folder>
    python experiments/official_ab/compare.py <before folder> <after folder>

Each configuration writes `r<row>c<col>_<S|M|L>.jsonl` (two game records, one
per seat) and a `.txt` simulator summary with the agent's telemetry removed.
96 games take about 45 minutes against alpha-beta and 25 against MCTS.

## Final agent (agents/student_agent.py, a8cae64): sweep1/

| Games | W/D/L | Score |
|---|---|---|
| all | 46/49/1 | 73.4% |
| as P1 | 23/25/0 | 74.0% |
| as P2 | 23/24/1 | 72.9% |
| obstacle in a corner | 11/13/0 | 72.9% |
| obstacle on an edge | 27/20/1 | 77.1% |
| obstacle in the center | 8/16/0 | 66.7% |
| removed S | 10/22/0 | 65.6% |
| removed M | 14/18/0 | 71.9% |
| removed L | 22/9/1 | 82.8% |

Win rate 47.9% (95% Wilson interval 38.2-57.8%). Our slowest step was 1.56 s
(mean 1.53 s, limit 2 s), with no strikes or forfeits.

**The 60% check.** Pairs (P1, P2): WW 11, WD 11, DW 12, DD 13, WL 1. Every
pair scores at least 50%, so any 10 of these pairs pass the check.

**Draws.** All 49 draws reached the 100-ply cap. In 42 of them no position
occurred twice, so the agent was not shuffling pieces back and forth; that is
what the repetition fix (a8cae64) addressed. Both reserves were empty by ply 24
(median), and from then on neither side completed a line in the remaining 76
plies.

**The loss** (obstacle (0,1), removed L, our agent P2, 59 plies). At ply 55
our large piece left (2,3) for (2,0), uncovering one of the baseline's pieces
at (2,3). At ply 56 the baseline moved its large piece from (3,0) to (3,3),
which left it one square short of two lines at once: column 3 at (0,3) and the
main diagonal at (0,0). Only one can be blocked. Our search reached depth 3 at
ply 55 and did not see this; at ply 57 it reached depth 6 and found the loss.
The baseline completed column 3 at ply 58.

## Double thinking time (partial): sweep2_double_time/

The tournament computer (i7-12650H) is roughly twice as fast per core as this
laptop. fast_machine/student_agent.py is the final agent with a step budget of
3.2 s instead of 1.6 s, run with the simulator's time limit raised
(`--soft_limit`). It was stopped after 16 of the 48 configurations to make
room for the other tests. On those 32 games, 13/18/1 became 16/16/0 (better 10,
worse 7, same 15; sign test p = 0.63), so there is no measurable change.

## E2: line-building and threat terms (not adopted)

E1, the final evaluation, scores each top piece by the number of lines through
its square that avoid the obstacle, plus a bonus for piece size. It does not
look at which pieces are lined up, or at a line that can be completed on the
next move. The loss above
is that case. E2 adds three terms to E1, counted for player 1 and subtracted
for player 2:

- an open line with 2 or 3 of a player's top pieces: +300 or +3000
- the side to move has an open line with 3 top pieces and a piece it can play
  on the fourth square: +30000 (it wins next move)
- otherwise, if the opponent has two such lines: -20000 (only one can be
  blocked)

A win scores 100000. make_e2.py writes e2/student_agent.py from
agents/student_agent.py; the output is identical byte for byte. Checks:

- the score is zero-sum on 600 positions
- the score is unchanged under the symmetries that keep the obstacle in place
  on 886 positions, which the symmetric transposition table needs
- one evaluation takes 11.4 µs instead of 6.2 µs, and the first move still
  reaches depth 3

| Opponent | Evaluation | W/D/L | Score | Mean plies |
|---|---|---|---|---|
| alpha-beta | E1 (final) | 46/49/1 | 73.4% | 75.3 |
| alpha-beta | E2 | 50/46/0 | 76.0% | 74.5 |
| MCTS | E1 (final) | 89/7/0 | 96.4% | 45.6 |
| MCTS | E2 | 87/9/0 | 95.3% | 38.4 |

Each game is matched with the game of the same configuration and seat:

- **Alpha-beta:** 26 better, 21 worse, 49 same (sign test p = 0.56).
- **MCTS:** 6 better, 8 worse, 82 same (p = 0.79).

Both baselines play at random (alpha-beta's tie-breaking, MCTS's rollouts), so
about half of the single results change from one run to the next. The paired
test asks whether the changes lean one way. They do not. The one configuration
we lost with E1 was a draw with E2, but the baseline played a different game.

E2 did change how fast games against MCTS were won. In the 81 games both
versions won, E2 needed 31.3 plies on average instead of 41.4 (faster in 51,
slower in 23; p = 0.0015). Against alpha-beta there was no such difference
(47.2 vs 46.1 plies over 25 games).

E2 also passed every safety check:

- validator PASS (e2_validate.txt)
- the grading command against random_agent: 100/100 (e2_random_grading.*)
- no strikes or forfeits in its 292 games
- slowest step 1.56 s

Decision rule, fixed before the run: replace the submitted agent only if, against
alpha-beta, more games got better than worse with p < 0.05 and at most 3
losses; against MCTS, a score at most 5 points below E1; plus the safety checks.
E2 fails the first condition, so the final agent keeps E1.

## Files

- `play_all_configs.py`, `summarize.py`, `compare.py`: see Setup.
- `sweep1/`, `sweep1.log`, `sweep1_summary.txt`: the final agent.
- `sweep2_double_time/`, `sweep2_double_time.log`, `fast_machine/`: the
  double-time run.
- `make_e2.py`, `e2/student_agent.py`: the E2 test agent.
- `e2_vs_ab/`, `e2_vs_ab.log`: E2 against alpha-beta. E2 against MCTS is in
  experiments/official_b/e2_vs_mcts/.
- `e2_validate.txt`, `e2_random_grading.jsonl`, `.txt`: E2 safety checks.
- `run_e2_tests.sh`, `e2_run.log`: the script that ran all E2 tests.
