# Report notes: position book and baseline experiments

Draft material for the report (Agent design §2, Quantitative analysis §3,
Strengths and limitations §4). Numbers marked TODO are filled in once the
runs finish. Keep measured results and predictions separate.

## 1. Position book: lookup and export (Agent design)

**Purpose.** The book replaces online search in positions that were analysed
offline with a longer budget (10 s instead of 1.6 s). A hit returns in well
under 0.2 s; a miss falls through to iterative-deepening alpha-beta with the
same deadline, so the book can only save time, never cost it.

**Canonical keys.** A position and its rotations/reflections have the same
game value, so the book stores one entry per symmetry class. For each of the
8 transforms of the square (dihedral group D4: 4 rotations, 4 reflections),
the board stacks and obstacle are moved and the full state is encoded as a
56-value tuple: 48 board slots (16 cells × 3 sizes, covered pieces included),
both reserves (2 × 3), player to move, and ply. The lexicographically smallest
encoding is the canonical key; ties go to the first transform in a fixed
order. Reserves, sizes, player and ply are unaffected by the transform.
This matches agents/symmetry.py exactly, which the offline pipeline used.

**Why ply is in the key.** The terminal utility uses absolute ply (earlier
wins score higher) and the 100-ply cap makes the same board at different
plies genuinely different positions, so keys match only at the same ply.

**Storage.** Each slot, reserve count and player fits in 2 bits and ply in
7 bits: 55 × 2 + 7 = 117 bits → 15 bytes per key. A move is packed as
(source + 1) × 48 + destination × 3 + size (source = −1 for a reserve
placement), which is below 816 → 2 bytes. Entries (17 bytes) are
concatenated, zlib-compressed, base64-encoded and embedded in
student_agent.py, since the submission must be one file under 2 MB with no
file access. The book is decoded once per process at agent construction.

**Lookup.** At each step: canonicalize the current state (8 encodings),
look up the packed key, map the stored canonical move back with the inverse
of the query's transform, and return it only if it is in the current legal
move list. Any miss or invalid entry falls through to search.

**Export (export_book.py).** Takes entries accepted by screening, sorts them
by decreasing occurrence count, then decreasing completed depth, then
increasing key (as in the design), and keeps the longest prefix whose
submission file stays under 1.95 MB (binary search on the prefix length).
It then decodes the written book and checks every entry from all 8
orientations against agents/symmetry.py: same canonical key and transform,
and the lookup returns the expected legal move.

**Book size.** 48 self-play games gave 4550 unique canonical positions;
the first 600 (plies 0-14) were analysed, 486 accepted and embedded.

## 2. Experiment setup (Quantitative analysis)

- Harness: `simulator.py --autoplay --strict`, i.e. each agent in its own
  process under the tournament time and memory limits. Games are played in
  pairs with the same start configuration and seats swapped, so first-move
  advantage cancels within each pair.
- Opponents: `random_agent`, `greedy_agent` (one-ply: wins if possible,
  avoids immediate losses), and our local alpha-beta baseline
  (baselines/ab_baseline_agent.py, below).
- Hardware: Intel Core i5-3230M (2 cores, 2.6 GHz), Python 3.11.18,
  NumPy 1.26.4. Timed agents reach shallower depths on slower machines, so
  results from different machines should be reported separately. Some runs
  shared the CPU with the offline book pipeline (TODO: mark which).
- Summaries: `python summarize_results.py experiments/*.jsonl` reports
  W/D/L, score (draw = 0.5), per-seat results, results by obstacle class
  (corner / edge / center) and removed size, step times, strikes, forfeits
  and peak memory. Search depth is not in the game records.

**Local alpha-beta baseline.** The course's "simple alpha-beta baseline with
heuristic evaluation" is not published, so we wrote a stand-in that shares
no code with our agent: minimax with alpha-beta pruning, iterative deepening
to at most 3 plies within 1.5 s, framework move order, no transposition
table. Evaluation counts open lines: a line containing top pieces of only one
player scores 1/10/100/1000 for 1/2/3/4 pieces; plus a small size term
(1/2/4). Using the framework's NumPy helpers it reaches depth 2 in about
0.65 s at the opening; depth 3 takes about 18 s, so it effectively plays at
depth 2. Sanity check: it beat greedy_agent 6/0/0 (3/3 per seat).

## 3. Results so far (measured)

Agent: alpha-beta from commit cc417fd, empty book.

| Opponent | Games | W/D/L | As P1 | As P2 | Mean plies | Max step | Strikes / forfeits |
|---|---|---|---|---|---|---|---|
| random_agent | 10 | 10/0/0 | 5/0/0 | 5/0/0 | 11.7 | 1.60 s | 0 / 0 |
| greedy_agent | 10 | 10/0/0 | 5/0/0 | 5/0/0 | 25.9 | 1.60 s | 0 / 0 |
| ab_baseline (local) | 20 | 4/16/0 | 2/8/0 | 2/8/0 | 86.5 | 1.61 s | 0 / 0 |

Peak memory 37–38 MB (limit 500 MB). Every step used the full 1.60 s
budget, leaving 0.4 s of the 2 s limit as margin. The ab_baseline run
shared the CPU with the offline book collection.

**Main finding: draws against alpha-beta.** Against the local baseline the
agent never lost but drew 16 of 20 games, all at the 100-ply cap (4 wins
ended by a line). By obstacle class: corner 0/8/0, edge 1/1/0, center
3/7/0; by removed size: S 2/6/0, M 0/4/0, L 2/6/0 (small samples).
Beating the course baseline is required for the 60% performance level, so
converting draws into wins is the priority. Hypothesis, not yet checked:
the evaluation (line degree + piece size) has no term for threats such as
three own top pieces in an open line, so neither side forces progress.

**Why the draws happen (replay of the 16 drawn games).** Both players use
up their reserves by ply 19-34 (two games: ply 97). From then on every move
is a board move (672 each, against 128 placements each), and the players
oscillate: one position recurs 11-19 times per game, typically a large
piece moved back and forth between two squares by each side. The rules have
no repetition draw, so these games run to the 100-ply cap. Neither agent
detects repetition, and with deterministic tie-breaking both keep choosing
the same moves. Candidate fixes: score a return to an earlier position of
the same game as a draw (0) in search, so the side that is ahead avoids it;
evaluation terms for three-in-a-line threats and uncoverable large pieces.

### Book vs no book (controlled)

Same opponent, same 10 seeds (428984-428993, both seats), --strict.

| Agent | W/D/L | As P1 | As P2 | Mean plies | Book hits |
|---|---|---|---|---|---|
| no book (cc417fd) | 4/16/0 | 2/8/0 | 2/8/0 | 86.5 | - |
| book, 486 entries (8bd710c) | 3/17/0 | 1/9/0 | 2/8/0 | 88.7 | 18 of 887 turns |

Book hits by ply: ply 0: 10/10, ply 1: 4/10, ply 2: 2/10, ply 3: 2/10,
ply 4 onward: 0. The difference of one win is within noise for 20 games.
Measured conclusion: the book is used only in the first two moves per side
and does not change results against this opponent; it does not address the
draws. Book build: 600 positions (plies 0-14) analysed at 10 s, 486
accepted, 114 rejected (all "unstable_move"); submission 31.9 KB.


### Repetition fix (controlled)

Change: the agent keeps every position of the current game (board,
reserves, side to move; with symmetric TT keys, the same obstacle-preserving
canonical form) and the search scores a child that returns to one of them as
a draw (0). The rules have no repetition draw; the change only stops the side
that is ahead from shuffling pieces until the 100-ply cap. 50 changed lines
in agents/student_agent.py (S4/E1/N, selected in step 6).

Same opponent and 10 seeds as above (428984-428993, both seats), --strict:

| Agent | W/D/L | Score | As P1 | As P2 | Mean plies | Draws at cap |
|---|---|---|---|---|---|---|
| S4/E1/N (3f05e02) | 8/12/0 | 70.0% | 5/10 | 3/10 | 70.2 | 12 |
| S4/E1/N + repetition | 13/7/0 | 82.5% | 4/10 | 9/10 | 60.4 | 7 |
| 486-book agent (8bd710c) | 3/17/0 | 57.5% | 1/10 | 2/10 | 88.7 | 17 |
| 486-book agent + repetition | 13/7/0 | 82.5% | 7/10 | 6/10 | 56.5 | 7 |

Paired by seed and seat: S4 6 better, 1 worse, 13 same (sign test p =
0.125); 486-book agent 11 better, 1 worse, 8 same (p = 0.006). With the fix,
S4 scored 10/0/0 against random_agent and greedy_agent (seeds 317747 and
549548, as in the earlier runs); the 486-book version drew one greedy game,
which had no repeated positions. At the first repeated position of each old
drawn game (17 positions), S4 without the fix also repeated in 17, with the
fix in 5.

Logs: experiments/s4_vs_ab_baseline, s4_repfix_*, book486_repfix_*. In
s4_repfix_vs_ab_baseline, game 9 (seed 428988, student as P1) was in progress
when the laptop suspended (01:02-02:27); its one strike and 2.73 s step come
from the suspend. It was replayed in s4_repfix_rerun_vs_ab_baseline: same
result (draw at 100 plies), no strikes, max step 1.55 s.

### Full book (controlled)

Question: would a book built from every collected position help the final
agent (S4/E1/N + repetition, a8cae64)? All 4,550 distinct positions from the
48 self-play games (plies 0-99) were searched for 10 s each by the final
agent's own search and evaluation. A position is kept unless its move is
illegal, loses at once or allows an immediate winning reply: 4,548 entries
(2 rejected, both for an immediate winning reply). Unlike the 486-entry book,
positions whose last two depths disagree are kept (1,356). Direct mode with
symmetric lookup; every entry checked from all 8 orientations; test agent
110,800 bytes, validator PASS, max step 1.55 s.

Same opponent and 20 games as above, --strict:

| Agent | W/D/L | Score | As P1 | As P2 | Mean plies | Draws at cap | Book hits |
|---|---|---|---|---|---|---|---|
| S4/E1/N + repetition (a8cae64) | 13/7/0 | 82.5% | 4/10 | 9/10 | 60.4 | 7 | - |
| + full book, 4,548 entries | 12/8/0 | 80.0% | 4/10 | 8/10 | 58.7 | 8 | 35 of 589 turns |

Paired by seed and seat: 1 better, 2 worse, 17 same (sign test p = 1.0).
Book hits by ply: ply 0: 10/10, ply 1: 10/10, ply 2: 10/10, ply 3: 5/10,
ply 4 onward: 0. More entries raised the hit rate in the first two moves but
not the reach: as with the 486-entry book (18 of 887 turns), no game reached
a collected position after ply 3.

Where the book changed play (experiments/full_book/changes.txt): 7 games were
identical; 4 diverged later through timing (3 at a move of the baseline, 1 at
one of ours) with unchanged results; in 9 a book move was the first
difference, all at plies 0-3. Of those 9 book moves, 2 are mirror images of
the agent's own move (the same position under a symmetry that keeps the
obstacle in place), 5 have exactly the same root score as the agent's own
move both at the in-game depth (3) and at the depth the book's search reached
(4 or 5), and 2 (seeds 428985 and 428991, student as P2, ply 3) are a depth-4
preference over a depth-3 tie. Changed results: the two mirror-image games
went one each way (draw to win, win to draw); of the two depth-4 preferences,
one turned a win into a draw and the other stayed a draw.

Conclusion: the limit is reach, not move quality. Games leave the collected
positions after each side's second move, and up to then the 1.55 s search
plays a move that the book's deeper search scores the same in 7 of 9 cases.
That the two mirror-image openings changed results shows that single game
results also depend on orientation-dependent tie-breaking. The final agent
keeps no book (mode N, as selected in step 6). Files: experiments/full_book/
(README.md).

## 4. Limitations (Strengths and limitations)

- **Coverage.** Book positions come only from our own self-play, one game
  per start configuration. Opponents that deviate early leave the book after
  one or two moves, so most hits are expected in the opening. Measured:
  the 486-entry book was used on 18 of 887 turns, the book of all 4,548
  collected positions on 35 of 589; neither was used after ply 3 (see
  "Full book (controlled)").
- **Quality.** Entries are screened (completed depth ≥ 3, same move at the
  last two depths, no immediate loss or immediate winning reply), which is a
  quality filter, not a proof of optimal play.
- **Staleness.** The book reflects the evaluation and rules at build time;
  any change to evaluation weights requires rebuilding it.
- **Baseline uncertainty.** Our stand-in baseline may be weaker or stronger
  than the course's; results against it are an estimate of the 60% level,
  not a guarantee.
