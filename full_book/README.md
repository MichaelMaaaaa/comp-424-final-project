# Full position book test

Would a book built from every collected position help the final agent? No.

Same 20 games as the no-book run (baselines/ab_baseline_agent.py, seeds
428984-428993, both seats, `--strict`):

| Agent | W/D/L | Score | Mean plies | Book used |
|---|---|---|---|---|
| final agent, no book (a8cae64) | 13/7/0 | 82.5% | 60.4 | - |
| same agent + full book (4,548 entries) | 12/8/0 | 80.0% | 58.7 | 35 of 589 turns, plies 0-3 only |

Paired by seed and seat: 1 better, 2 worse, 17 same (sign test p = 1.0).
The submitted agent (agents/student_agent.py) keeps no book. Interpretation:
notes/report_notes.md, section "Full book (controlled)".

## How it was made

1. `analyze_full.py`: each of the 4,550 distinct positions collected from
   the 48 self-play games is searched for 10 s with the final agent's own
   search and evaluation, two positions at a time. The positions file
   (book_data/collected_positions.json, from collect_positions.py, 13 MB) is
   not committed. Output: `analysis.jsonl` (position key, count, depth
   reached, best move and value at each depth).
2. `build_full_book.py`: keeps every position whose move is legal, does not
   lose at once and does not allow an immediate winning reply (2 rejected,
   both for the last reason). Each entry is stored under its canonical key.
   The book is embedded in a copy of the final agent in direct mode (a
   matching position plays the stored move), and every entry is checked from
   all 8 orientations. Output: `agent/student_agent.py`, `book_full.json`,
   `build.txt`.
3. `validate_submission.py` on the test agent: `validate.txt` (PASS, max
   step 1.55 s).
4. The 20 games: `fullbook_vs_ab.jsonl`, `fullbook_vs_ab.txt`.
5. `summarize_full.py`: `SUMMARY.txt`. `explain_changes.py`: `changes.txt`,
   the first difference of each game from the no-book game and, for book
   moves, whether the move is a mirror image of the agent's own move, an
   exact tie with it, or a deeper-search preference.

`run_full_book.sh` runs all steps (about 6.5 h on two cores, almost all of it
the analysis, which resumes if interrupted). Rebuilding from `analysis.jsonl`
and agents/student_agent.py at a8cae64 gives a byte-identical agent and book.
The games were played from a local build folder; the logs are relabeled to
the committed path of the same file.
