# Course baselines: validator, random, greedy and MCTS

The course released its grading baselines on 2026-11-28 (course repository,
commit d2bfba5): random_agent and greedy_agent from the starter code, and the
new agents/mcts_agent.py and agents/alphabeta_agent.py. The alpha-beta results
are in experiments/official_ab. Our .gitignore keeps the two new agents out of
this repository; to run these tests, copy them from the course repository:

    git fetch upstream
    git show upstream/main:agents/mcts_agent.py > agents/mcts_agent.py
    git show upstream/main:agents/alphabeta_agent.py > agents/alphabeta_agent.py

## Results

Final agent (agents/student_agent.py at a8cae64), `--strict`, on this laptop
(i5-3230M):

| Test | Games | W/D/L | Mean plies | Our slowest step |
|---|---|---|---|---|
| validate_submission.py, course version (5 MB limit) | 4 vs random | PASS | - | 1.55 s |
| grading command against random_agent | 100 | 100/0/0 | 12.0 | 1.55 s |
| greedy_agent | 100 | 100/0/0 | 26.8 | 1.55 s |
| MCTS, all 48 start configurations, both seats | 96 | 89/7/0 (96.4%) | 45.6 | 1.55 s |

No strikes, timeouts or forfeits. The MCTS baseline (UCT, 500 simulations
with random rollouts per move, always plays an immediate win) never reached
its 1.5 s cap here (slowest move 0.13 s), so it played at full strength, as
it will on the tournament machine. All 7 draws reached the 100-ply cap.

## Files

- `validate_official.txt`: the course's latest validate_submission.py; the
  repository's copy differs only in the size limit (2 MB instead of 5 MB).
- `random_grading.jsonl`, `.txt`: the grading command
  `python simulator.py --player_1 random_agent --player_2 student_agent --autoplay --strict`
  with `--json` added.
- `greedy.jsonl`, `.txt`: the same command with greedy_agent.
- `mcts_sweep/`: one pair per start configuration (.jsonl and .txt each);
  `mcts_summary.txt` from experiments/official_ab/summarize.py.
- `run_b_tests.sh`: runs all of the above (about 70 min).
- `e2_vs_mcts/`: the same MCTS test for the E2 candidate (see
  experiments/official_ab/README.md).
