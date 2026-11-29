# Goblet Gobblers — COMP 424 Final Project

**Selected development agent: S4/E1/N (no position book).**

- [Experiment results (Steps 0–6)](results/RESULTS.md): all main comparisons and selection decisions.
- [Game scores](results/game_results.csv): aggregate formal panels.
- `agents/student_agent.py`: the exact self-contained agent selected in Step 6.
- `baselines/ab_baseline_agent.py`: the team's local alpha-beta comparison opponent, not the official hidden opponent.

## Run locally

Use Python 3.11 and the supplied dependencies.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python validate_submission.py agents/student_agent.py --static_only
python simulator.py --player_1 student_agent --player_2 greedy_agent --strict --seed 42
```

The original game framework is unchanged. To submit to the course, complete `authors.yaml` with the actual team details and follow the course submission instructions for `student_agent.py` and `authors.yaml`.

## Scope

Steps 0–6 are development experiments; held-out T has not been used. Step 7 final testing remains pending. Only the selected runnable agent, framework, local opponent, and aggregate results are included here. Raw measurements, game trajectories, historical code, book providers, cluster launchers, and checkpoints are retained in the separate `COMP424_Step0-6_Full_Results.zip` archive, not in this lightweight repository. Do not treat this repository alone as a full experiment-reproduction package.
