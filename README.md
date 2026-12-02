# Goblet Gobblers — COMP 424 Final Project

**Current development agent: S4/E1/N with repetition handling and the selected exact LUT optimizations (no position book).**

- [Current LUT experiment results](results/lut_study/RESULTS.md): the 48-configuration screen, independent confirmation panel, table construction, and 144-game evaluation.
- [LUT performance comparisons](results/lut_study/performance.csv), [individual game results](results/lut_study/games.csv), and [original machine-readable summary](results/lut_study/summary.json).
- [Historical experiment results (Steps 0–6)](results/RESULTS.md) and [historical aggregate game scores](results/game_results.csv).
- `agents/student_agent.py`: the exact confirmed artifact `T1_Wlut_Carithmetic_Adelta_Slut`, copied without modification from `runs/formal_review_v9/candidate/student_agent.py` in the separate LUT results archive.
- `baselines/ab_baseline_agent.py`: the team's local alpha-beta comparison opponent, not the official hidden opponent.

The LUT confirmation measured **2.285× fixed-depth speedup** over the frozen BASE and **+0.775 mean completed depth** under the same time budget. The game panel does not establish statistically conclusive playing-strength superiority. See the [current results](results/lut_study/RESULTS.md) for intervals and limitations.

## Run locally

Use Python 3.11 and the supplied dependencies. The formal LUT run used Python 3.11.5 and NumPy 1.26.4.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python validate_submission.py agents/student_agent.py --static_only
python simulator.py --player_1 student_agent --player_2 greedy_agent --strict --seed 42
```

The original game framework is unchanged. The selected agent is self-contained: all tables are embedded in `student_agent.py`, with no runtime file reads or dependency on the experiment package. To submit to the course, complete `authors.yaml` with the actual team details and follow the course submission instructions for `student_agent.py` and `authors.yaml`.

## Artifact and experiment scope

The current agent is **193,721 bytes**, SHA-256 `3250cb9a28a5dab147a0314368f432ac13a90ca98792fb239111be775ef601e0`. Its frozen BASE is the 49,275-byte S4/E1/N implementation with repetition handling; the historical Step 6 artifact has a different hash. Source hashes identify these versions; the legacy telemetry label `S4_E1_N` alone does not distinguish them.

Earlier experiment directories and results retain their historical scope. The LUT campaign used disjoint SCREEN, CONFIRM, and GAMES configurations within that campaign; it does not establish that these configurations were never used in earlier project work, or complete the original Steps 0–6 study's pending Step 7 by implication.

The new results folder contains summaries and compact audited CSVs. Full LUT measurements, game traces, table-generation code, verification fixtures, and launchers remain in the separate `COMP424_LUT_results.zip` archive. The earlier Steps 0–6 archive is `COMP424_Step0-6_Full_Results.zip`. This repository is not a complete reproduction package for those campaigns. Historical modular builders and internal-API tests target earlier implementations; see the [verification scope](results/lut_study/RESULTS.md#verification-and-reproduction-scope) before using them to validate or regenerate the current artifact.
