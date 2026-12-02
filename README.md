# Goblet Gobblers — COMP 424 Final Project

**Current deployment: B190, nominal 1.9-second budget, with S4/E1/N search, repetition handling and the selected exact LUT optimizations (no position book).**

- [Time-budget experiment and B190 deployment](results/budget_study/RESULTS.md): 1,605 fixed-position calls, 432 games, and the explicit maintainer choice of the tested 1.9-second artifact.
- [Deployment identity](results/budget_study/deployment.json), [original formal summary](results/budget_study/summary.json), and [original automated decision](results/budget_study/formal_decision.json).
- [Earlier LUT experiment results](results/lut_study/RESULTS.md): the 48-configuration screen, independent confirmation panel, table construction, and 144-game evaluation at 1.6 seconds.
- [LUT performance comparisons](results/lut_study/performance.csv), [individual game results](results/lut_study/games.csv), and [original machine-readable summary](results/lut_study/summary.json).
- [Historical experiment results (Steps 0–6)](results/RESULTS.md) and [historical aggregate game scores](results/game_results.csv).
- `agents/student_agent.py`: copied byte for byte from `artifacts/B190/student_agent.py` in `COMP424_Budget_Results_formal_v3.zip`. It retains the LUT configuration `T1_Wlut_Carithmetic_Adelta_Slut` and uses the exact budget variant measured in the formal campaign.
- `baselines/ab_baseline_agent.py`: the team's local alpha-beta comparison opponent, not the official hidden opponent.

The earlier LUT confirmation measured **2.285× fixed-depth speedup** over its frozen BASE and **+0.775 mean completed depth** under the same time budget. The later budget study measured B190 at **8W / 36D / 4L** against B160, with no observed technical failures and a maximum agent time of **1.857615 seconds**. The maintainer explicitly selected B190 after reviewing the results. The original conservative automated rule retained B160; that output is preserved unchanged. This deployment choice does not establish statistically conclusive superiority. See the [budget results](results/budget_study/RESULTS.md) for both decisions and their scope.

## Run locally

Use Python 3.11 and the supplied dependencies. The formal LUT and budget runs used Python 3.11.5 and NumPy 1.26.4.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python validate_submission.py agents/student_agent.py --static_only
python simulator.py --player_1 student_agent --player_2 greedy_agent --strict --seed 42
```

The original game framework is unchanged. The selected agent is self-contained: all tables are embedded in `student_agent.py`, with no runtime file reads or dependency on the experiment package. To submit to the course, complete `authors.yaml` with the actual team details and follow the course submission instructions for `student_agent.py` and `authors.yaml`.

## Artifact and experiment scope

The current B190 agent is **193,721 bytes**, SHA-256 `532433072522a736633a8815dcb47847b6e7e1dbe7ba03d6dec9f9232b54b039`. Its nominal budget is **1.9 seconds**, with the unchanged **0.05-second reserve** and a cooperative deadline **1.85 seconds after step entry**; the referee limit remains 2 seconds. Its constructor ceiling remains 2.0 seconds, exactly as in the tested B190 artifact; the configured budget is 1.9 seconds.

The budget study's B160 anchor is the prior 193,721-byte LUT selection, SHA-256 `3250cb9a28a5dab147a0314368f432ac13a90ca98792fb239111be775ef601e0`. The LUT study's older frozen BASE is a separate 49,275-byte S4/E1/N implementation. Source hashes identify these versions; the preserved telemetry label `S4_E1_N` alone does not distinguish them. B190 changes only three source lines relative to B160: the explicit step budget and the constructor ceiling/check message. Search, LUTs, evaluation, repetition handling, telemetry and the no-book setting are unchanged.

Earlier experiment directories and results retain their historical scope. The LUT campaign used disjoint SCREEN, CONFIRM, and GAMES configurations within that campaign; it does not establish that these configurations were never used in earlier project work, or complete the original Steps 0–6 study's pending Step 7 by implication.

The results folders contain summaries and audited CSVs. The budget folder includes all 432 game rows, 1,605 timed-position rows and 30,115 attempted-step rows; full sealed checkpoints, logs, all budget artifacts, the frozen request, verification code and launchers remain in `COMP424_Budget_Results_formal_v3.zip`. Full LUT measurements, game traces, table-generation code, verification fixtures, and launchers remain in `COMP424_LUT_results.zip`. The earlier Steps 0–6 archive is `COMP424_Step0-6_Full_Results.zip`. This repository is not a complete reproduction package for those campaigns. Historical modular builders and internal-API tests target earlier implementations; see the [verification scope](results/lut_study/RESULTS.md#verification-and-reproduction-scope) before using them to validate or regenerate the current artifact.
