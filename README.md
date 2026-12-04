# Goblet Gobblers: Search Under a Two-Second Budget

**COMP 424 · McGill University**

A game-playing agent for the course's 4 × 4 Goblet Gobblers environment. The project combines alpha-beta search with efficient state computations to make decisions within a two-second move limit.

## Final agent

**B190** uses iterative-deepening negamax, alpha-beta pruning, preferred-move ordering, a 50,000-entry transposition table with obstacle-preserving symmetry, and E1 evaluation. Exact stack and win-mask tables accelerate rule computations. The nominal budget is **1.9 seconds**, with a **0.05-second internal reserve**. The agent uses no position book.

The complete submission implementation is [agents/student_agent.py](agents/student_agent.py). Read the [design](docs/design.md) for state representation, evaluation, search, and time management.

## Results

The budget-study measurements for the final B190 source are:

| Final B190 measurement | Result |
|---|---:|
| Against B160 | 8 wins / 36 draws / 4 losses |
| Against local AB | 36 wins / 11 draws / 1 loss |
| Recorded calls | 3,736 |
| Maximum observed step time | 1.857615 s |
| Observed timing or technical failures | 0 |

The [results page](results/README.md) explains the comparisons, uncertainty, and final choice. Its three CSV files contain B190's budget-study game outcomes, fixed-position calls, and in-game calls. Local AB is the comparison opponent used in these measurements; it differs from the supplied course AlphaBeta agent.

A separate [course-baseline check](results/README.md#course-baseline-check) was reported as PASS on December 3, 2026: 3 wins against random, and 10 wins / 10 draws / 0 losses against the supplied AlphaBeta (75% score). That section records the posted terminal summary and its source scope; it is separate from the budget-study CSVs.

## Run

Use Python 3.11 and the supplied requirements. From the repository root:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python validate_submission.py agents/student_agent.py
python simulator.py --player_1 student_agent --player_2 agents/alphabeta_agent.py --autoplay --autoplay_runs 2 --strict
```

Autoplay swaps seats within each pair. This example runs one pair; use more pairs for evaluation. Other opponents are `random_agent`, `greedy_agent`, `agents/mcts_agent.py`, and [baselines/ab_baseline_agent.py](baselines/ab_baseline_agent.py), the local AB used in the reported study. Pass the latter two as file paths.

## Project contents

| Location | Purpose |
|---|---|
| [Final agent](agents/student_agent.py) | Self-contained submission code |
| [Design](docs/design.md) | How the agent works |
| [Results](results/README.md) | Report-ready findings and final-agent data |
| Root framework and supplied agents | Course simulator, rules, validator, and comparison opponents |

## Course submission

Complete `authors.yaml` with all three team members. Submit it and `student_agent.py` separately, without compression. Submit the report as `final_report.pdf`, following the teacher's five sections: Executive summary, Agent design, Quantitative analysis, Strengths and limitations, and Future improvements. Provide the repository link and the commit matching the submitted agent.

The author file still contains placeholders, and the final report is not included. Before submitting, the full validator must print `RESULT: PASS` in the prescribed Python 3.11 environment. Course instructions are available in the [instructor repository](https://github.com/Amik-TJ/comp-424-final-project).
