# Goblet Gobblers: Search Under a Two-Second Budget

**COMP 424 · McGill University**

A game-playing agent for the course's 4 × 4 Goblet Gobblers environment. The project combines alpha-beta search with efficient state computations to make decisions within a two-second move limit.

## Final agent

Our final agent uses negamax with alpha-beta pruning and iterative deepening, searches the preferred move first, and uses a 50,000-entry transposition table with symmetry reduction that preserves the obstacle. Its evaluation function is based on line counts and piece size. Precomputed stack and winning-line lookup tables accelerate rule computations. The nominal move budget is **1.9 s**, with a **50 ms internal reserve**. The agent uses no opening book.

The complete submission implementation is [agents/student_agent.py](agents/student_agent.py). Read the [design](docs/design.md) for state representation, evaluation, search, and time management.

## Results

The time-budget study measured the final agent as follows:

| Final-agent measurement | Result |
|---|---:|
| Against our agent with a 1.6 s budget | 8 wins / 36 draws / 4 losses |
| Against the local alpha-beta baseline | 36 wins / 11 draws / 1 loss |
| Move-selection calls | 3,736 |
| Maximum observed move time | 1.857615 s |
| Observed timing or technical failures | 0 |

The [results page](results/README.md) explains the comparisons, uncertainty, and final choice. Its three CSV files contain the final agent's time-budget study game outcomes, fixed-position calls, and in-game calls. Move time measures a complete `step()` call. The local alpha-beta baseline searches at most 3 plies with a 1.5 s budget; it differs from the course alpha-beta baseline, which searches to depth 2.

A separate [course-baseline check](results/README.md#course-baseline-check) was reported as PASS on December 3, 2026: 3 wins against the random baseline, and 10 wins / 10 draws / 0 losses against the course alpha-beta baseline (75.0% score). The course-baseline results are taken from the team's terminal summary. The accompanying CSV files contain the separate time-budget study.

## Run

Use Python 3.11 and the supplied requirements. From the repository root:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python validate_submission.py agents/student_agent.py
python simulator.py --player_1 student_agent --player_2 agents/alphabeta_agent.py --autoplay --autoplay_runs 2 --strict
```

Autoplay swaps seats within each pair. This example runs one pair; use more pairs for evaluation. Other opponents are `random_agent`, `greedy_agent`, `agents/mcts_agent.py`, and [baselines/ab_baseline_agent.py](baselines/ab_baseline_agent.py), the local alpha-beta baseline used in the reported study. Pass the latter two as file paths.

## Project contents

| Location | Purpose |
|---|---|
| [Final agent](agents/student_agent.py) | Self-contained submission code |
| [Design](docs/design.md) | How the agent works |
| [Results](results/README.md) | Experimental results and data |
| Root framework and supplied agents | Course simulator, rules, validator, and comparison opponents |

## Course submission

Team information is listed in `authors.yaml`. Submit it and `student_agent.py` separately, without compression. Submit the report as `final_report.pdf`, following the teacher's five sections: Executive summary, Agent design, Quantitative analysis, Strengths and limitations, and Future improvements. Provide the repository link and the commit matching the submitted agent.

Course instructions are available in the [instructor repository](https://github.com/Amik-TJ/comp-424-final-project).
