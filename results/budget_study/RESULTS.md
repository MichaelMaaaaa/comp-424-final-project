# Time-budget study and final B190 deployment

**Current repository deployment: B190, nominal 1.9 seconds.** The maintainer explicitly selected this version after reviewing the completed five-budget experiment. The repository's [student agent](../../agents/student_agent.py) is copied byte for byte from the tested `artifacts/B190/student_agent.py` in the full results archive.

The experiment's original conservative automated rule retained **B160**. That historical output is preserved unchanged in [formal_decision.json](formal_decision.json) and [summary.json](summary.json). The final maintainer deployment is recorded separately in [deployment.json](deployment.json). Choosing B190 is an engineering decision under uncertainty; the results do not establish statistically conclusive superiority or a globally optimal budget.

## Deployed artifact

| Item | Value |
|---|---|
| Deployment | **B190** |
| Repository path | `agents/student_agent.py` |
| Nominal budget | **1.9 seconds** |
| Unchanged internal reserve | **0.05 seconds** |
| Cooperative deadline | **1.85 seconds after public `step()` entry** |
| Referee soft limit | Strictly more than **2.0 seconds** causes a strike |
| Source size | **193,721 bytes** |
| Source SHA-256 | `532433072522a736633a8815dcb47847b6e7e1dbe7ba03d6dec9f9232b54b039` |
| Exact measured source | `COMP424_Budget_Study/artifacts/B190/student_agent.py` in the results archive |
| Underlying LUT configuration | `T1_Wlut_Carithmetic_Adelta_Slut` |
| Position book | Disabled |

The B160 anchor is the earlier LUT selection, SHA-256 `3250cb9a28a5dab147a0314368f432ac13a90ca98792fb239111be775ef601e0`. B190 differs from it on exactly three source lines: the explicit `step_budget` becomes 1.9, and the constructor's allowed ceiling and matching error text become 2.0. The ceiling is a validity check, not the configured budget. Preserve all three tested changes: replacing the ceiling with 1.9, changing the historical telemetry label, or removing telemetry would produce a different artifact.

Search, evaluation, LUT contents, move ordering, transposition-table policy, repetition handling and the 50 ms reserve are unchanged. The cooperative deadline is not a hard cap on the complete step; measured durations include final processing and telemetry output. The old `S4_E1_N` telemetry label is retained; source hashes distinguish the budget variants.

## Study identity and committed evidence

| Item | Value |
|---|---|
| Full results archive | `COMP424_Budget_Results_formal_v3.zip` |
| Archive SHA-256 | `200cd3ffaa79cf6087b79e082d73550e012ff194ab70daea76237e269a00c087` |
| Run | `runs/formal_v3` |
| Request ID | `3d6d582944fa3834d729368b664e29407a04ec8e9ac325719c0d9fd77c805dbf` |
| Slurm job / node | `28312032` / `rc31901` |
| Formal runtime | Python **3.11.5**, NumPy **1.26.4**, AMD EPYC 9654 |
| Parallelism | Four pinned workers; numerical-library thread limits all 1 |
| Coverage | **107 root blocks, 1,605 root calls, 432 games, 30,115 game attempts** |
| Verification | Complete formal evidence; no missing tasks, invalid replay tasks or common-depth equivalence failures |

| Repository file | Contents |
|---|---|
| [summary.json](summary.json) | Original complete formal summary, copied unchanged |
| [formal_decision.json](formal_decision.json) | Original `decision.json`, copied unchanged under an explicit historical name |
| [games.csv](games.csv) | All 432 games: configurations, seats, outcomes, endings and strikes |
| [timed_positions.csv](timed_positions.csv) | All 1,605 fixed-position calls |
| [attempts.csv](attempts.csv) | All 30,115 game attempts, including LOCAL_AB calls |
| [deployment.json](deployment.json) | Explicit B190 maintainer decision and exact deployed source identity |
| [provenance.json](provenance.json) | Input/archive identities, copied-file hashes and packaging verification scope |

The five original JSON/CSV exports are byte-identical to their formal-run sources. They are retained evidence, not new experiments. Full sealed checkpoints, original logs, every budget artifact, the corpus, preflight, request, verifier, tests and launchers remain in the full results archive. This compact repository folder alone is not a complete reproduction package. In the full archive, `runs/formal_v3/selected/student_agent.py` is the original automatic B160 selection; the deployed B190 comes from `artifacts/B190/student_agent.py` instead.

## Controlled comparison

Only the nominal step budget varies: 1.6, 1.7, 1.8, 1.9 or 2.0 seconds. All candidates retain the same 50 ms reserve. The unchanged referee uses a 2-second soft limit, 10-second hard limit, 30-second initialization limit, three forgiven strikes, a 100-ply game cap, movement enabled and win length 4.

- **Fixed positions:** 107 archived roots over 24 configurations, five budgets and three repeats. Each call starts with a fresh agent/TT and identical reconstructed actor history and call count. The 105 early/middle/late roots are primary; two near-cap roots are supplemental. Values agree at every compared common completed depth.
- **Games:** 24 other configurations, both seats. Four challengers against B160 give 192 games; all five candidates against LOCAL_AB give 240 games. Every configuration/matchup has both seats. These panels are disjoint within this campaign, but were used in earlier project work.
- **Opponent:** LOCAL_AB is the team's supplied local depth-3, 1.5-second alpha-beta proxy. It is not the course's official grading baseline.
- **Inference:** both seats stay in one configuration cluster. Confidence intervals use 5,000 cluster-bootstrap resamples, seed 2026120204. Standalone scores use ordinary 95% intervals; the four challenger comparisons use adjusted 98.75% intervals. Repeated roots and moves within a game are not independent experimental units.

## Playing-strength observations

Scores are `(wins + 0.5 * draws) / games`. Each row below contains 48 direct games against B160, with results from the challenger's perspective. Gain is direct score minus 0.5.

| Challenger | Direct W / D / L | Direct score | Gain | Adjusted 98.75% gain interval |
|---|---|---:|---:|---|
| B170 | 5 / 38 / 5 | 0.500000 | 0.000000 | [-0.039128, 0.041667] |
| B180 | 7 / 37 / 4 | 0.531250 | 0.031250 | [-0.031250, 0.104167] |
| **B190** | **8 / 36 / 4** | **0.541667** | **0.041667** | **[-0.020833, 0.114583]** |
| B200 | 6 / 37 / 5 | 0.510417 | 0.010417 | [-0.052083, 0.072917] |

B190 has the highest direct point estimate. All adjusted intervals include zero, and even the ordinary 95% direct-score intervals include 0.5. Of 192 direct games, 148 are draws at the 100-ply cap. Only 2, 4, 5 and 5 configuration pairs have nonzero net direct gain for B170, B180, B190 and B200 respectively. The evidence has limited precision for nearby budgets.

The common-opponent panel contains 48 games per candidate:

| Candidate | W / D / L vs LOCAL_AB | Score | Paired score difference vs B160 | Adjusted difference interval |
|---|---|---:|---:|---|
| B160 | 37 / 11 / 0 | 0.885417 | Reference | Reference |
| B170 | 38 / 9 / 1 | 0.885417 | 0.000000 | [-0.083333, 0.072917] |
| B180 | 40 / 7 / 1 | 0.906250 | 0.020833 | [-0.072917, 0.104167] |
| **B190** | **36 / 11 / 1** | **0.864583** | **-0.020833** | **[-0.114583, 0.072917]** |
| B200 | 37 / 10 / 1 | 0.875000 | -0.010417 | [-0.114583, 0.093750] |

B180 leads this secondary point estimate. Every challenger difference interval includes zero; the proxy results do not establish superiority or noninferiority. No direct B180-versus-B190 matchup was run. The B190 deployment does not omit its less favorable proxy point estimate.

## Search progress

The primary mean averages repeats within root, roots within observed phase, phases within configuration, and then configurations equally. The near-cap roots are supplemental.

| Candidate | Mean completed depth | Paired gain vs B160 | Adjusted gain interval |
|---|---:|---:|---|
| B160 | 4.569444 | Reference | Reference |
| B170 | 4.618056 | 0.048611 | [0.013889, 0.086806] |
| B180 | 4.670139 | 0.100694 | [0.048611, 0.156250] |
| **B190** | **4.680556** | **0.111111** | **[0.055556, 0.169293]** |
| B200 | 4.700231 | 0.130787 | [0.075231, 0.186343] |

The larger budgets measurably increase completed depth on this corpus. That does not imply a guaranteed improvement in move quality or game outcomes. Fresh-root measurements exclude disposal of the previous turn's TT; the full-game panel includes continuing-agent costs.

## Timing and observed safety

The root elapsed time and full-precision game agent time cover the public `step()` call. Referee wall time is a separate diagnostic. Minimum headroom below is `2.0 - max(root elapsed, game agent time)`.

| Candidate | Root calls | Game calls | Max root time (s) | Max game agent time (s) | Minimum headroom (ms) | Technical failures / strikes |
|---|---:|---:|---:|---:|---:|---:|
| B160 | 321 | 9,743 | 1.559535 | 1.568709 | 431.291 | 0 |
| B170 | 321 | 3,444 | 1.658836 | 1.661535 | 338.465 | 0 |
| B180 | 321 | 3,374 | 1.752924 | 1.755021 | 244.979 | 0 |
| **B190** | **321** | **3,415** | **1.856621** | **1.857615** | **142.385** | **0** |
| B200 | 321 | 3,415 | 1.956055 | 1.959725 | 40.275 | 0 |

All five candidates passed the prespecified observed 20 ms headroom criterion, with zero soft strikes, hard timeouts, illegal actions, crashes, initialization failures or unusable traces. B190 supplied **3,736 measured calls** in total and appeared in **96 games**. B160 appears in more games because it is also the shared direct opponent. Candidate totals are 23,391 game calls plus 1,605 root calls = 24,996 calls. LOCAL_AB adds 6,724 game calls, giving 31,720 total measured calls across both panels.

The validator's 1.8-second warning threshold is not a referee strike. B190 exceeded 1.8 seconds in 318 root calls and 3,283 game calls, but none exceeded 2 seconds. LOCAL_AB had 714 very small overruns of its own 1.5-second nominal budget and no referee strikes. No candidate exceeded its nominal budget. Observed safety on the recorded machine is not a guarantee on another machine or unseen workload.

## Original rule and final maintainer decision

The frozen automated rule required complete valid formal evidence, a safe B160 anchor, zero own technical failures, at least 20 ms observed headroom, a direct score gain of at least 0.05 with an adjusted lower confidence bound above zero, nonnegative paired depth gain, and no clearly negative common-opponent difference. None of the challengers passed both direct-strength gates, so its output remains **B160 / retain_anchor** with no qualifying challenger. B200 was the highest observed safety-eligible budget.

After reviewing that output and the complete measurements, the maintainer explicitly chose **B190 / 1.9 seconds** for deployment on December 2, 2026. Relevant observations are its highest direct score point estimate, increased completed depth, 3,736 calls without a timing or technical failure, and 142 ms minimum observed headroom. This is a post-experiment deployment choice accepting uncertainty, not a rewritten automatic outcome. All formal confidence intervals, unfavorable secondary results and original decisions are preserved.

The source was copied from the measured B190 artifact with no subsequent code edits. No new experiment was performed by this repository update, and the former automatic B160 selected copy was not used as the deployment source.
