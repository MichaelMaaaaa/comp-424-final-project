#!/bin/bash
# E2 test chain: waits for the baseline tests in experiments/official_b to finish, then tests
# the E2 copy of the agent the same way as the current agent, one run at a time:
#   96 games against the alpha-beta baseline (every start configuration, both seats)
#   96 games against the MCTS baseline
#   the validator, and the grading command against random_agent (100 games)
set -u -o pipefail
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
D=experiments/official_ab
E2=$D/e2/student_agent.py

until grep -q "ALL DONE" experiments/official_b/run.log 2>/dev/null; do sleep 30; done
echo "$(date '+%H:%M') E2 against alpha-beta"
$PY $D/play_all_configs.py --out $D/e2_vs_ab --agent $E2 > $D/e2_vs_ab.log 2>&1
echo "$(date '+%H:%M') exit $?; E2 against MCTS"
$PY $D/play_all_configs.py --out experiments/official_b/e2_vs_mcts --agent $E2 \
    --baseline agents/mcts_agent.py > experiments/official_b/e2_vs_mcts.log 2>&1
echo "$(date '+%H:%M') exit $?; E2 validator"
$PY validate_submission.py $E2 2>&1 | sed "s|$PWD/||" > $D/e2_validate.txt
echo "$(date '+%H:%M') exit $?; E2 random grading command"
rm -f $D/e2_random_grading.jsonl
$PY simulator.py --player_1 random_agent --player_2 $E2 --autoplay --strict \
    --json $D/e2_random_grading.jsonl 2>&1 | grep -v '^EXP_STEP' > $D/e2_random_grading.txt
echo "$(date '+%H:%M') exit $?"
echo ALL DONE
