#!/bin/bash
# Final agent against the course's other baselines, under --strict:
#   random_agent: the grading command (100 games, 50 pairs), with a JSON log added
#   greedy_agent: the same command with greedy_agent (100 games), run alongside it
#   agents/mcts_agent.py (course repository, 500 simulations per move): one pair for
#     each of the 48 start configurations (96 games), two pairs at a time
set -u -o pipefail
cd "$(dirname "$0")/../.."
D=experiments/official_b
PY=.venv/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p $D
echo "$(date '+%H:%M') random and greedy"
run() {  # opponent, name
    rm -f $D/$2.jsonl
    $PY simulator.py --player_1 $1 --player_2 student_agent --autoplay --strict --json $D/$2.jsonl 2>&1 \
        | grep -v '^EXP_STEP' > $D/$2.txt
    echo "$(date '+%H:%M') $2 exit $?"
}
run random_agent random_grading &
run greedy_agent greedy &
wait
grep -h "student_agent\|step time  agents/student" $D/random_grading.txt $D/greedy.txt
echo "$(date '+%H:%M') MCTS on all 48 configurations"
$PY experiments/official_ab/play_all_configs.py --out $D/mcts_sweep --baseline agents/mcts_agent.py \
    > $D/mcts_sweep.log 2>&1
echo "$(date '+%H:%M') mcts exit $?"
echo ALL DONE
