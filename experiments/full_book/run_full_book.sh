#!/bin/bash
# Full-book test: analyse every collected position, build a test agent with the book,
# check it, play the 20 games against alpha-beta and compare them with the no-book run.
# About 6.5 h on two cores, almost all of it the analysis. Rerunning resumes the analysis.
set -u -o pipefail
cd "$(dirname "$0")/../.."
D=experiments/full_book
PY=.venv/bin/python
AGENT=agents/student_agent.py   # the final agent without a book (a8cae64)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
WORKERS=${WORKERS:-2}
BUDGET=${BUDGET:-10}

mkdir -p $D/agent
echo "start $(date '+%F %H:%M')"
$PY $D/analyze_full.py --agent $AGENT --output $D/analysis.jsonl \
    --workers "$WORKERS" --budget "$BUDGET" || { echo "FAILED: analysis"; exit 1; }
$PY $D/build_full_book.py --analysis $D/analysis.jsonl --agent $AGENT \
    --output-agent $D/agent/student_agent.py --output-book $D/book_full.json \
    || { echo "FAILED: book build"; exit 1; }
$PY validate_submission.py $D/agent/student_agent.py 2>&1 | sed "s|$PWD/||" > $D/validate.txt \
    || { echo "FAILED: validator (see $D/validate.txt)"; exit 1; }
grep -E "games vs|RESULT" $D/validate.txt
echo "$(date '+%H:%M') playing the 20 games against alpha-beta"
rm -f $D/fullbook_vs_ab.jsonl
$PY simulator.py --player_1 $D/agent/student_agent.py --player_2 baselines/ab_baseline_agent.py \
    --seed 428984 --autoplay --autoplay_runs 20 --strict --json $D/fullbook_vs_ab.jsonl \
    > $D/fullbook_vs_ab.txt 2>&1 || { echo "FAILED: games"; exit 1; }
grep -E "student_agent|step time" $D/fullbook_vs_ab.txt
$PY $D/summarize_full.py --games $D/fullbook_vs_ab.jsonl --book $D/book_full.json \
    --agent $AGENT | tee $D/SUMMARY.txt
$PY $D/explain_changes.py --games $D/fullbook_vs_ab.jsonl --book $D/book_full.json \
    --analysis $D/analysis.jsonl --agent $AGENT | tee $D/changes.txt
echo "ALL DONE $(date '+%F %H:%M')"
