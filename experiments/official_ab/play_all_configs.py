"""Play an agent against a course baseline (alpha-beta by default) on every start configuration.

One pair (both seats) per configuration: 16 obstacle squares x 3 removed sizes =
48 pairs, 96 games, under --strict, two pairs at a time. Each pair writes
<out>/r<row>c<col>_<size>.jsonl and a .txt summary without the agent's telemetry.
Rerunning skips the pairs already finished.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import itertools
import os
from pathlib import Path
import subprocess
import sys
import time

REPO = Path(__file__).resolve().parents[2]


def play(task):
    (row, col), size, out, agent, baseline, extra = task
    tag = f"r{row}c{col}_{size}"
    done = out / f"{tag}.jsonl"
    if done.exists() and done.stat().st_size:
        return tag, "skipped"
    part = out / f"{tag}.part"
    part.unlink(missing_ok=True)
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    result = subprocess.run(
        [sys.executable, "simulator.py", "--player_1", agent, "--player_2", baseline,
         "--obstacle", f"{row},{col}", "--removed", size, "--autoplay", "--autoplay_runs", "2",
         "--strict", "--json", str(part), *extra],
        cwd=REPO, env=env, capture_output=True, text=True)
    lines = (result.stdout + result.stderr).splitlines()
    (out / f"{tag}.txt").write_text("\n".join(l for l in lines if not l.startswith("EXP_STEP")) + "\n")
    if result.returncode == 0 and part.exists():
        part.rename(done)
    return tag, f"exit {result.returncode}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--agent", default="agents/student_agent.py")
    parser.add_argument("--baseline", default="agents/alphabeta_agent.py")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--soft_limit", type=float, help="passed to the simulator (default: its 2 s)")
    args = parser.parse_args()
    out = (REPO / args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    extra = ("--soft_limit", str(args.soft_limit)) if args.soft_limit else ()
    tasks = [(cell, size, out, args.agent, args.baseline, extra)
             for cell, size in itertools.product(itertools.product(range(4), range(4)), "SML")]
    started = time.time()
    with ThreadPoolExecutor(args.workers) as pool:
        for index, (tag, status) in enumerate(pool.map(play, tasks), 1):
            print(f"{time.strftime('%H:%M')} {index}/{len(tasks)} {tag} {status}", flush=True)
    print(f"DONE in {(time.time() - started) / 60:.0f} min", flush=True)


if __name__ == "__main__":
    main()
