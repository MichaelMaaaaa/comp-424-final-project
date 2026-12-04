"""Analyse every collected position with the final agent's own search, resumably.

Each position gets one search of --budget seconds with the exact search and
evaluation of the final agent (no game history, so no repetition scoring).
Positions run in ply order, so an early stop still leaves the openings done.
"""

import argparse
import importlib.util
import json
import multiprocessing as mp
from pathlib import Path
import sys
import time

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

AGENT = ENGINE = None


def load_agent(path):
    """Load an agent file the way the runner does, without clashing with the registry."""
    import agents  # noqa: F401  (registers the built-in agents first)
    import store
    spec = importlib.util.spec_from_file_location("final_agent", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["final_agent"] = module
    saved = dict(store.AGENT_REGISTRY)
    store.AGENT_REGISTRY.clear()
    try:
        spec.loader.exec_module(module)
    finally:
        store.AGENT_REGISTRY.clear()
        store.AGENT_REGISTRY.update(saved)
    return module


def init(agent_path):
    global AGENT, ENGINE
    AGENT = load_agent(agent_path)
    variant = AGENT.EXPERIMENT_VARIANT
    ENGINE = AGENT.SearchEngine(AGENT.SearchConfig(**variant["search"]),
                                evaluator=AGENT.make_evaluator(variant["evaluation"]))


def move_list(move):
    if move is None:
        return None
    return [None if move.src is None else list(move.src), list(move.dest), move.size]


def analyze(task):
    key, count, budget = task
    state = AGENT.decode_book_state(tuple(key))
    started = time.perf_counter()
    result = ENGINE.search(state, started + budget)
    return {"key": key, "ply": key[-1], "count": count, "budget": budget,
            "completed_depth": result.completed_depth, "status": result.status,
            "stop_reason": result.stop_reason, "value": result.value, "move": move_list(result.move),
            "iterations": [{"depth": it["depth"], "move": move_list(it["move"]), "value": it["value"]}
                           for it in result.iterations],
            "elapsed": time.perf_counter() - started}


def finished_keys(path):
    """Keys already analysed; a partial last line from an interruption is dropped."""
    if not path.exists():
        return set()
    text = path.read_text(encoding="utf-8")
    if text and not text.endswith("\n"):
        text = text[:text.rfind("\n") + 1]
        path.write_text(text, encoding="utf-8")
    return {tuple(json.loads(line)["key"]) for line in text.splitlines() if line.strip()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--positions", default=str(REPO / "book_data/collected_positions.json"))
    parser.add_argument("--agent", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--budget", type=float, default=10.0)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()

    positions = json.load(open(args.positions, encoding="utf-8"))["positions"]
    positions.sort(key=lambda p: (p["key"][-1], -p["count"], p["key"]))
    if args.limit:
        positions = positions[:args.limit]
    output = Path(args.output)
    done = finished_keys(output)
    tasks = [(p["key"], p["count"], args.budget) for p in positions if tuple(p["key"]) not in done]
    print(f"{time.strftime('%H:%M')} {len(positions)} positions, {len(done)} already analysed, "
          f"{len(tasks)} to go, {args.workers} workers, {args.budget} s each", flush=True)
    with mp.get_context("spawn").Pool(args.workers, initializer=init, initargs=(args.agent,)) as pool, \
            output.open("a", encoding="utf-8") as handle:
        for index, record in enumerate(pool.imap_unordered(analyze, tasks), 1):
            handle.write(json.dumps(record) + "\n")
            handle.flush()
            if index % 50 == 0 or index == len(tasks):
                print(f"{time.strftime('%H:%M')} {len(done) + index}/{len(positions)} analysed", flush=True)
    print(f"{time.strftime('%H:%M')} ANALYSIS DONE", flush=True)


if __name__ == "__main__":
    main()
