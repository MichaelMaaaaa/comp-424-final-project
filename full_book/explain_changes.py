"""Where does each full-book game first differ from the no-book game, and why?

The first differing move of each (seed, seat) pair is put in one class:
  identical          the two games are the same
  timing             not a book move: the baseline's move, or one of ours from
                     a search that reached another depth
  mirror             the book move gives the same position as the agent's own
                     move, up to a symmetry that keeps the obstacle in place
  tie                both moves have the same exact root score, both at the
                     depth the agent reaches in game and at the depth the
                     book's analysis reached
  deeper preference  at the book's depth, only the book move has the best score
Exact root scores come from fixed-depth searches with ties collected (no
pruning at the root). The in-game depth is measured here with the agent's own
time budget. Searches here use no game history.
"""

import argparse
from collections import Counter
import json
import time

from analyze_full import REPO, load_agent  # noqa: F401  (REPO puts the repository on sys.path)
from summarize_full import load_games, outcome
from agents.game_state import apply_move, initial_state, to_arrays
from helpers import Move


def as_move(record):
    return Move(None if record["src"] is None else tuple(record["src"]), tuple(record["dest"]), record["size"])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--games", required=True)
    parser.add_argument("--book", required=True)
    parser.add_argument("--analysis", required=True)
    parser.add_argument("--agent", required=True, help="the final agent (no book)")
    args = parser.parse_args()

    agent = load_agent(args.agent)
    variant = agent.EXPERIMENT_VARIANT
    engine = agent.SearchEngine(agent.SearchConfig(**variant["search"]),
                                evaluator=agent.make_evaluator(variant["evaluation"]))
    budget = variant["step_budget"] - min(0.05, variant["step_budget"] / 10)
    book = {tuple(key) for key, _ in json.load(open(args.book, encoding="utf-8"))["entries"]}
    book_depth = {}
    for line in open(args.analysis, encoding="utf-8"):
        if line.strip():
            record = json.loads(line)
            key = agent.canonicalize(agent.decode_book_state(tuple(record["key"])))[0]
            book_depth[key] = record["completed_depth"]

    baseline = load_games(REPO / "experiments/s4_repfix_vs_ab_baseline.jsonl",
                          REPO / "experiments/s4_repfix_rerun_vs_ab_baseline.jsonl")
    games = load_games(args.games)
    classes, changed = Counter(), Counter()
    for (seed, seat), game in sorted(games.items()):
        old_moves, new_moves = baseline[(seed, seat)]["moves"], game["moves"]
        state = initial_state(tuple(game["obstacle"]), game["removed_size"])
        kind, detail = "identical", ""
        for old, new in zip(old_moves, new_moves):
            if as_move(old) != as_move(new):
                kind, detail = classify(agent, engine, budget, book, book_depth, state, old, new, seat)
                break
            state = apply_move(state, as_move(new))
        else:
            if len(old_moves) != len(new_moves):
                kind = "prefix"
        before, after = outcome(baseline[(seed, seat)], seat), outcome(game, seat)
        classes[kind] += 1
        if before != after:
            changed[kind, "better" if "LDW".index(after) > "LDW".index(before) else "worse"] += 1
        print(f"seed {seed} P{seat}: no book {before} ({baseline[(seed, seat)]['plies']} plies), "
              f"full book {after} ({game['plies']} plies) | {kind}{detail}", flush=True)
    print("first difference:", dict(classes))
    print("changed results:", {f"{kind} {way}": n for (kind, way), n in sorted(changed.items())})


def classify(agent, engine, budget, book, book_depth, state, old, new, seat):
    ply = new["ply"]
    if new["player"] != seat:
        return "timing", f" (baseline's move at ply {ply})"
    board, reserves = to_arrays(state)
    view = agent.GameState.from_observation(board, reserves, state.player, state.ply)
    key = agent.canonicalize(view)[0]
    if key not in book:
        return "timing", f" (our move at ply {ply}, not from the book)"

    def result(move):
        return agent.canonicalize(agent.apply_move(view, move))[0]

    own, stored = result(as_move(old)), result(as_move(new))
    if own == stored:
        return "mirror", f" at ply {ply}"
    in_game = engine.search(view, time.perf_counter() + budget).completed_depth
    analysed = book_depth[key]
    scores = []
    for depth in sorted({in_game, analysed}):
        best = {result(move) for move in engine.fixed_depth(view, depth, collect_ties=True).optimal_moves}
        scores.append((depth, own in best, stored in best, len(best)))
    _, own_best, stored_best, _ = scores[-1]
    if all(o and s for _, o, s, _ in scores):
        kind = "tie"
    elif stored_best and not own_best:
        kind = "deeper preference"
    else:
        kind = "other"
    text = "; ".join(f"depth {d}: own move {'best' if o else 'worse'}, book move {'best' if s else 'worse'}"
                     f" ({n} best)" for d, o, s, n in scores)
    return kind, f" at ply {ply}; in-game depth {in_game}, book depth {analysed}; {text}"


if __name__ == "__main__":
    main()
