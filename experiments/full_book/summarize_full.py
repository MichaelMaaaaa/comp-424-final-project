"""Compare the full-book agent with the pushed final agent on the same 20 games."""

import argparse
from collections import Counter
import json
from math import comb
from pathlib import Path

from analyze_full import REPO, load_agent  # noqa: F401  (REPO puts the repository on sys.path)
from agents.game_state import apply_move, initial_state, to_arrays
from helpers import Move


def load_games(path, rerun=None):
    games = {}
    for source in (path, rerun):
        if source is None or not Path(source).exists():
            continue
        for line in open(source, encoding="utf-8"):
            if line.strip():
                game = json.loads(line)
                seat = 1 if "student_agent" in game["players"]["1"]["agent"] else 2
                games[(game["seed"], seat)] = game
    return games


def outcome(game, seat):
    return "W" if game["winner"] == seat else ("D" if game["winner"] == 0 else "L")


def book_hits(agent, table, game, seat):
    """Plies at which the student's position was in the book."""
    state = initial_state(tuple(game["obstacle"]), game["removed_size"])
    hits = []
    for record in game["moves"]:
        if record["player"] == seat:
            board, reserves = to_arrays(state)
            view = agent.GameState.from_observation(board, reserves, state.player, state.ply)
            if agent.canonicalize(view)[0] in table:
                hits.append(record["ply"])
        move = Move(None if record["src"] is None else tuple(record["src"]), tuple(record["dest"]), record["size"])
        state = apply_move(state, move)
    return hits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--games", required=True)
    parser.add_argument("--book", required=True)
    parser.add_argument("--agent", required=True, help="the final agent (no book), for canonical keys")
    args = parser.parse_args()

    baseline = load_games(REPO / "experiments/s4_repfix_vs_ab_baseline.jsonl",
                          REPO / "experiments/s4_repfix_rerun_vs_ab_baseline.jsonl")
    games = load_games(args.games)
    agent = load_agent(args.agent)
    table = {tuple(key) for key, _ in json.load(open(args.book, encoding="utf-8"))["entries"]}

    rank = {"L": 0, "D": 1, "W": 2}
    better = worse = same = 0
    hits_by_ply, games_with_hit, turns = Counter(), 0, 0
    for key, game in sorted(games.items()):
        old, new = outcome(baseline[key], key[1]), outcome(game, key[1])
        better += rank[new] > rank[old]
        worse += rank[new] < rank[old]
        same += new == old
        hits = book_hits(agent, table, game, key[1])
        hits_by_ply.update(hits)
        games_with_hit += bool(hits)
        turns += sum(1 for m in game["moves"] if m["player"] == key[1])
    n = better + worse
    p = min(1.0, 2 * sum(comb(n, k) for k in range(max(better, worse), n + 1)) / 2 ** n) if n else 1.0
    for name, group in (("final agent, no book (a8cae64)", baseline), ("final agent + full book", games)):
        results = Counter(outcome(g, k[1]) for k, g in group.items())
        score = (results["W"] + 0.5 * results["D"]) / len(group)
        plies = sum(g["plies"] for g in group.values()) / len(group)
        print(f"{name}: W{results['W']} D{results['D']} L{results['L']}  score {100 * score:.1f}%  mean plies {plies:.1f}")
    print(f"same opening and seat, no book -> full book: better {better}, worse {worse}, same {same}; sign test p = {p:.3f}")
    print(f"book used on {sum(hits_by_ply.values())} of {turns} turns, in {games_with_hit} of {len(games)} games; "
          f"by ply: {dict(sorted(hits_by_ply.items()))}")


if __name__ == "__main__":
    main()
