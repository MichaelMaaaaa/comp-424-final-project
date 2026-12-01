"""Summarize our agent's games against a baseline (one or more folders of .jsonl game records)."""

import argparse
from collections import Counter, defaultdict
import json
from math import sqrt
from pathlib import Path
import random

CORNERS = {(0, 0), (0, 3), (3, 0), (3, 3)}
CENTER = {(1, 1), (1, 2), (2, 1), (2, 2)}
SIZES = "SML"


def obstacle_class(cell):
    return "corner" if cell in CORNERS else "center" if cell in CENTER else "edge"


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs="+")
    args = parser.parse_args()

    games = []
    for folder in args.folders:
        for path in sorted(Path(folder).glob("*.jsonl")):
            for line in open(path, encoding="utf-8"):
                if line.strip():
                    game = json.loads(line)
                    seat = 1 if "student_agent" in game["players"]["1"]["agent"] else 2
                    result = "W" if game["winner"] == seat else "D" if game["winner"] == 0 else "L"
                    games.append(dict(game=game, seat=seat, result=result, cell=tuple(game["obstacle"]),
                                      size=SIZES[game["removed_size"]], source=path.stem))
    if not games:
        raise SystemExit("no games found")

    def line(name, group):
        c = Counter(g["result"] for g in group)
        n = len(group)
        if not n:
            return f"{name:<14}    0 games"
        plies = sum(g["game"]["plies"] for g in group) / n
        return (f"{name:<14} {n:>4} games  W{c['W']:>4} D{c['D']:>4} L{c['L']:>4}  "
                f"score {100 * (c['W'] + c['D'] / 2) / n:5.1f}%  mean plies {plies:5.1f}")

    print(line("all", games))
    for seat in (1, 2):
        print(line(f"as P{seat}", [g for g in games if g["seat"] == seat]))
    for cls in ("corner", "edge", "center"):
        print(line(f"obstacle {cls}", [g for g in games if obstacle_class(g["cell"]) == cls]))
    for size in SIZES:
        print(line(f"removed {size}", [g for g in games if g["size"] == size]))

    wins = sum(g["result"] == "W" for g in games)
    low, high = wilson(wins, len(games))
    print(f"win rate {100 * wins / len(games):.1f}% (95% Wilson interval {100 * low:.1f}-{100 * high:.1f}%)")
    reasons = Counter((g["result"], g["game"]["reason"]) for g in games)
    print("how games ended:", {f"{r} by {why}": n for (r, why), n in sorted(reasons.items())})
    ours = [g["game"]["time"][str(g["seat"])] for g in games]
    strikes = sum(g["game"]["strikes"][str(g["seat"])] for g in games)
    forfeits = sum(1 for g in games if g["game"].get("forfeit_detail"))
    print(f"our step time: max {max(t['max'] for t in ours):.2f} s, mean {sum(t['mean'] for t in ours) / len(ours):.2f} s; "
          f"strikes {strikes}; forfeits {forfeits}")

    # Pairs: the two games of one configuration in one sweep (both seats).
    pairs = defaultdict(dict)
    for g in games:
        pairs[(g["source"], g["game"]["seed"], g["cell"], g["size"])][g["seat"]] = g["result"]
    points = {"W": 1.0, "D": 0.5, "L": 0.0}
    print("pair results (P1,P2):", dict(Counter("".join(p[s] for s in (1, 2)) for p in pairs.values() if len(p) == 2)))

    # The course's 60% condition is a score of at least 50% (draws count half) over 10 pairs
    # against the alpha-beta baseline. How likely is that, if its pairs look like these?
    # (resampling the observed pairs)
    rng = random.Random(424)
    complete = [p for p in pairs.values() if len(p) == 2]
    for n in (1, 3, 5, 10, 25):
        passed = 0
        trials = 20000
        for _ in range(trials):
            results = [r for p in (rng.choice(complete) for _ in range(n)) for r in p.values()]
            passed += sum(points[r] for r in results) / len(results) >= 0.5
        note = "  <- the course's alpha-beta check" if n == 10 else ""
        print(f"match of {n:>2} pairs: P(score >= 50%) = {passed / trials:.4f}{note}")

    print("games not won:")
    for g in sorted(games, key=lambda g: (g["result"], g["cell"], g["size"], g["seat"])):
        if g["result"] != "W":
            print(f"  {g['result']} as P{g['seat']}  obstacle {g['cell']} removed {g['size']}  "
                  f"{g['game']['plies']} plies ({g['game']['reason']})  [{g['source']}]")


if __name__ == "__main__":
    main()
