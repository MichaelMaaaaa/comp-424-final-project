"""Compare two sweeps game by game: same start configuration and seat, result before and after."""

import argparse
from collections import Counter
import json
from math import comb
from pathlib import Path


def load(folder):
    results = {}
    for path in Path(folder).glob("*.jsonl"):
        for line in open(path, encoding="utf-8"):
            if line.strip():
                game = json.loads(line)
                seat = 1 if "student_agent" in game["players"]["1"]["agent"] else 2
                result = "W" if game["winner"] == seat else "D" if game["winner"] == 0 else "L"
                results[(tuple(game["obstacle"]), game["removed_size"], seat)] = (result, game["plies"])
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before")
    parser.add_argument("after")
    args = parser.parse_args()
    before, after = load(args.before), load(args.after)
    common = sorted(before.keys() & after.keys())
    rank = {"L": 0, "D": 1, "W": 2}
    changes = Counter(before[k][0] + after[k][0] for k in common)
    better = sum(n for c, n in changes.items() if rank[c[1]] > rank[c[0]])
    worse = sum(n for c, n in changes.items() if rank[c[1]] < rank[c[0]])
    n = better + worse
    p = min(1.0, 2 * sum(comb(n, k) for k in range(max(better, worse), n + 1)) / 2 ** n) if n else 1.0
    for name, data in (("before", before), ("after", after)):
        c = Counter(data[k][0] for k in common)
        plies = sum(data[k][1] for k in common) / len(common)
        print(f"{name}: W{c['W']} D{c['D']} L{c['L']}  score {100 * (c['W'] + c['D'] / 2) / len(common):.1f}%  "
              f"mean plies {plies:.1f}")
    print(f"{len(common)} games matched by configuration and seat: better {better}, worse {worse}, "
          f"same {len(common) - n}; sign test p = {p:.4f}")
    print("before->after:", dict(sorted(changes.items())))


if __name__ == "__main__":
    main()
