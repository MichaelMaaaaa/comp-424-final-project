"""Build a test copy of the final agent with evaluation E2 (E1 plus line building and threats).

E2 adds, for each line that avoids the obstacle:
  an open line (no opponent top piece) with 2 or 3 own tops: +LINE_PATTERN[count]
and, for the side to move:
  it has a line with 3 own tops and the fourth square empty, and a piece it can
  put there: +THREAT_TO_MOVE (it completes the line next move)
  otherwise, if the opponent has two such lines: -FORK (only one can be blocked)
All terms are computed for player 1 and negated for player 2, so the score stays
zero-sum and invariant under the board symmetries that keep the obstacle in place.

Usage: python experiments/official_ab/make_e2.py <output path>
"""

from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[2]

E2 = '''

LINE_PATTERN = (0, 0, 300, 3000)
THREAT_TO_MOVE = 30000
FORK = 20000

def evaluate_e2(state, player):
    """Return E2: E1 plus open lines of two or three own tops and immediate threats."""
    owners = state.top_owners
    pattern = 0
    threats = [0, 0, 0]
    for line in state.active_lines:
        ones = twos = 0
        for index in line:
            owner = owners[index]
            if owner == 1:
                ones += 1
            elif owner == 2:
                twos += 1
        if twos == 0:
            if ones:
                pattern += LINE_PATTERN[ones]
                threats[1] += ones == 3
        elif ones == 0:
            pattern -= LINE_PATTERN[twos]
            threats[2] += twos == 3
    to_move = state.player
    other = 3 - to_move
    bonus = 0
    if threats[to_move] and (sum(state.reserves[to_move]) or owners.count(to_move) > 3):
        bonus = THREAT_TO_MOVE
    elif threats[other] >= 2:
        bonus = -FORK
    value = pattern + (bonus if to_move == 1 else -bonus)
    return evaluate(state, player) + (value if player == 1 else -value)
'''


def main():
    output = Path(sys.argv[1])
    source = (REPO / "agents/student_agent.py").read_text(encoding="utf-8")
    edits = [
        ("def terminal_utility(state, player, winner):",
         E2.strip("\n") + "\n\ndef terminal_utility(state, player, winner):"),
        ('def make_evaluator(config=None):\n    """Return a nonterminal evaluator with fixed line and size weights."""\n',
         'def make_evaluator(config=None):\n    """Return a nonterminal evaluator with fixed line and size weights."""\n'
         "    if isinstance(config, Mapping) and config.get('evaluation_id') == 'E2':\n"
         "        return evaluate_e2\n"),
        ("'evaluation': {'evaluation_id': 'E1'}, 'parent_variant': 'S2_E1_N'",
         "'evaluation': {'evaluation_id': 'E2'}, 'parent_variant': 'S2_E1_N'"),
        ("'variant_id': 'S4_E1_N'}", "'variant_id': 'S4_E2_N'}"),
    ]
    for old, new in edits:
        if source.count(old) != 1:
            raise SystemExit(f"expected one match for {old[:50]!r}")
        source = source.replace(old, new)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(source, encoding="utf-8")
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
