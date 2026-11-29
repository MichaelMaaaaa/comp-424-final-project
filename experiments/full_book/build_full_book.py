"""Turn the analysis into a book and embed it, in direct mode, in a copy of the final agent.

Every analysed position is kept unless its move fails a safety check: illegal,
loses at once, or lets the opponent win at once. Positions whose last two
search depths disagree are kept too (counted separately as "unstable").
"""

import argparse
import base64
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import zlib

from analyze_full import REPO, load_agent  # noqa: F401  (REPO puts the repository on sys.path)
from helpers import Move

LINE_WIDTH = 76
BOOK_KEY_BYTES = 56


def read_move(value):
    src, dest, size = value
    return Move(None if src is None else tuple(src), tuple(dest), size)


def move_code(move):
    source = -1 if move.src is None else move.src[0] * 4 + move.src[1]
    return (source + 1) * 48 + (move.dest[0] * 4 + move.dest[1]) * 3 + move.size


def screen(agent, record):
    """Return (reason, state, move); reason is None when the entry is kept."""
    state = agent.decode_book_state(tuple(record["key"]))
    if record["move"] is None or record["completed_depth"] < 1:
        return "no_completed_depth", state, None
    move = read_move(record["move"])
    if move not in agent.legal_moves(state):
        return "illegal_move", state, move
    child = agent.apply_move(state, move)
    finished, winner, _ = agent.terminal(child)
    if finished:
        return (None if winner in (state.player, 0) else "immediate_loss"), state, move
    for reply in agent.legal_moves(child):
        if agent.terminal(agent.apply_move(child, reply))[1] == child.player:
            return "opponent_immediate_win", state, move
    return None, state, move


SECTION = '''

# Position book (test build): direct mode over every analysed collected position.
BOOK_VERSION = {version!r}
BOOK_DATA = (
{chunks}
)
BOOK_KEY_BYTES = 56


def _book_move_from_code(code):
    source, rest = divmod(code, 48)
    destination, size = divmod(rest, 3)
    return Move(None if source == 0 else divmod(source - 1, BOARD_SIZE), divmod(destination, BOARD_SIZE), size)


def _book_load():
    raw = zlib.decompress(base64.b64decode(''.join(BOOK_DATA)))
    step = BOOK_KEY_BYTES + 2
    return {{tuple(raw[i:i + BOOK_KEY_BYTES]): _book_move_from_code(int.from_bytes(raw[i + BOOK_KEY_BYTES:i + step], 'big'))
            for i in range(0, len(raw), step)}}


def _book_hook(table):
    """Return the stored move for this position, in its own orientation, if it is legal."""

    def hook(state, moves, deadline):
        key, transform = canonicalize(state)
        move = table.get(key)
        if move is None:
            return {{'matched': False, 'version': BOOK_VERSION}}
        actual = inverse_transform_move(move, transform) if transform else move
        return {{'matched': True, 'version': BOOK_VERSION, 'direct_move': actual if actual in moves else None}}
    return hook

'''


def build_source(snapshot, entries, label):
    data = b"".join(bytes(key) + move_code(move).to_bytes(2, "big") for key, move in entries)
    blob = base64.b64encode(zlib.compress(data, 9)).decode("ascii")
    version = hashlib.sha256(blob.encode("ascii")).hexdigest()[:12]
    chunks = "\n".join(f"    {blob[i:i + LINE_WIDTH]!r}," for i in range(0, len(blob), LINE_WIDTH))
    source = snapshot.read_text(encoding="utf-8")
    replacements = [
        ("'variant_id': 'S4_E1_N'}", f"'variant_id': {label!r}}}"),
        ("@register_agent('student_agent')\nclass StudentAgent(ExperimentAgent):",
         SECTION.format(version=version, chunks=chunks).strip("\n") + "\n\n@register_agent('student_agent')\n"
         "class StudentAgent(ExperimentAgent):"),
        ("        super().__init__(EXPERIMENT_VARIANT, make_evaluator, None)",
         "        super().__init__(EXPERIMENT_VARIANT, make_evaluator, None)\n"
         "        self.book_hook = _book_hook(_book_load())"),
    ]
    for old, new in replacements:
        if source.count(old) != 1:
            raise ValueError(f"expected exactly one match for {old[:50]!r}")
        source = source.replace(old, new)
    return "import base64\nimport zlib\n" + source, version


def verify(agent_path, entries):
    """Load the built agent and check every entry from all eight orientations."""
    built = load_agent(agent_path)
    table = built._book_load()
    expected = dict(entries)
    if table != expected:
        raise AssertionError(f"decoded {len(table)} entries, expected {len(expected)}")
    hook = built._book_hook(table)
    for key, move in entries:
        state = built.decode_book_state(key)
        for transform in range(8):
            query = built.transform_state(state, transform)
            moves = tuple(built.legal_moves(query))
            found = hook(query, moves, None).get("direct_move")
            wanted = built.transform_move(move, transform)
            if found is None or (built.canonicalize(built.apply_move(query, found))[0]
                                 != built.canonicalize(built.apply_move(query, wanted))[0]):
                raise AssertionError(f"lookup mismatch at ply {key[-1]}, transform {transform}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis", required=True)
    parser.add_argument("--agent", required=True, help="the final agent (no book) to embed the book in")
    parser.add_argument("--output-agent", required=True)
    parser.add_argument("--output-book", required=True)
    parser.add_argument("--label", default="S4_E1_Dfull")
    args = parser.parse_args()

    agent = load_agent(args.agent)
    records = [json.loads(line) for line in open(args.analysis, encoding="utf-8") if line.strip()]
    records.sort(key=lambda r: (r["ply"], -r["count"], r["key"]))
    reasons, unstable, entries, seen = Counter(), 0, [], set()
    for record in records:
        reason, state, move = screen(agent, record)
        reasons[reason or "kept"] += 1
        if reason is not None:
            continue
        moves = [it["move"] for it in record["iterations"][-2:]]
        unstable += record["completed_depth"] < 3 or len(moves) < 2 or moves[0] != moves[1]
        key, transform = agent.canonicalize(state)
        if key in seen:
            continue
        seen.add(key)
        entries.append((key, agent.transform_move(move, transform) if transform else move))

    source, version = build_source(Path(args.agent), entries, args.label)
    Path(args.output_agent).write_text(source, encoding="utf-8")
    verify(args.output_agent, entries)
    Path(args.output_book).write_text(json.dumps(
        {"version": version, "entries": [[list(k), [None if m.src is None else list(m.src), list(m.dest), m.size]]
                                         for k, m in entries]}), encoding="utf-8")
    plies = Counter(min(k[-1] // 10, 9) for k, _ in entries)
    print(f"analysed {len(records)}; screening {dict(reasons)}")
    print(f"book entries {len(entries)} (of which unstable at the last two depths: {unstable}); version {version}")
    print("entries by ply band:", {f"{10 * band}-{10 * band + 9}": plies[band] for band in sorted(plies)})
    print(f"built {args.output_agent}: {Path(args.output_agent).stat().st_size} bytes; all entries verified in 8 orientations")


if __name__ == "__main__":
    sys.exit(main())
