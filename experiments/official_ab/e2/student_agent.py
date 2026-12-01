from dataclasses import dataclass, field
from functools import lru_cache
import time
import numpy as np
import constants
from constants import BOARD_SIZE, NUM_SIZES, EMPTY, PLAYER_1, PLAYER_2, OBSTACLE, INITIAL_RESERVE, MAX_PLIES
from helpers import LINES, Move
from collections.abc import Mapping
from constants import BOARD_SIZE
from constants import BOARD_SIZE, NUM_SIZES
from helpers import Move
from dataclasses import dataclass
from constants import BOARD_SIZE, MAX_PLIES
from constants import MAX_PLIES
from dataclasses import asdict, dataclass, field
import sys
from dataclasses import asdict
import json
import math
from agents.agent import Agent
from helpers import get_valid_moves
from store import register_agent

class StateTimeout(TimeoutError):
    """Move generation was interrupted; do not treat a partial list as complete."""

def _check_deadline(deadline):
    if deadline is not None and time.perf_counter() >= deadline:
        raise StateTimeout('game-state deadline exceeded')

def _integer(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f'{name} must be an integer')
    return int(value)

def _cell_index(cell):
    try:
        row, col = cell
    except (TypeError, ValueError):
        raise ValueError('a cell must be a (row, col) pair') from None
    row = _integer(row, 'row')
    col = _integer(col, 'col')
    if not (0 <= row < BOARD_SIZE and 0 <= col < BOARD_SIZE):
        raise ValueError('cell is outside the board')
    return row * BOARD_SIZE + col

@lru_cache(maxsize=64)
def _line_geometry(obstacle_index, win_length):
    lines = tuple((tuple((r * BOARD_SIZE + c for r, c in line)) for line in LINES[win_length] if all((r * BOARD_SIZE + c != obstacle_index for r, c in line))))
    degrees = [0] * (BOARD_SIZE * BOARD_SIZE)
    for line in lines:
        for index in line:
            degrees[index] += 1
    return (lines, tuple(degrees))

@lru_cache(maxsize=1)
def _move_tables():
    cells = tuple(((r, c) for r in range(BOARD_SIZE) for c in range(BOARD_SIZE)))
    placements = tuple((tuple((Move(None, cell, size) for cell in cells)) for size in range(NUM_SIZES)))
    relocations = tuple((tuple((tuple((Move(src, dest, size) for dest in cells)) for src in cells)) for size in range(NUM_SIZES)))
    return (placements, relocations)

@dataclass(frozen=True, slots=True)
class GameState:
    """An immutable full state; covered pieces are retained.

    board[index][size], where index = row * BOARD_SIZE + col.
    reserves[player][size]; row 0 is retained and contains zeros.
    player is the NEXT player to act; ply counts COMPLETED turns.

    Use from_observation() for public input validation. The raw constructor is
    for already validated tuple data, as used by apply_move().
    """
    board: tuple
    reserves: tuple
    player: int
    obstacle: tuple
    ply: int
    allow_moves: bool = field(default_factory=lambda: bool(constants.ALLOW_MOVES))
    win_length: int = field(default_factory=lambda: int(constants.WIN_LENGTH))
    top_owners: tuple = field(init=False, repr=False, compare=False)
    top_sizes: tuple = field(init=False, repr=False, compare=False)
    active_lines: tuple = field(init=False, repr=False, compare=False)
    line_degrees: tuple = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        owners = []
        sizes = []
        for stack in self.board:
            if stack[0] == OBSTACLE:
                owners.append(OBSTACLE)
                sizes.append(-1)
                continue
            for size in range(NUM_SIZES - 1, -1, -1):
                if stack[size] != EMPTY:
                    owners.append(stack[size])
                    sizes.append(size)
                    break
            else:
                owners.append(EMPTY)
                sizes.append(-1)
        obstacle_index = self.obstacle[0] * BOARD_SIZE + self.obstacle[1]
        lines, degrees = _line_geometry(obstacle_index, self.win_length)
        object.__setattr__(self, 'top_owners', tuple(owners))
        object.__setattr__(self, 'top_sizes', tuple(sizes))
        object.__setattr__(self, 'active_lines', lines)
        object.__setattr__(self, 'line_degrees', degrees)

    @classmethod
    def from_observation(cls, board, reserves, player, ply):
        """Copy the framework arrays into a full immutable decision state.

        Supply ply explicitly. With the tournament rules, call number k (from
        zero) for an agent in seat player corresponds to 2*k + player - 1.
        Rule flags are read from constants, never assigned by this module.
        """
        board_array = np.asarray(board)
        reserve_array = np.asarray(reserves)
        if board_array.shape != (BOARD_SIZE, BOARD_SIZE, NUM_SIZES):
            raise ValueError('board has the wrong shape')
        if reserve_array.shape != (3, NUM_SIZES):
            raise ValueError('reserves has the wrong shape')
        if not np.issubdtype(board_array.dtype, np.integer):
            raise ValueError('board must contain integers')
        if not np.issubdtype(reserve_array.dtype, np.integer):
            raise ValueError('reserves must contain integers')
        player = _integer(player, 'player')
        ply = _integer(ply, 'ply')
        if player not in (PLAYER_1, PLAYER_2):
            raise ValueError('player must be 1 or 2')
        if ply < 0:
            raise ValueError('ply must be nonnegative')
        stacks = tuple((tuple((int(v) for v in stack)) for stack in board_array.reshape(-1, NUM_SIZES)))
        obstacle_indices = []
        for index, stack in enumerate(stacks):
            if OBSTACLE in stack:
                if stack != (OBSTACLE,) * NUM_SIZES:
                    raise ValueError('the obstacle must fill every size slot')
                obstacle_indices.append(index)
            elif any((v not in (EMPTY, PLAYER_1, PLAYER_2) for v in stack)):
                raise ValueError('invalid piece owner')
        if len(obstacle_indices) != 1:
            raise ValueError('board must contain exactly one obstacle')
        reserve_rows = tuple((tuple((int(v) for v in row)) for row in reserve_array))
        if any(reserve_rows[0]):
            raise ValueError('unused reserve row 0 must contain zeros')
        if any((v < 0 or v > INITIAL_RESERVE[size] for row in reserve_rows[1:] for size, v in enumerate(row))):
            raise ValueError('invalid reserve count')
        return cls(stacks, reserve_rows, player, divmod(obstacle_indices[0], BOARD_SIZE), ply)

def initial_state(obstacle=(0, 0), removed_size=0):
    """Build one of the 16*3 starting configurations without using randomness."""
    index = _cell_index(obstacle)
    removed_size = _integer(removed_size, 'removed_size')
    if not 0 <= removed_size < NUM_SIZES:
        raise ValueError('invalid removed size')
    board = [(EMPTY,) * NUM_SIZES] * (BOARD_SIZE * BOARD_SIZE)
    board[index] = (OBSTACLE,) * NUM_SIZES
    counts = list(INITIAL_RESERVE)
    counts[removed_size] -= 1
    reserves = ((0,) * NUM_SIZES, tuple(counts), tuple(counts))
    return GameState(tuple(board), reserves, PLAYER_1, divmod(index, BOARD_SIZE), 0)

def to_arrays(state):
    """Return fresh int8 framework arrays. Neither array aliases the state."""
    board = np.array(state.board, dtype=np.int8).reshape(BOARD_SIZE, BOARD_SIZE, NUM_SIZES)
    return (board, np.array(state.reserves, dtype=np.int8))

def top_at(state, cell):
    index = _cell_index(cell)
    return (state.top_owners[index], state.top_sizes[index])

def iter_legal_moves(state, deadline=None):
    """Yield all mechanically legal helpers.Move objects in framework order.

    Call terminal() before expanding a search node. As in the framework,
    this generator does not suppress moves just because a line already exists.
    A deadline is an absolute time.perf_counter() value, not a duration.
    """
    _check_deadline(deadline)
    placements, relocations = _move_tables()
    owners, sizes = (state.top_owners, state.top_sizes)
    count = BOARD_SIZE * BOARD_SIZE
    for size in range(NUM_SIZES):
        _check_deadline(deadline)
        if state.reserves[state.player][size] <= 0:
            continue
        for dest in range(count):
            _check_deadline(deadline)
            if owners[dest] != OBSTACLE and sizes[dest] < size:
                yield placements[size][dest]
    if not state.allow_moves:
        return
    for src in range(count):
        _check_deadline(deadline)
        if owners[src] != state.player:
            continue
        size = sizes[src]
        for dest in range(count):
            _check_deadline(deadline)
            if dest != src and owners[dest] != OBSTACLE and (sizes[dest] < size):
                yield relocations[size][src][dest]

def legal_moves(state, deadline=None):
    """Return the complete legal move list, or raise StateTimeout."""
    return list(iter_legal_moves(state, deadline))

def has_legal_move(state, deadline=None):
    return next(iter_legal_moves(state, deadline), None) is not None

def is_legal_move(state, move):
    if not isinstance(move, Move):
        return False
    dest = move.dest[0] * BOARD_SIZE + move.dest[1]
    if state.top_owners[dest] == OBSTACLE or state.top_sizes[dest] >= move.size:
        return False
    if move.src is None:
        return state.reserves[state.player][move.size] > 0
    if not state.allow_moves or move.src == move.dest:
        return False
    src = move.src[0] * BOARD_SIZE + move.src[1]
    return state.top_owners[src] == state.player and state.top_sizes[src] == move.size

def apply_move(state, move):
    """Lift AND place a legal piece, then switch player and increment ply.

    The parent and its covered pieces are never modified. No terminal check
    runs between lifting and placement; terminal() is called on the successor.
    """
    if not is_legal_move(state, move):
        raise ValueError(f'illegal move for player {state.player}: {move!r}')
    board = list(state.board)
    reserves = state.reserves
    if move.src is None:
        counts = list(reserves[state.player])
        counts[move.size] -= 1
        rows = list(reserves)
        rows[state.player] = tuple(counts)
        reserves = tuple(rows)
    else:
        src = move.src[0] * BOARD_SIZE + move.src[1]
        stack = list(board[src])
        stack[move.size] = EMPTY
        board[src] = tuple(stack)
    dest = move.dest[0] * BOARD_SIZE + move.dest[1]
    stack = list(board[dest])
    stack[move.size] = state.player
    board[dest] = tuple(stack)
    return GameState(tuple(board), reserves, 3 - state.player, state.obstacle, state.ply + 1, state.allow_moves, state.win_length)

def has_line(state, player):
    """Test only top pieces, ignoring complete lines through the obstacle."""
    return any((all((state.top_owners[index] == player for index in line)) for line in state.active_lines))

def terminal(state, deadline=None):
    """Return (finished, winner, reason), matching helpers.check_endgame.

    After a complete move, the next player's line has priority. A line on
    ply MAX_PLIES wins before the draw cap is considered. Empty reserves and
    repeated positions alone do not end the tournament game.
    """
    _check_deadline(deadline)
    player = state.player
    opponent = 3 - player
    if has_line(state, player):
        return (True, player, 'revealed')
    if has_line(state, opponent):
        return (True, opponent, 'line')
    if state.ply >= MAX_PLIES:
        return (True, 0, 'ply_cap')
    if has_legal_move(state, deadline):
        return (False, 0, '')
    if state.allow_moves:
        return (True, opponent, 'no_moves')
    other = GameState(state.board, state.reserves, opponent, state.obstacle, state.ply, state.allow_moves, state.win_length)
    if not has_legal_move(other, deadline):
        return (True, 0, 'exhausted')
    return (False, 0, '')

def must_pass(state, deadline=None):
    """Only for the framework's optional ALLOW_MOVES=False diagnostic mode."""
    return not state.allow_moves and (not terminal(state, deadline)[0]) and (not has_legal_move(state, deadline))

def apply_pass(state):
    """Advance a forced diagnostic-mode pass; passing is never voluntary."""
    if not must_pass(state):
        raise ValueError('passing is not legal in this state')
    return GameState(state.board, state.reserves, 3 - state.player, state.obstacle, state.ply + 1, state.allow_moves, state.win_length)
LINE_WEIGHT = 1000
SIZE_WEIGHTS = (1, 20, 100)
WIN_SCORE = 100000

def evaluate_e0(state, player):
    """Return nonterminal line control from player's perspective."""
    score = 0
    opponent = 3 - player
    for index, owner in enumerate(state.top_owners):
        if owner == player:
            score += LINE_WEIGHT * state.line_degrees[index]
        elif owner == opponent:
            score -= LINE_WEIGHT * state.line_degrees[index]
    return score

def evaluate(state, player):
    """Return E1 for a nonterminal state from player's perspective."""
    score = evaluate_e0(state, player)
    opponent = 3 - player
    for index, owner in enumerate(state.top_owners):
        if owner == player:
            score += SIZE_WEIGHTS[state.top_sizes[index]]
        elif owner == opponent:
            score -= SIZE_WEIGHTS[state.top_sizes[index]]
    return score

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

def terminal_utility(state, player, winner):
    """Score a finished state using the winner returned by terminal(state)."""
    if winner == 0:
        return 0
    if winner == player:
        return WIN_SCORE - state.ply
    return -WIN_SCORE + state.ply

def evaluation_parameters(config=None):
    """Validate evaluation settings and return (lambda, q) with an immutable q."""
    if config is None:
        config = {}
    if not isinstance(config, Mapping):
        raise ValueError('evaluation config must be a mapping')
    if not config:
        return (1, SIZE_WEIGHTS)
    if config.keys() - {'evaluation_id', 'lambda', 'q'}:
        raise ValueError('evaluation config supports only evaluation_id, lambda and q')
    name = config.get('evaluation_id')
    if 'evaluation_id' in config and (not isinstance(name, str) or not name.strip()):
        raise ValueError('evaluation_id must be a nonempty string')
    if name not in ('E0', 'E1') and (not {'lambda', 'q'} <= config.keys()):
        raise ValueError('custom evaluation requires both lambda and q')
    strength = config.get('lambda', 0 if name == 'E0' else 1)
    sizes = config.get('q', SIZE_WEIGHTS)
    if isinstance(strength, bool) or not isinstance(strength, int) or (not 0 <= strength <= 10):
        raise ValueError('lambda must be an integer from 0 to 10')
    if not isinstance(sizes, (list, tuple)) or len(sizes) != 3:
        raise ValueError('q must be a list or tuple of three integers')
    if any((isinstance(weight, bool) or not isinstance(weight, int) or (not 1 <= weight <= 100) for weight in sizes)) or sizes[2] != 100:
        raise ValueError('q weights must be integers from 1 to 100 with q[2] equal to 100')
    sizes = tuple(sizes)
    if name == 'E0' and strength != 0:
        raise ValueError('E0 evaluation requires lambda=0')
    if name == 'E1' and (strength != 1 or sizes != SIZE_WEIGHTS):
        raise ValueError('E1 evaluation requires lambda=1 and q=(1, 20, 100)')
    return (strength, sizes)

def make_evaluator(config=None):
    """Return a nonterminal evaluator with fixed line and size weights."""
    if isinstance(config, Mapping) and config.get('evaluation_id') == 'E2':
        return evaluate_e2
    strength, sizes = evaluation_parameters(config)
    if strength == 0:
        return evaluate_e0
    if strength == 1 and sizes == SIZE_WEIGHTS:
        return evaluate
    weights = tuple((strength * size for size in sizes))

    def configured_evaluate(state, player):
        score = evaluate_e0(state, player)
        opponent = 3 - player
        for owner, size in zip(state.top_owners, state.top_sizes):
            if owner == player:
                score += weights[size]
            elif owner == opponent:
                score -= weights[size]
        return score
    return configured_evaluate

class SearchFunctions:
    """The same game operations serve ordering and recursion. Time them only in diagnostics."""

    def __init__(self, evaluator=evaluate, utility=terminal_utility, counters=None):
        self.evaluate = evaluator
        self.utility = utility
        self.terminal = terminal
        self.child = apply_move
        self.counters = counters
        if counters is None:
            return

        def measured(function, count, seconds):

            def call(*args):
                setattr(counters, count, getattr(counters, count) + 1)
                started = time.perf_counter()
                result = function(*args)
                elapsed = time.perf_counter() - started
                setattr(counters, seconds, getattr(counters, seconds) + elapsed)
                return result
            return call
        self.evaluate = measured(evaluator, 'evaluation_calls', 'evaluation_seconds')
        self.terminal = measured(terminal, 'terminal_calls', 'terminal_seconds')
        self.child = measured(apply_move, 'successors', 'successor_seconds')

def move_code(move):
    """Return (source, destination, size), using -1 for reserve moves."""
    source = -1
    if move.src is not None:
        source = move.src[0] * BOARD_SIZE + move.src[1]
    destination = move.dest[0] * BOARD_SIZE + move.dest[1]
    return (source, destination, move.size)

def order_moves(state, preferred_move=None, deadline=None, *, calls=None, prepared=None, skip=None):
    """Return eagerly scored (move, child) pairs, with a legal preferred move first."""
    if calls is None:
        calls = SearchFunctions()
    scored_moves = []
    preferred = None
    for move in legal_moves(state, deadline):
        if move == skip:
            continue
        child = calls.child(state, move)
        outcome = calls.terminal(child, deadline)
        if move == preferred_move:
            preferred = (move, child)
            if prepared is not None:
                prepared[move] = (outcome, None)
            continue
        if outcome[0]:
            score = calls.utility(child, state.player, outcome[1])
        else:
            score = calls.evaluate(child, state.player)
        scored_moves.append((score, move, child))
        if prepared is not None:
            prepared[move] = (outcome, None if outcome[0] else -score)
    scored_moves.sort(key=lambda item: (-item[0], move_code(item[1])))
    if calls.counters is not None:
        calls.counters.sorted_children += len(scored_moves)
    ordered = []
    if preferred is not None:
        ordered.append(preferred)
    for _, move, child in scored_moves:
        ordered.append((move, child))
    if deadline is not None and time.perf_counter() >= deadline:
        raise StateTimeout('move-ordering deadline exceeded')
    return ordered

def search_children(state, preferred, deadline, config, calls, prepared):
    if not config.ordering:
        for move in iter_legal_moves(state, deadline):
            yield (move, calls.child(state, move))
        return
    skip = None
    if config.preferred_first and preferred is not None and is_legal_move(state, preferred):
        child = calls.child(state, preferred)
        outcome = calls.terminal(child, deadline)
        if prepared is not None:
            prepared[preferred] = (outcome, None)
        yield (preferred, child)
        skip = preferred
    yield from order_moves(state, preferred, deadline, calls=calls, prepared=prepared, skip=skip)
TRANSFORMS = (0, 1, 2, 3, 4, 5, 6, 7)
INVERSE_TRANSFORMS = (0, 3, 2, 1, 4, 5, 6, 7)
BOARD_SLOTS = BOARD_SIZE * BOARD_SIZE * NUM_SIZES
BOOK_KEY_SIZE = BOARD_SLOTS + 2 * NUM_SIZES + 2

def _check_transform_id(transform):
    if isinstance(transform, bool) or not isinstance(transform, int) or transform not in TRANSFORMS:
        raise ValueError('transform must be an integer from 0 to 7')

def encode_book_state(state):
    """Encode all board slots, both reserves, player, and ply in that order."""
    if not state.allow_moves or state.win_length != 4:
        raise ValueError('position-book keys require the official True/4 rules')
    values = []
    for stack in state.board:
        values.extend(stack)
    for player in (1, 2):
        values.extend(state.reserves[player])
    values.extend((state.player, state.ply))
    return tuple(values)

def decode_book_state(key):
    """Restore a full state with official rules, independently of global flags."""
    if len(key) != BOOK_KEY_SIZE:
        raise ValueError('position-book key has the wrong length')
    if any((isinstance(v, bool) or not isinstance(v, int) for v in key)):
        raise ValueError('position-book key must contain integers')
    key = tuple(key)
    stacks = [key[i:i + NUM_SIZES] for i in range(0, BOARD_SLOTS, NUM_SIZES)]
    board = [stacks[i:i + BOARD_SIZE] for i in range(0, len(stacks), BOARD_SIZE)]
    reserve_start = BOARD_SLOTS
    reserves = [(0,) * NUM_SIZES, key[reserve_start:reserve_start + NUM_SIZES], key[reserve_start + NUM_SIZES:reserve_start + 2 * NUM_SIZES]]
    state = GameState.from_observation(board, reserves, key[-2], key[-1])
    return GameState(state.board, state.reserves, state.player, state.obstacle, state.ply, allow_moves=True, win_length=4)

def transform_cell(cell, transform):
    """Map an original cell to its coordinates after the selected transform."""
    _check_transform_id(transform)
    row, col = cell
    if any((isinstance(v, bool) or not isinstance(v, int) for v in (row, col))):
        raise ValueError('cell coordinates must be integers')
    if not (0 <= row < BOARD_SIZE and 0 <= col < BOARD_SIZE):
        raise ValueError('cell is outside the board')
    if transform >= 4:
        col = BOARD_SIZE - 1 - col
    for _ in range(transform % 4):
        row, col = (col, BOARD_SIZE - 1 - row)
    return (row, col)

def transform_state(state, transform):
    """Move whole stacks and the obstacle; preserve all other state fields."""
    board = [None] * (BOARD_SIZE * BOARD_SIZE)
    for index, stack in enumerate(state.board):
        row, col = transform_cell(divmod(index, BOARD_SIZE), transform)
        board[row * BOARD_SIZE + col] = stack
    obstacle = transform_cell(state.obstacle, transform)
    return GameState(tuple(board), state.reserves, state.player, obstacle, state.ply, state.allow_moves, state.win_length)

def transform_move(move, transform):
    """Transform both endpoints, keeping the reserve marker and piece size."""
    source = None
    if move.src is not None:
        source = transform_cell(move.src, transform)
    destination = transform_cell(move.dest, transform)
    return Move(source, destination, move.size)

def inverse_transform_move(move, transform):
    """Map a canonical action back using the query state's transform."""
    _check_transform_id(transform)
    return transform_move(move, INVERSE_TRANSFORMS[transform])

def canonicalize(state):
    """Return the smallest complete key and the first transform attaining it."""
    best_key = None
    best_transform = 0
    for transform in TRANSFORMS:
        key = encode_book_state(transform_state(state, transform))
        if best_key is None or key < best_key:
            best_key = key
            best_transform = transform
    return (best_key, best_transform)
EXACT = 'EXACT'
LOWER = 'LOWER'
UPPER = 'UPPER'

def encode_state(state):
    """Return a lossless immutable key, including covered pieces and ply."""
    return (state.board, state.reserves, state.player, state.obstacle, state.ply, state.allow_moves, state.win_length)

@dataclass(frozen=True)
class TTEntry:
    value: int
    flag: str
    best_move: Move

class TranspositionTable:
    """Bound numeric entries by capacity; keep move hints across depths."""

    def __init__(self, max_entries=50000):
        if max_entries < 0:
            raise ValueError('max_entries must be nonnegative')
        self.max_entries = max_entries
        self.entries = {}
        self.best_moves = {}

    def get(self, key, depth):
        return self.entries.get((key, depth))

    def get_move(self, key):
        return self.best_moves.get(key)

    def store(self, key, depth, value, flag, best_move):
        entry_key = (key, depth)
        if entry_key not in self.entries and len(self.entries) >= self.max_entries:
            return
        self.entries[entry_key] = TTEntry(value, flag, best_move)
        if best_move is not None:
            self.best_moves[key] = best_move

    def clear(self):
        self.entries.clear()
        self.best_moves.clear()

@dataclass(frozen=True)
class SearchConfig:
    alpha_beta: bool = True
    ordering: bool = True
    tt: bool = True
    preferred_first: bool = False
    reuse_results: bool = False
    key_mode: str = 'tuple'
    symmetry: bool = False
    tt_capacity: int = 50000

    def __post_init__(self):
        for name in ('alpha_beta', 'ordering', 'tt', 'preferred_first', 'reuse_results', 'symmetry'):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f'{name} must be boolean')
        if self.key_mode not in ('tuple', 'compact'):
            raise ValueError('key_mode must be tuple or compact')
        if isinstance(self.tt_capacity, bool) or not isinstance(self.tt_capacity, int) or self.tt_capacity < 0:
            raise ValueError('tt_capacity must be a nonnegative integer')
        if not self.ordering and (self.preferred_first or self.reuse_results):
            raise ValueError('ordering optimizations require ordering')
        if not self.tt and (self.symmetry or self.key_mode != 'tuple'):
            raise ValueError('key optimizations require TT')

def _pack_search_key(state, board=None):
    if not 0 <= state.ply <= MAX_PLIES:
        raise ValueError('compact TT keys require an official-range ply')
    packed = 0
    for stack in state.board if board is None else board:
        for owner in stack:
            packed = packed << 2 | owner
    for row in state.reserves[1:]:
        for count in row:
            packed = packed << 2 | count
    packed = packed << 2 | state.player
    packed = packed << 7 | state.ply
    packed = packed << 1 | int(state.allow_moves)
    packed = packed << 1 | state.win_length - 3
    return packed.to_bytes(15, 'big')

@lru_cache(maxsize=16)
def obstacle_stabilizers(obstacle):
    """Use B's transform API; only transforms fixing THIS obstacle are allowed."""
    result = []
    for transform in TRANSFORMS:
        if transform_cell(obstacle, transform) != obstacle:
            continue
        permutation = [0] * (BOARD_SIZE * BOARD_SIZE)
        for index in range(BOARD_SIZE * BOARD_SIZE):
            row, col = transform_cell(divmod(index, BOARD_SIZE), transform)
            permutation[row * BOARD_SIZE + col] = index
        result.append((transform, tuple(permutation)))
    return tuple(result)

def search_key(state, config):
    """Return the complete key and its transform. Symmetric keys require evaluation
    scores to be invariant under every obstacle-preserving transform.
    """
    if not config.symmetry:
        return (_pack_search_key(state) if config.key_mode == 'compact' else encode_state(state), 0)
    best = chosen = None
    for transform, permutation in obstacle_stabilizers(state.obstacle):
        board = tuple((state.board[index] for index in permutation))
        if config.key_mode == 'compact':
            key = _pack_search_key(state, board)
        else:
            key = (board, state.reserves, state.player, state.obstacle, state.ply, state.allow_moves, state.win_length)
        if best is None or key < best:
            best, chosen = (key, transform)
    return (best, chosen)

def repetition_key(state, config):
    """Position identity for repetition: no ply, and canonical under the TT's symmetry."""
    board = state.board
    if config.symmetry:
        for _, permutation in obstacle_stabilizers(state.obstacle):
            candidate = tuple((state.board[index] for index in permutation))
            if candidate < board:
                board = candidate
    return (board, state.reserves, state.player)

@dataclass
class SearchStats:
    """Count recursive calls across rounds, including interrupted work."""
    nodes: int = 0

def alpha_beta(state, depth, alpha=-float('inf'), beta=float('inf'), deadline=None, preferred_move=None, stats=None, tt=None, *, config=SearchConfig(), calls=None, prepared=None, root_scores=None, on_preferred_child=None, history=None):
    """Return (value, best_move, nodes). A supplied root_scores list requests exact ties.

    history holds repetition keys of positions already played in this game. The rules have
    no repetition draw, but repeating lets the game run to the ply cap, so a child that
    returns to one of them is scored as a draw (0).
    """
    if depth < 0:
        raise ValueError('depth must be nonnegative')
    if alpha >= beta:
        raise ValueError('alpha must be less than beta')
    if calls is None:
        calls = SearchFunctions()
    counters = calls.counters
    if stats is not None:
        stats.nodes += 1
    if prepared is None:
        outcome = calls.terminal(state, deadline)
    else:
        if deadline is not None and time.perf_counter() >= deadline:
            raise StateTimeout('search deadline exceeded')
        outcome = prepared[0]
    if outcome[0]:
        if counters is not None:
            counters.terminal_returns += 1
        return (calls.utility(state, state.player, outcome[1]), None, 1)
    if depth == 0:
        if counters is not None:
            counters.depth_returns += 1
        if prepared is not None and prepared[1] is not None:
            return (prepared[1], None, 1)
        return (calls.evaluate(state, state.player), None, 1)
    if not state.allow_moves and must_pass(state, deadline):
        value, _, nodes = alpha_beta(apply_pass(state), depth - 1, -beta, -alpha, deadline, stats=stats, tt=tt, config=config, calls=calls, history=history)
        return (-value, None, nodes + 1)
    if not config.tt:
        tt = None
    alpha_start, beta_start = (alpha, beta)
    if tt is not None:
        if counters is not None:
            started = time.perf_counter()
        key, transform = search_key(state, config)
        if counters is not None:
            counters.key_seconds += time.perf_counter() - started
            counters.tt_probes += 1
            started = time.perf_counter()
        entry = tt.get(key, depth)
        if counters is not None:
            counters.tt_seconds += time.perf_counter() - started
        if entry is not None and entry.best_move is not None:
            move = inverse_transform_move(entry.best_move, transform) if transform else entry.best_move
            if is_legal_move(state, move):
                if counters is not None:
                    counters.tt_hits += 1
                if root_scores is None:
                    if entry.flag == EXACT:
                        if counters is not None:
                            counters.tt_exact_returns += 1
                        return (entry.value, move, 1)
                    if entry.flag == LOWER and entry.value >= beta or (entry.flag == UPPER and entry.value <= alpha):
                        if counters is not None:
                            counters.tt_bound_returns += 1
                        return (entry.value, move, 1)
        if config.ordering and preferred_move is None:
            if counters is not None:
                started = time.perf_counter()
            preferred_move = tt.get_move(key)
            if counters is not None:
                counters.tt_seconds += time.perf_counter() - started
            if preferred_move is not None:
                if transform:
                    preferred_move = inverse_transform_move(preferred_move, transform)
                if counters is not None and is_legal_move(state, preferred_move):
                    counters.tt_hint_hits += 1
    best_value, best_move, nodes = (-float('inf'), None, 1)
    reuse = {} if config.reuse_results else None
    prune = config.alpha_beta and root_scores is None
    children = search_children(state, preferred_move, deadline, config, calls, reuse)
    for index, (move, child) in enumerate(children):
        if on_preferred_child is not None and config.ordering and (index == 0) and (move == preferred_move):
            on_preferred_child()
        lo, hi = (-beta, -alpha) if prune else (-float('inf'), float('inf'))
        if history and repetition_key(child, config) in history:
            child_value, child_nodes = (0, 1)
        else:
            child_value, _, child_nodes = alpha_beta(child, depth - 1, lo, hi, deadline, stats=stats, tt=tt, config=config, calls=calls, prepared=reuse[move] if reuse is not None else None, history=history)
        value = -child_value
        nodes += child_nodes
        if root_scores is not None:
            root_scores.append((move, value))
        if value > best_value:
            best_value, best_move = (value, move)
        if prune:
            alpha = max(alpha, best_value)
            if alpha >= beta:
                if counters is not None:
                    counters.cutoffs += 1
                    counters.first_child_cutoffs += int(index == 0)
                    counters.preferred_cutoffs += int(config.ordering and index == 0 and (move == preferred_move))
                break
    if tt is not None:
        if deadline is not None and time.perf_counter() >= deadline:
            raise StateTimeout('search deadline exceeded before caching')
        if best_value <= alpha_start:
            flag = UPPER
        elif best_value >= beta_start:
            flag = LOWER
        else:
            flag = EXACT
        stored_move = transform_move(best_move, transform) if transform else best_move
        if counters is not None:
            started = time.perf_counter()
        tt.store(key, depth, best_value, flag, stored_move)
        if counters is not None:
            counters.tt_seconds += time.perf_counter() - started
            if (key, depth) in tt.entries:
                counters.tt_stores += 1
            else:
                counters.tt_capacity_rejections += 1
    return (best_value, best_move, nodes)

@dataclass
class SearchResult:
    """Root result; iterations stores completed (depth, move, value) tuples."""
    move: Move | None = None
    completed_depth: int = 0
    value: int | None = None
    nodes: int = 0
    elapsed: float = 0.0
    status: str = 'fallback'
    iterations: list = field(default_factory=list)
    iteration_elapsed: list = field(default_factory=list)
    optimal_moves: tuple = ()
    preferred_used: bool = False
    stop_reason: str | None = None
    interrupted_depth: int | None = None

def validate_max_depth(max_depth):
    if max_depth is not None and (isinstance(max_depth, bool) or not isinstance(max_depth, int) or max_depth < 0):
        raise ValueError('max_depth must be None or a nonnegative integer')

def search(state, deadline, *, max_depth=None, preferred_move=None, collect_ties=False, config=SearchConfig(), calls=None, tt=None, history=None):
    """Commit only complete root iterations, using one TT for this online step."""
    validate_max_depth(max_depth)
    started = time.perf_counter()
    if calls is None:
        calls = SearchFunctions()
    finished, winner, _ = calls.terminal(state)
    if finished:
        return SearchResult(value=calls.utility(state, state.player, winner), elapsed=time.perf_counter() - started, status='terminal', stop_reason='terminal')
    result = SearchResult(move=next(iter_legal_moves(state), None))
    stats = calls.counters if calls.counters is not None else SearchStats()
    if config.tt and tt is None:
        tt = TranspositionTable(config.tt_capacity)
    limit = MAX_PLIES - state.ply
    result.stop_reason = 'remaining_ply_limit'
    if max_depth is not None and max_depth < limit:
        limit = max_depth
        result.stop_reason = 'depth_limit'

    def mark_preferred_used():
        result.preferred_used = True
    for depth in range(1, limit + 1):
        if time.perf_counter() >= deadline:
            result.stop_reason = 'deadline_before_iteration'
            break
        root_scores = [] if collect_ties or not config.alpha_beta else None
        try:
            value, move, _ = alpha_beta(state, depth, -float('inf'), float('inf'), deadline=deadline, preferred_move=preferred_move, stats=stats, tt=tt, config=config, calls=calls, root_scores=root_scores, on_preferred_child=mark_preferred_used if depth == 1 and preferred_move is not None else None, history=history)
        except StateTimeout:
            result.stop_reason = 'deadline_during_iteration'
            result.interrupted_depth = depth
            if calls.counters is not None:
                calls.counters.interrupted_iterations += 1
            break
        finished_at = time.perf_counter()
        if finished_at >= deadline:
            result.stop_reason = 'deadline_during_iteration'
            result.interrupted_depth = depth
            if calls.counters is not None:
                calls.counters.interrupted_iterations += 1
            break
        result.move = move
        result.completed_depth = depth
        result.value = value
        result.status = 'completed'
        result.iterations.append((depth, move, value))
        result.iteration_elapsed.append(finished_at - started)
        if root_scores is not None:
            result.optimal_moves = tuple((m for m, score in root_scores if score == value))
        preferred_move = move
    result.nodes = stats.nodes
    result.elapsed = time.perf_counter() - started
    return result
action_code = move_code

def component_configs():
    return {'C0': SearchConfig(alpha_beta=False, ordering=False, tt=False), 'C1': SearchConfig(ordering=False, tt=False), 'C2': SearchConfig(tt=False), 'C3': SearchConfig()}

def default_evaluator(config=None):
    return make_evaluator(config)

@dataclass
class SearchCounters:
    nodes: int = 0
    successors: int = 0
    terminal_calls: int = 0
    evaluation_calls: int = 0
    cutoffs: int = 0
    first_child_cutoffs: int = 0
    preferred_cutoffs: int = 0
    sorted_children: int = 0
    tt_probes: int = 0
    tt_hits: int = 0
    tt_exact_returns: int = 0
    tt_bound_returns: int = 0
    tt_hint_hits: int = 0
    tt_stores: int = 0
    tt_capacity_rejections: int = 0
    key_seconds: float = 0.0
    tt_seconds: float = 0.0
    terminal_returns: int = 0
    depth_returns: int = 0
    interrupted_iterations: int = 0
    successor_seconds: float = 0.0
    terminal_seconds: float = 0.0
    evaluation_seconds: float = 0.0

@dataclass
class EngineResult:
    move: object = None
    value: object = None
    completed_depth: int = 0
    elapsed: float = 0.0
    status: str = 'fallback'
    iterations: list = field(default_factory=list)
    optimal_moves: tuple = ()
    statistics: dict = field(default_factory=dict)
    solved_remaining: bool = False
    preferred_used: bool = False
    stop_reason: str | None = None
    interrupted_depth: int | None = None

class SearchEngine:
    """Inject a fixed evaluator with opposite scores for the two players.
    With symmetry=True, its score must also be invariant under transforms fixing the obstacle.
    """

    def __init__(self, config=None, evaluator=None, utility=None, diagnostics=False):
        self.config = config if isinstance(config, SearchConfig) else SearchConfig(**config or {})
        self.evaluator = evaluate if evaluator is None else evaluator
        self.utility = terminal_utility if utility is None else utility
        self.diagnostics = diagnostics
        self.counters = SearchCounters()
        self.tt = TranspositionTable(self.config.tt_capacity)

    def statistics(self):
        if not self.diagnostics:
            return {'enabled': False}
        seen = set()

        def retained_bytes(value):
            if id(value) in seen:
                return 0
            seen.add(id(value))
            result = sys.getsizeof(value)
            if isinstance(value, dict):
                result += sum((retained_bytes(k) + retained_bytes(v) for k, v in value.items()))
            elif isinstance(value, (tuple, list)):
                result += sum((retained_bytes(v) for v in value))
            elif hasattr(value, '__dict__'):
                result += retained_bytes(vars(value))
            return result
        return dict(enabled=True, **asdict(self.counters), tt_entries=len(self.tt.entries), approximate_tt_bytes=retained_bytes((self.tt.entries, self.tt.best_moves)))

    def fixed_depth(self, state, depth, deadline=None, preferred=None, collect_ties=False, clear_tt=True):
        if isinstance(depth, bool) or not isinstance(depth, int) or depth < 0:
            raise ValueError('depth must be a nonnegative integer')
        started = time.perf_counter()
        if clear_tt:
            self.tt.clear()
            self.counters = SearchCounters()
        counters = self.counters if self.diagnostics else None
        root_scores = [] if collect_ties or not self.config.alpha_beta else None
        result = EngineResult()
        try:
            value, move, _ = alpha_beta(state, depth, deadline=deadline, preferred_move=preferred, stats=counters, tt=self.tt if self.config.tt else None, config=self.config, calls=SearchFunctions(self.evaluator, self.utility, counters), root_scores=root_scores)
            if deadline is not None and time.perf_counter() >= deadline:
                raise StateTimeout('fixed-depth search returned late')
        except StateTimeout:
            if counters is not None:
                counters.interrupted_iterations += 1
            result.status = 'incomplete'
            result.stop_reason = 'deadline_during_iteration'
            result.interrupted_depth = depth
        else:
            result.value, result.move = (value, move)
            result.completed_depth = depth
            result.status = 'completed'
            result.stop_reason = 'fixed_depth'
            if root_scores is not None:
                result.optimal_moves = tuple((m for m, score in root_scores if score == value))
            result.solved_remaining = depth >= MAX_PLIES - state.ply
        result.elapsed = time.perf_counter() - started
        result.statistics = self.statistics()
        return result

    def search(self, state, deadline, max_depth=None, preferred=None, collect_ties=False, tie_rng=None, history=None):
        started = time.perf_counter()
        self.tt = TranspositionTable(self.config.tt_capacity)
        self.counters = SearchCounters()
        calls = SearchFunctions(self.evaluator, self.utility, self.counters if self.diagnostics else None)
        result = search(state, deadline, max_depth=max_depth, preferred_move=preferred, collect_ties=collect_ties, config=self.config, calls=calls, tt=self.tt if self.config.tt else None, history=history)
        move = result.move
        if tie_rng is not None and result.optimal_moves:
            move = tie_rng.choice(result.optimal_moves)
        iterations = [dict(depth=depth, move=m, value=value, elapsed=elapsed) for (depth, m, value), elapsed in zip(result.iterations, result.iteration_elapsed)]
        return EngineResult(move=move, value=result.value, completed_depth=result.completed_depth, elapsed=time.perf_counter() - started, status=result.status, iterations=iterations, optimal_moves=result.optimal_moves, statistics=self.statistics(), preferred_used=result.preferred_used, stop_reason=result.stop_reason, interrupted_depth=result.interrupted_depth, solved_remaining=result.status == 'completed' and result.completed_depth >= MAX_PLIES - state.ply)

class ExperimentAgent(Agent):

    def __init__(self, variant=None, evaluation_factory=None, book_factory=None):
        super().__init__()
        self.variant = dict(variant or {'variant_id': 'S0_E1_N', 'search': {}, 'evaluation': {'evaluation_id': 'E1'}, 'book': {'mode': 'N'}})
        self.name = self.variant['variant_id']
        validate_max_depth(self.variant.get('max_depth'))
        budget = self.variant.get('step_budget', 1.6)
        if isinstance(budget, bool) or not isinstance(budget, (int, float)) or (not math.isfinite(budget)) or (budget < 0):
            raise ValueError('step_budget must be finite and nonnegative')
        if budget > 1.6:
            raise ValueError('online experiment budget must not exceed 1.6 seconds')
        self.budget = budget
        self.call_count = 0
        self.last_info = None
        self.history = set()
        factory = default_evaluator if evaluation_factory is None else evaluation_factory
        self.engine = SearchEngine(SearchConfig(**self.variant.get('search', {})), evaluator=factory(self.variant.get('evaluation')), diagnostics=False)
        book_config = self.variant.get('book', {'mode': 'N'})
        self.book_hook = None
        if book_config.get('mode', 'N') != 'N' and book_factory is not None:
            self.book_hook = book_factory(book_config, self.variant)
        if book_config.get('mode', 'N') != 'N' and self.book_hook is None:
            raise ValueError("a non-N book mode requires B's book_factory(config, variant)")

    def _report(self, info, started):
        info['processing_before_report_s'] = time.perf_counter() - started
        self.last_info = info
        if self.variant.get('telemetry', True):
            print('EXP_STEP ' + json.dumps(info, separators=(',', ':')), flush=True)

    def _remember(self, state, move):
        self.history.add(repetition_key(apply_move(state, move), self.engine.config))

    def step(self, board, reserves, player, opponent):
        started = time.perf_counter()
        deadline = started + max(0.0, self.budget - min(0.05, self.budget / 10))
        ply = 2 * self.call_count + player - 1
        self.call_count += 1
        moves = get_valid_moves(board, reserves, player)
        fallback = moves[0]
        info = {'variant_id': self.name, 'ply': ply, 'completed_depth': None, 'stop_reason': 'single_move', 'interrupted_depth': None, 'status': 'single_move', 'book_queried': False, 'book_matched': False, 'book_action': 'none'}
        state = GameState.from_observation(board, reserves, player, ply)
        self.history.add(repetition_key(state, self.engine.config))
        if len(moves) == 1:
            self._remember(state, fallback)
            self._report(info, started)
            return fallback
        if time.perf_counter() >= deadline:
            info.update(status='fallback', stop_reason='deadline_before_search', completed_depth=0, value=None, search_elapsed_s=0.0, iterations=[], solved_remaining=False)
            self._remember(state, fallback)
            self._report(info, started)
            return fallback
        preferred = None
        if self.book_hook is not None and time.perf_counter() < deadline:
            info['book_queried'] = True
            try:
                decision = self.book_hook(state, tuple(moves), deadline)
            except StateTimeout:
                decision = {}
            info.update(book_matched=bool(decision.get('matched', False)), book_version=decision.get('version'), book_metadata=decision.get('metadata', {}))
            direct = decision.get('direct_move')
            if direct is not None and is_legal_move(state, direct) and (time.perf_counter() < deadline):
                info.update(status='book', stop_reason='book_direct', book_action='direct')
                self._remember(state, direct)
                self._report(info, started)
                return direct
            hint = decision.get('preferred_move')
            if hint is not None and is_legal_move(state, hint):
                preferred = hint
        result = self.engine.search(state, deadline, self.variant.get('max_depth'), preferred, history=self.history)
        if result.preferred_used:
            info['book_action'] = 'hint'
        info.update(status=result.status, completed_depth=result.completed_depth, stop_reason=result.stop_reason, interrupted_depth=result.interrupted_depth, value=result.value, search_elapsed_s=result.elapsed, iterations=[{'depth': r['depth'], 'value': r['value'], 'elapsed': r['elapsed']} for r in result.iterations], solved_remaining=result.solved_remaining)
        move = result.move if result.move in moves else fallback
        self._remember(state, move)
        self._report(info, started)
        return move
EXPERIMENT_VARIANT = {'book': {'mode': 'N'}, 'book_hash': None, 'config_hash': '7706a3a9036bbce445da349c967113b7a31fc48a5893fa97df350544a73a7b66', 'evaluation': {'evaluation_id': 'E2'}, 'parent_variant': 'S2_E1_N', 'search': {'alpha_beta': True, 'key_mode': 'tuple', 'ordering': True, 'preferred_first': True, 'reuse_results': True, 'symmetry': True, 'tt': True, 'tt_capacity': 50000}, 'step_budget': 1.6, 'telemetry': True, 'variant_id': 'S4_E2_N'}

@register_agent('student_agent')
class StudentAgent(ExperimentAgent):

    def __init__(self):
        super().__init__(EXPERIMENT_VARIANT, make_evaluator, None)
