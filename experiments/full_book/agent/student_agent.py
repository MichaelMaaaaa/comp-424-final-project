import base64
import zlib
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
EXPERIMENT_VARIANT = {'book': {'mode': 'N'}, 'book_hash': None, 'config_hash': '7706a3a9036bbce445da349c967113b7a31fc48a5893fa97df350544a73a7b66', 'evaluation': {'evaluation_id': 'E1'}, 'parent_variant': 'S2_E1_N', 'search': {'alpha_beta': True, 'key_mode': 'tuple', 'ordering': True, 'preferred_first': True, 'reuse_results': True, 'symmetry': True, 'tt': True, 'tt_capacity': 50000}, 'step_budget': 1.6, 'telemetry': True, 'variant_id': 'S4_E1_Dfull'}

# Position book (test build): direct mode over every analysed collected position.
BOOK_VERSION = '58271cb56658'
BOOK_DATA = (
    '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',
    'HQZpuW9SU/OV+tXFmprXHhw0pCfR1FTlpEnPgw3pWc9rHsA9YS7PXSJ16ZQ5gANzjZLXPOC8ZqBS',
    'IVCp5MuOVvgITRsqRnudX0O2C5pClWqv881prUkKB0Kqq78FCa3Z5pLZ5y6ZFV3N+7yruWzv1rg4',
    'YPNV+HN2n7ijA4kd+aN5QqXaOT+iJD37atKzT0nPKk/PvvT0hDZ96+YkfuN1dGk/4gZa9N7akTeA',
    'kJXBzovRaFafZvwL1iH/jtBfW8el9mNcKtHUTSedMPLbF1yq19QY09RkKe6TSv06orWf7ftOlDEI',
    'ZWxH/hakVxPMnHn7rjKt1ke0r+773me175hV4zwO1ncngLQaj/dD7zvmt5Yu7RO61HiCsF0Z21/7',
    'LK6Mi7ua90lX83wlsKgSsyP/tpUujfos2ZFXtehbZMl0/9H0VzlXDSPa94xoi2ubZO368FElXdpn',
    'PdgxpqnjPWTtm/DXSrq0z3qwJzmpUI3bke/Mamq+9tOoer+plFh/KkRTQ0tUvX/WJ1xFtPYJ0co1',
    'NQSamte09NeZtkAZC9kRiY334VWgqkeyIxcxuhRbVaod+QavjPmBtYVo7YO2H3qfe3oG2fdYzrkZ',
    '+bTA84jrnFRGsS/9NYtdMgfUJbOqw/iARiebLzilGJkcHeAipRghUIyGj3yLktcccH/N9fdrYopR',
    '5AXtnO9KK8asv+ZA+msWM6IDNSM6CJ05TVFs3L4JX8ooRpaPELGaQbMjFWaD/Ec/cHUdtUTrgBGt',
    'LrUmDuhN+Sf11xyw6qkaFnYgqubzWhPYt/If5VqTRdMGxNspzJKwBs3i/Dkw7ylSqc21kjtkttoV',
    'I8Rq3wesB3sN0TpQE62DiKdnWVfzgatfEV9jKzc+aHb7ai51EPPXhJIeWwM1lzqgXKpTTL5DjjuX',
    'oRjqv7K01jRca/o5H5S7DVQZyznxm0ndxxdFGUsdNESOqVQYds4nK1nYAWFhI7qv2TpD3Wef54eV',
    'FO2AUrREMUqUIYzCDvDxJfytIW+oexPuShAcJq8Y7ZzHEcUoPjETi6UOHNFay6UO4lwqtrICds6r',
    'lVzqwDygJD0H3NNzvdokFKNYTfCBMPuOwcEhwojae+tC5jGtCcm84ACeo+Q1h5TXDNZbzKjxodXU',
    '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',
    'jvyBe80CfQsZfXs28v8BKJsdFA==',
)
BOOK_KEY_BYTES = 56


def _book_move_from_code(code):
    source, rest = divmod(code, 48)
    destination, size = divmod(rest, 3)
    return Move(None if source == 0 else divmod(source - 1, BOARD_SIZE), divmod(destination, BOARD_SIZE), size)


def _book_load():
    raw = zlib.decompress(base64.b64decode(''.join(BOOK_DATA)))
    step = BOOK_KEY_BYTES + 2
    return {tuple(raw[i:i + BOOK_KEY_BYTES]): _book_move_from_code(int.from_bytes(raw[i + BOOK_KEY_BYTES:i + step], 'big'))
            for i in range(0, len(raw), step)}


def _book_hook(table):
    """Return the stored move for this position, in its own orientation, if it is legal."""

    def hook(state, moves, deadline):
        key, transform = canonicalize(state)
        move = table.get(key)
        if move is None:
            return {'matched': False, 'version': BOOK_VERSION}
        actual = inverse_transform_move(move, transform) if transform else move
        return {'matched': True, 'version': BOOK_VERSION, 'direct_move': actual if actual in moves else None}
    return hook

@register_agent('student_agent')
class StudentAgent(ExperimentAgent):

    def __init__(self):
        super().__init__(EXPERIMENT_VARIANT, make_evaluator, None)
        self.book_hook = _book_hook(_book_load())
