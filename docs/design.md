# Agent design

Our [final agent](../agents/student_agent.py) contains its search implementation and precomputed rule tables in one submission file. It accepts observation arrays through `StudentAgent.step(board, reserves, player, opponent)`. The framework supplies the legal-action interface, registration and game rules.

## One decision

The agent obtains legal actions and keeps a legal fallback move before searching. It converts the observation into a game state with cached top pieces, occupancy masks and an evaluation score based on line counts and piece size, then searches successively deeper trees. A top piece is the uncovered piece at the top of a stack. The saved move is updated only after the entire iteration finishes before the search deadline. An interrupted iteration leaves the previous completed result intact.

```mermaid
flowchart TD
    A["Observation and legal fallback"] --> B["Build cached state"]
    B --> C["Search next depth"]
    B -->|Budget exhausted| E["Return saved move"]
    C -->|Iteration completed in time| D["Save move"]
    D -->|Search continues| C
    C -->|Deadline reached| E
    D -->|Search finished| E
```

If the framework supplies one legal action, the agent returns it directly. Otherwise, the initial saved move is the fallback, replaced by each completed iteration. The nominal move budget is 1.9 s, with a 50 ms internal reserve: the search deadline is 1.85 s after entry to `step()`. Move time measures the complete `step()` call, including final processing and recording search statistics; see the [final measurements](../results/README.md#budget-study-performance).

## Search and move ordering

The agent uses negamax with alpha-beta pruning and iterative deepening. Negamax expresses both players' decisions with one recursive search. Alpha-beta pruning skips branches that cannot improve the current decision. The preferred move comes from the previous completed iteration or the transposition table.

The successor of the preferred move is constructed and searched before the remaining successor states are scored and sorted. An alpha-beta cutoff at that successor avoids the remaining ordering work. For other successor states, terminal outcomes and evaluation scores computed during ordering are retained and reused where applicable in the recursive call. Ordering-score ties use the implementation's deterministic move code.

The transposition table stores search values and bounds at a specified remaining search depth, together with best-move hints. Its capacity is 50,000 entries. Numeric entries use the complete tuple state key; symmetry reduction uses rotations and reflections that preserve the obstacle. Stored moves are transformed back before use. The table is shared across iterations within one decision, and a fresh table is used for the next decision.

Implementation: `search()`, `alpha_beta()`, `search_children()`, `order_moves()`, `search_key()` and `TranspositionTable` in the [submission file](../agents/student_agent.py).

## Evaluation and terminal states

For each top piece, the evaluation function adds a line-count term and a piece-size term. Let $V(s)$ denote the occupied squares excluding the obstacle. From player $p$'s perspective,

$$
E(s,p)=\sum_{x\in V(s)}\sigma_p(x)\left(1000d_o(x)+q_{\operatorname{size}(x)}\right),
\qquad (q_S,q_M,q_L)=(1,20,100),
$$

where $\sigma_p(x)$ is $+1$ when the top piece on square $x$ belongs to player $p$ and $-1$ otherwise, and $\operatorname{size}(x)$ is that piece's size. The line count $d_o(x)$ is the number of possible winning lines through square $x$ that avoid obstacle $o$; it does not depend on the pieces currently blocking those lines. The piece-size weights $(q_S,q_M,q_L)=(1,20,100)$ correspond to small, medium and large pieces. Switching the evaluated player reverses the sign. The selected evaluation uses the original arithmetic for these contributions.

Terminal outcomes are checked separately. With $U_{\mathrm{win}}=100000$, a win has terminal utility $U_{\mathrm{win}}-t$, a loss $-U_{\mathrm{win}}+t$, and a draw zero, where $t$ is the number of completed plies from the start of the game. One ply is one player's action. This prefers earlier wins and later losses among terminal continuations. A board move is evaluated after the complete lift-and-place operation, including lines exposed by the move. The [game rules](../game_rules.txt) define the referee's outcome.

## Repetition handling

The agent records canonical position keys for positions supplied to `step()` and positions after its own moves. These keys include the board, reserves and player to move, and omit the absolute ply count. During search, a successor state matching recorded history receives value zero. This repetition heuristic discourages returning to the same positions when a favorable continuation is available.

This is a search policy. The referee does not end a game merely because a position repeats; the ordinary ply cap remains a separate rule.

## Precomputed rule tables

The final implementation combines five mechanisms:

| Mechanism | Computation |
|---|---|
| Incremental updates to top-piece information | Update only squares changed by a move |
| Winning-line lookup table | Look up length-3 and length-4 line flags for a player's occupancy mask |
| Direct calculation of piece contributions | Keep the original evaluation formula for each top piece |
| Incremental evaluation | Subtract old and add new contributions on changed squares |
| Stack lookup tables | Look up top-piece decoding and pop/push transitions for finite local stacks |

The tables are built by enumerating finite rule domains offline:

- Each of the three size slots is empty, Player 1, or Player 2, giving `3^3 = 27` ordinary stacks. For each stack, enumerate its top piece, three possible removals, and two players × three possible insertions. The move generator still decides which operations are legal. The obstacle is handled separately.
- Enumerate all `2^16 = 65,536` occupancy masks of the board. Store whether each mask contains a length-3 or length-4 line. Player masks exclude the obstacle.
- Embed the stack lookup tables and hexadecimal winning-line payload inside the submission file. Import decodes the winning-line payload; it does not regenerate every mask online.

The tables encode exact rule computations and require no runtime file reads. The [results](../results/README.md#comparisons-supporting-the-design) summarize their measured effect.

## Single-file implementation

The final agent does not load or query an opening book. Its embedded rule tables accelerate local state operations while online search selects the move. All state, search, evaluation, and table logic needed for grading is contained in `student_agent.py`.

The [results page](../results/README.md) connects this implementation to the final agent's measured outcomes and the comparisons used to choose the final agent configuration.
