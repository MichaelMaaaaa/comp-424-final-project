# Agent design

The final [B190 agent](../agents/student_agent.py) contains its search implementation and lookup tables in one submission file. It accepts observation arrays through `StudentAgent.step(board, reserves, player, opponent)`. The framework supplies the legal-action interface, registration and game rules.

## One decision

The agent obtains legal actions and keeps a fallback before searching. It converts the observation into a state with cached top pieces, occupancy masks and the E1 score, then searches successively deeper trees. A new root move is committed only after the entire iteration finishes before the cooperative deadline. An interrupted iteration leaves the previous completed result intact.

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

If the framework supplies one legal action, the agent returns it directly. Otherwise, the initial saved move is the fallback, replaced by each completed iteration. The nominal budget is 1.9 seconds, with a 0.05-second reserve: the cooperative search deadline is 1.85 seconds after entry to `step()`. Recorded whole-step measurements include final processing and telemetry; see the [final measurements](../results/README.md#budget-study-performance).

## Search and move ordering

Negamax expresses both players' decisions with one recursive search. Alpha-beta pruning skips branches that cannot improve the current decision. Iterative deepening supplies the previous iteration's best move as a preferred move.

The preferred child is constructed and searched before the remaining children are scored and sorted. A cutoff at that child avoids the remaining ordering work. For other children, terminal outcomes and static evaluations computed during ordering are retained and reused where applicable in the recursive call. Ordering-score ties use the implementation's deterministic move code.

The transposition table stores values and bounds at a specified remaining depth, together with best-move hints. Its capacity is 50,000 entries. Numeric entries use the complete tuple state key; board orientations are canonicalized using transformations that preserve the obstacle. Stored moves are transformed back before use. The table is shared across iterations within one decision, and a fresh table is used for the next decision.

Implementation: `search()`, `alpha_beta()`, `search_children()`, `order_moves()`, `search_key()` and `TranspositionTable` in the [submission file](../agents/student_agent.py).

## Evaluation and terminal states

For each visible top piece, E1 adds its obstacle-free line participation and a size contribution. From player 1's perspective,

$$
E_1(s)=\sum_{i\,\text{occupied}}\sigma_i\left(1000d_i+w_{\mathrm{size}(i)}\right),
\qquad w=(1,20,100),
$$

where $\sigma_i$ is $+1$ for player 1 and $-1$ for player 2, and $d_i$ is the number of rule-valid winning lines through cell $i$ that avoid the obstacle. The sign reverses for player 2. The selected evaluation uses the original arithmetic for these contributions.

Terminal outcomes are checked separately. A win has utility `100000 - ply`, a loss `-100000 + ply`, and a draw zero. This prefers earlier wins and later losses among terminal continuations. Moving a piece is evaluated after the complete lift-and-place operation, including lines exposed by the move. The [game rules](../game_rules.txt) define the referee's outcome.

## Repetition handling

The agent records canonical identities of positions supplied to `step()` and positions after its own moves. These include the board, reserves and side to move, and omit the absolute ply count. During search, a child matching recorded history receives value zero. This discourages returning to the same positions when a favorable continuation is available.

This is a search policy. The referee does not end a game merely because a position repeats; the ordinary ply cap remains a separate rule.

## Exact lookup tables

The final implementation combines five mechanisms:

| Mechanism | Computation |
|---|---|
| Incremental top state | Update only cells changed by a move |
| Win-mask table | Look up length-3 and length-4 line flags for a player's occupancy mask |
| Arithmetic contributions | Keep the original E1 cell formula |
| Delta evaluation | Subtract old and add new contributions on changed cells |
| Stack tables | Look up top decoding and pop/push transitions for finite local stacks |

The tables are built by enumerating finite rule domains offline:

- Each of the three size slots is empty, player 1, or player 2, giving `3^3 = 27` ordinary stacks. For each stack, enumerate its top piece, three possible removals, and two players × three possible insertions. The move generator still decides which operations are legal. The obstacle is handled separately.
- Enumerate all `2^16 = 65,536` occupancy masks of the board. Store whether each mask contains a length-3 or length-4 line. Player masks exclude the obstacle.
- Embed the stack tables and hexadecimal win-mask payload inside the submission file. Import decodes the win payload; it does not regenerate every mask online.

The tables encode exact rule computations and require no runtime file reads. The [results](../results/README.md#comparisons-supporting-the-design) summarize their measured effect.

## Single-file implementation

The final agent does not load or query a position book. Its embedded tables accelerate local state operations while online search selects the move. All state, search, evaluation, and table logic needed for grading is contained in `student_agent.py`.

The [results page](../results/README.md) connects this implementation to the measured B190 outcomes and the comparisons used to choose the final configuration.
