# Search Test Suite

Search test suite runner for measuring the search performance of Reversi (Othello) AI engines. Test positions are loaded from OBF (Othello Board Format) files in the `problem/` directory at the project root.

## Command Line Options

| Option | Description | Default |
|--------|-------------|---------|
| `--depth` or `-d` | Maximum search depth in plies | 60 |
| `--time` or `-t` | Search time limit per position in milliseconds (conflicts with `--depth` and `--selective-only`) | - |
| `--hash-size` | Transposition table size in MB | 1024 |
| `--threads` | Number of parallel search threads | System default |
| `--pin-threads` | Bind each search thread to its own CPU: one per core, largest L3 cache first, SMT siblings last (Windows only) | Off |
| `--problem` | Problem set to run: preset name or `.obf` file path. Repeatable. | All `.obf` files in problem directory |
| `--problem-dir` | Path to the directory containing `.obf` problem files | Auto-discovered |
| `--verbose` or `-v` | Enable verbose output with per-iteration search statistics | Off |
| `--multipv` | Multi-PV mode: score every legal move and compare against OBF per-move scores | Off |
| `--move-loss` | Solve each move an endgame level chooses, and report how good the moves are per level | Off |
| `--solve-reference` | Judge each endgame level against the run's own exact solve instead of the OBF score (for positions without exact scores) | Off |
| `--selective-only` | Skip the exact solve at the end of the endgame ladder; judge the levels against the OBF score | Off |

### Presets

The `--problem` option accepts the following preset names:

| Preset | Description |
|--------|-------------|
| `fforum` | Loads all FFO Forum files (`fforum-1-19.obf` through `fforum-60-79.obf`) |

Any other name is treated as `<name>.obf` in the problem directory. You can also pass a direct path to any `.obf` file.

### Problem Directory Discovery

The problem directory is located automatically by checking, in order:

1. A `problem/` directory next to the executable
2. A `problem/` directory in the current working directory
3. The path specified by the `SEARCH_TEST_PROBLEM_DIR` environment variable

Use `--problem-dir` to override this search.

## Examples

### Run all problem files with default settings

```bash
cargo run -p search-test --release
```

### Run with search depth and larger hash table

```bash
cargo run -p search-test --release -- --depth 20 --hash-size 2048
```

### Run with a per-position time limit in milliseconds

```bash
cargo run -p search-test --release -- --problem fforum --time 1000
```

### Run a specific preset

```bash
cargo run -p search-test --release -- --problem fforum
```

### Run multiple problem sets

```bash
cargo run -p search-test --release -- --problem fforum --problem hard-20
```

### Run a custom OBF file

```bash
cargo run -p search-test --release -- --problem /path/to/custom.obf
```

### Verbose output with per-iteration details

```bash
cargo run -p search-test --release -- --problem fforum -v
```

### Multi-PV per-move comparison

```bash
cargo run -p search-test --release -- --problem fforum-1-19.obf --depth 12 --multipv
```

## Output Format

Results are displayed per file, each with a tabular section:

- **#**: Line number within the OBF file
- **Depth**: Search depth achieved (`@Mid` for a midgame search, `@NN%` for a selective endgame level)
- **Time(s)**: Time taken to solve the position
- **Nodes**: Number of positions searched
- **NPS**: Nodes per second (search speed)
- **Line**: Principal variation (best move sequence)
- **Score**: The engine's evaluated score
- **Expected**: The known optimal score and best moves

When multiple files are loaded, an overall statistics summary is printed at the end.

### Multi-PV Mode

With `--multipv`, the search scores every legal root move. Each completed
non-pass position prints a table comparing those scores with the OBF entry:

- **Move**: The candidate move from the engine's Multi-PV output (already
  sorted by descending searched score).
- **Searched**: The engine's score for that move, color-coded by its
  ±3 / ±6 / ±9 accuracy against the OBF expected score.
- **Expected**: The OBF-listed score for that move, or `-` if the OBF entry
  did not enumerate it.
- **Δ**: Absolute difference between Searched and Expected, or `-` when not
  comparable.

If the search stops before it scores every legal move in one iteration, the
case is marked `Multi-PV incomplete`. The `### Multi-PV Statistics` block
reports completed positions out of all non-pass positions. Its move count,
MAE, and ±3 / ±6 / ±9 accuracy use only OBF-listed moves from completed
positions. When no moves can be compared, MAE and accuracy are shown as `N/A`.

Notes:

- Multi-PV multiplies root-move work by the branching factor, so pair it with
  low `--depth` (e.g. 10–14) for interactive iteration.
- When both `--multipv` and `--verbose` are set, the Multi-PV per-case format
  wins and the verbose iteration table is suppressed.
- Pass positions print a single `### #N (PS, ...)` line and are excluded from
  Multi-PV statistics.

### Verbose Mode

With `-v`/`--verbose`, each test case displays:

- The board position
- A per-iteration table showing delta values for each iterative deepening step:
  - **depth**: Search depth (with `@Mid` for a midgame search or `@NN%` for a selective endgame level)
  - **score**: Best score at this iteration
  - **best**: Best move found
  - **nodes**: Nodes searched in this iteration (not cumulative)
  - **time**: Wall time of this iteration (not cumulative)
  - **TT%**: TT hit rate (hits / probes)
  - **ProbCut%**: ProbCut cutoff rate
  - **ETC%**: Enhanced Transposition Cutoff rate
  - **Stab**: Stability cutoff count
  - During midgame iterations, **nodes** includes helper work. **TT%**, **ProbCut%**, **ETC%**, and **Stab** describe the main thread. Endgame iterations and the **total** row include counters from all threads.
- A **total** row for the entire search, even if no iteration completed. It includes work done by midgame helpers after their last reported iteration and work spent on interrupted iterations.
- The final score, move, node count, elapsed time, NPS, and sampled TT fill rate
- Aggregate search counter statistics (TT hit rate, ProbCut rate, ETC rate, stability cuts)

## Performance Metrics

After each file section, aggregate statistics are displayed:

- **Total time**: Combined solving time for all positions
- **Total nodes**: Total positions searched
- **NPS**: Average search speed
- **Best move**: Percentage of positions where the best move was found
- **Top 2/3 move**: Percentage where one of the top moves was found
- **Score accuracy**: Percentage of positions solved within various error margins
- **MAE**: Mean Absolute Error of scores
- **RMSE**: Root mean squared error of scores

### Endgame Levels

If the search reaches the endgame, an `### Endgame Levels` table follows, with
one row per selectivity level. Each row counts only that level's own
iteration; nodes and time do not include earlier levels.

- **exact**: Positions where the level's score equals the expected score (the OBF score, or the run's own exact solve with `--solve-reference`)
- **MAE**: Mean absolute score error at that level
- **W/D/L flips**: Positions where the level's score and the expected score differ in sign (win, draw, or loss)
- **best move** / **move loss**: With `--move-loss` only. How often the level's move is optimal, and how many discs it loses on average. Moves other than the OBF's best move are solved exactly after the timed search, so this adds run time but does not change the measured nodes or time.
- **nodes** / **time**: Work spent on the level

## References

- [FFO test suite](http://radagast.se/othello/ffotest.html)
- [Edax test results](https://github.com/abulmo/edax-reversi/tree/master/problem)
