# datagen

A tool for generating and processing Reversi AI neural network training data.

## Commands

### selfplay

Generates game data through AI self-play for neural network training. The self-play process works by having the AI play against itself. It can either generate a specified number of games or play through a list of predefined opening sequences. Key characteristics include:

- Early game moves (first 14-49 plies) are selected randomly to ensure diversity in the training data when not using predefined openings: the first `--uniform-moves` uniformly from all legal moves, the rest from the best moves of a Multi-PV search.
- Subsequent moves use the AI search algorithm to find optimal plays
- Each position is recorded with evaluation scores and game outcome information

```bash
datagen selfplay --games 100000 --hash-size 128 --mid-depth 12 --end-depth 21 --prefix game --output-dir ./data
```

To use predefined openings:

```bash
datagen selfplay --openings openings.txt --resume --hash-size 128 --mid-depth 12 --end-depth 21 --prefix game --output-dir ./data
```

#### Options

- `--games`: Number of games to generate (ignored if `--openings` is used). Default: 100,000,000.
- `--games-per-file`: Number of games to store in each output file (1-65,535; default: 10,000).
- `--hash-size`: Transposition table size in MB for the search algorithm (default: 512).
- `--mid-depth`: Midgame search depth (1-60; default: 12).
- `--end-depth`: Endgame search depth. Single value for all selectivities, or 5 comma-separated values for per-selectivity configuration (Level1,Level2,Level3,Level4,None) (default: 21).
- `--prefix`: Output file prefix for generated data files (default: machine hostname).
- `--output-dir`: Required output directory where game data will be stored.
- `--openings`: Optional path to a file containing opening sequences. If provided, selfplay will iterate through these openings instead of generating a set number of games.
- `--resume`: Resume selfplay from the last processed opening in the `--openings` file. Requires `--openings` to be set (default: false).
- `--uniform-moves`: Number of leading random moves drawn uniformly from all legal moves (0-60; default: 8).
- `--random-depth`: Depth of the Multi-PV search that scores the candidates for the remaining random moves (1-60; default: 6).
- `--random-top`: Draw each of those random moves from at most this many best moves (default: 3).
- `--random-margin`: Draw each of those random moves from moves scoring within this many discs of the best move (default: 3).

#### Data format

Each board position is a 27-byte record. Multi-byte values use little-endian byte order, and
the field order matters — see `src/record.rs` (module docs and `*_OFFSET` constants).

| Offset | Field | Type |
|--------|-------|------|
| 0-7 | Player bitboard | u64 LE |
| 8-15 | Opponent bitboard | u64 LE |
| 16-19 | Evaluation score | f32 LE |
| 20 | Game score | i8 |
| 21 | Ply | u8 |
| 22 | Random-move flag | u8 |
| 23 | Best move (square index) | u8 |
| 24 | Side to move (0 = Black, 1 = White) | u8 |
| 25-26 | Game id | u16 LE |

### opening

Generates one Reversi opening sequence per distinct position reached at exactly a specified depth, starting with F5 as the first move.

```bash
datagen opening --depth 9 > openings.txt
```

#### Options

- `--depth`: Number of moves in each sequence, including the first F5 (required, 1-20)

### probcut

Generates training data for calculating ProbCut parameters. This command analyzes game positions with multiple search depths to create correlation data between shallow and deep search results.

```bash
datagen probcut --input ./games.txt --output ./probcut_training_data.csv
```

#### Options

- `--input`: Input file containing game sequences (one move sequence per line, moves in algebraic notation like "f5d6c3")
- `--output`: Output CSV file containing the training samples

#### Data format

Midgame CSV format has the following columns:

- `game`: One-based line number of the source game
- `ply`: Move number in the game (0-59)
- `shallow_depth`: Search depth for shallow search
- `shallow_score`: Score of the shallow search, in discs
- `deep_depth`: Search depth for deep search
- `deep_score`: Score of the deep search, in discs
- `diff`: Score difference between deep and shallow search results

### fit-probcut

Fits the midgame ProbCut parameters from a CSV produced by `probcut` and writes
the Rust `PROBCUT_PARAMS` block to stdout. Diagnostics go to stderr, so the
source block can be redirected independently.

```bash
datagen fit-probcut --input ./probcut_training_data.csv > probcut_params.rs
```

CSVs without the `game` column are rejected; regenerate them with the current
`probcut` command.

### Midgame ProbCut

Midgame ProbCut uses the same visited-node conditional modeling workflow as
Endgame ProbCut:

```bash
# Deterministic game corpus for reproducible tracing.
cargo run -p datagen --release -- midgame-games \
    -o games.txt --games 1000 --seed 20261213 --depth 6 --uniform-moves 8
# Tree samples from the fitting folds (needs the `trace` feature).
cargo run -p datagen --release --features trace -- midgame-trace \
    -i games.txt -o midgame-trace-train.csv --fit-folds \
    --roots 300 --root-depth 16 --root-min-ply 8 --root-max-ply 44 \
    --one-in 64 --sample-max-depth 14
# Holdout trace for validation.
cargo run -p datagen --release --features trace -- midgame-trace \
    -i games.txt -o midgame-trace-holdout.csv \
    --roots 100 --root-depth 16 --root-min-ply 8 --root-max-ply 44 \
    --one-in 64 --sample-max-depth 14
# Fit the location-scale model and print the Rust block.
cargo run -p datagen --release -- fit-midgame-probcut \
    -i midgame-trace-train.csv --validate midgame-trace-holdout.csv > midgame_model.rs
```

- `midgame-games`: plays `--games` deterministic games from `F5` + uniform
  opening moves (`--uniform-moves`, seeded by `--seed`) at fixed `--depth`,
  writing one move sequence per line independent of `--threads`.
- `midgame-trace`: searches midgame roots single-threaded at `--root-depth`
  (for deterministic sampling) and records ProbCut attempts whose board hash is
  divisible by `--one-in`. It samples up to 200,000 attempts per depth across
  all roots and reports when the limit applies. If a single root exceeds this
  limit at any depth, tracing stops before writing the CSV. Increase
  `--one-in` to sample fewer attempts. `--max-per-depth` limits distinct
  boards per depth after sampling. Fixed-depth searches with ProbCut disabled
  supply the target score and the verification score. At depths 4 and 5, the
  verification score is the corrected static evaluation from the trace. Output
  has a `# weights=<main>` header followed by 13 columns:
  `game,ply,depth,s0,verify,deep,beta,cut_node,total_mobility,empty_corners,exposed_x,engine_cut,replayed_cut`.
- `fit-midgame-probcut`: fits `MidgameVerifyModel` (`mean` over
  `[1, depth mod 2, cut_node, clamp((s0 - beta)/16, 0, 1)]` and `ln_sigma` over
  `[1, (pc_depth - 2)/2, bucket_gap, (min(ply, 44) - 30)/30, clamp((10 - rem)/10, 0, 1), total_mobility/20, empty_corners/4]`, where `bucket_gap = ((depth % 6) - 2.5) * 0.2` when `pc_depth > 0`, `0` otherwise)
  on `0 <= verify - beta <= 32` using the hybrid asymmetric Student-t (`nu = 6`)
  + tail-weighted BCE loss, and replays per-depth-band cut decisions to stderr.

### Endgame ProbCut

Endgame ProbCut is fitted on positions traced from the engine's own search
tree. Each position is labeled by an exact solve, so any game records can
supply the roots.

- Games are split into five folds by `game_fold`. Fold 4 is never used for
  fitting, only for evaluation.
- Endgame ProbCut starts at 13 empties. The static screen (`s0`) uses
  `EvalMode::Small`, which falls back to the main network outside plies 30–49.
  Depth-2 verification (`s2`) always uses the main network.

```bash
# Tree samples from the fitting folds (needs the `trace` feature).
cargo run -p datagen --release --features trace -- endgame-trace     -i games.txt -o trace-train.csv --fit-folds     --roots 1500 --root-min-empties 20 --root-max-empties 30     --one-in 256 --max-per-empties 20000
# The same from the holdout fold, for validation.
cargo run -p datagen --release --features trace -- endgame-trace     -i games.txt -o trace-holdout.csv     --roots 500 --root-min-empties 20 --root-max-empties 30     --one-in 256 --max-per-empties 20000
# Fit, report calibration, and print the generated block.
cargo run -p datagen --release -- fit-endgame-probcut     -i trace-train.csv --validate trace-holdout.csv > endgame_model.rs
```

Replace the block from `// Generated by` through `ENDGAME_VERIFY_MODEL` in
`crates/reversi-core/src/probcut/endgame.rs`. The generated block records
both weight filenames. A unit test checks them against the engine.
Review the suggested screen quantiles separately before changing `SCREEN_MARGINS`.

#### Subcommands

- `endgame-trace`: runs Level1 to Level4 solves from game positions and
  records the ProbCut attempts whose position hash is divisible by
  `--one-in`.
  - Options: `-i, --input <INPUT>`, `-o, --output <OUTPUT>`, `--roots <N>`
    (default: 400), `--root-min-empties <N>` (default: 20),
    `--root-max-empties <N>` (default: 24), `--fit-folds` (draw roots from
    the fitting folds instead of the holdout fold), `--one-in <N>` (default:
    64), `--sample-max-empties <N>` (keep attempts with at most this many
    empties; default: 60), `--max-per-empties <N>` (default: unlimited), and
    `--threads <N>` (default: available parallelism).
  - Sampling: for each empty count, reservoir sampling keeps up to 200,000
    attempts across all roots. The command reports how many attempts it
    sampled when the limit applies. If a single root exceeds the buffer
    limit for one empty count, tracing stops before writing the CSV.
    Increase `--one-in` to sample fewer attempts. `--max-per-empties`
    limits distinct boards after sampling.
  - Labeling: positions with 24 or more empties are solved one at a time
    with every thread; the rest are solved in parallel, one thread each.
  - Output: a `# weights=<main>,<small>` line, then a CSV header row and one row per
    attempt with 12 columns: `game,empties,s0,s2,exact,beta,selectivity,cut_node,total_mobility,empty_corners,engine_cut,replayed_cut`.
  - Check: `engine_cut` records the search decision. `replayed_cut` applies
    the thresholds to the full set of legal moves. Both values stay in the
    CSV. The mismatch count excludes attempts skipped by a transposition
    table bound and attempts where enhanced transposition cutoff (ETC)
    removed moves. The diagnostic reports these groups separately, counting
    a skipped attempt only once.
- `fit-endgame-probcut`: fits the compact 4-parameter verification model
  (`mean: [1, u, clamp((s0 - beta)/16, 0, 1)]` and `sigma0`) of the main
  network against the
  board-volatility prior `VOLATILITY` (`total_mobility`, `empty_corners`, `u²`).
  Fitting and validation ignore rows below the search's minimum ProbCut depth.
  - Verification model: `exact − s2`, fitted with a hybrid asymmetric
    Student-t (`nu = 6`) + tail-weighted binary cross-entropy loss.
  - Screen margins: empirical upper quantiles of `s2 − s0` at `SCREEN_RATES`,
    printed as a comment alongside the model.

  Diagnostics go to stderr: cut decisions of every level replayed on the
  held-out games and, with `--validate`, on another trace. The Rust block
  goes to stdout.
- `endgame-holdout`: writes one position per game as OBF, scored with the
  game's move and result, for `search-test`.
  - Options: `-i, --input <INPUT>`, `-o, --output <OUTPUT>`, `--count <N>`
    (default: 400), `--min-empties <N>` (default: 20), `--max-empties <N>`
    (default: 26), and `--fit-folds` (draw from the fitting folds instead of
    fold 4).
  - Games whose record stops before the end (a resignation, a time loss) have
    no result and are left out; their number is printed to stderr.
  - The score is exact only for endgame-corrected games; otherwise run
    `search-test` with `--solve-reference`.

#### Calibrating the tail schedule

`TAIL_LEVELS`, `TAIL_EMPTY_SLOPE`, and `TAIL_PARITY_BUMP` in `endgame.rs` are
calibrated so that each level's root score is exact with its stated probability
(73%, 86%, 95%, 99%). Level4 is the exception: it is deliberately stricter than
its 99% point (see `TAIL_LEVELS`). A refit changes the scale of `sigma0`, so
recheck the schedule after each refit. To check a schedule:

1. Export positions with `endgame-holdout`.
2. Label them once with a full `search-test --solve-reference` run. Its `Score`
   column is the exact score.
3. Check each candidate schedule with `search-test --selective-only`. It stops
   before the exact solve and judges the levels against the labels, so it is
   fast.

### shuffle

Shuffles and redistributes game records from input files into a new set of output files. This is useful for preparing training data by randomizing the order of game records and potentially splitting them into a different number of files.

```bash
datagen shuffle --input-dir ./data --output-dir ./shuffled_data --pattern "*.bin" --files-per-chunk 10 --num-output-files 50
```

To filter out lower-quality records while shuffling:

```bash
datagen shuffle --input-dir ./data --output-dir ./filtered_data --min-ply 8 --max-score-diff 12 --drop-random --keep-above-ply 50
```

By default, the command refuses to run when the output directory already contains any
`shuffled_*.bin` files. To add newly shuffled inputs to an existing dataset, opt in with
`--append`:

```bash
datagen shuffle --input-dir ./more_data --output-dir ./shuffled_data --append
```

Append mode validates every existing shard before writing. Names must use the canonical
`shuffled_00000.bin` form, shard sizes must be multiples of the 27-byte record size, and shard
indices must fit the resolved output layout. Existing data is never truncated, rebalanced, or
rewritten.

When `--append` is used without `--num-output-files`, the layout is inferred as one more than the
highest existing shard index. This preserves the previous layout on repeated invocations. An
explicit `--num-output-files` overrides inference, so provide the existing layout's matching file
count when overriding it; append is rejected if any existing shard index falls outside that count.

#### Options

- `--input-dir`: Input directory containing the game data files to be shuffled.
- `--output-dir`: Output directory where the shuffled game data files will be stored. This directory will be created if it doesn't exist.
- `--pattern`: Glob pattern to match input files within the `input-dir` (default: "*.bin").
- `--files-per-chunk`: Number of input files to read and shuffle in memory at a time (default: 10). Adjust based on available memory and the size of your input files.
- `--num-output-files`: Optional number of output files to create. Fresh runs default to the number of input files. Append runs with existing shards infer the count from the highest existing index unless this option is provided.
- `--append`: Validate existing `shuffled_*.bin` files and append new records to them. Without this flag, existing shuffle output causes the command to fail.
- `--min-ply`: Drop records from earlier plies than this threshold. Useful for excluding highly unstable opening positions (default: 0).
- `--max-score-diff`: Drop records where the absolute difference between the stored evaluation score and the final game score exceeds this threshold. Records with unavailable game scores are kept.
- `--drop-random`: Drop records whose move was selected randomly during self-play instead of by search.
- `--keep-above-ply`: Keep all records with ply >= this value, bypassing `--drop-random` and `--max-score-diff` filters. Useful for preserving high-quality endgame solver results unconditionally. Note that `--min-ply` still applies independently.

Filtering is applied while reading the serialized records, so large datasets can be filtered without fully deserializing every record into an intermediate structure. The shuffle summary reports how many records were dropped by each filter, how many records and bytes were added by the current invocation, and the post-append totals for the dataset and each shard.

### score-openings

Enumerates every unique board position reachable within a given number of plies from the initial position and scores each one with the search algorithm. Symmetric positions are canonicalized via board uniqueness, so each equivalence class is evaluated only once. If the output file already exists, previously scored positions are loaded and skipped so the command can be resumed.

```bash
datagen score-openings --depth 9 --mid-depth 16 --end-depth 24 --hash-size 512 --output ./openings_scored.bin
```

#### Options

- `--depth`: Number of plies to enumerate from the initial position (1-20).
- `--hash-size`: Transposition table size in MB (default: 512).
- `--mid-depth`: Midgame search depth (1-60, default: 16).
- `--end-depth`: Endgame search depth. Single value for all selectivities, or 5 comma-separated values for per-selectivity configuration (Level1,Level2,Level3,Level4,None) (default: 24).
- `--output`: Output file path where scored positions are written.

#### Data format

Same binary record format as `selfplay`. The `game_score` field stores the rounded evaluation score (since no full game is played), and the random move flag is always 0.

### overwrite-scores

Overwrites the `score`, `game_score`, and `is_random` fields of records inside binary data files based on a source binary file. Matching is performed via `Board::canonical()`, so symmetric variants of the same position are treated as equal. All other fields (`game_id`, `ply`, `side_to_move`, `sq`, the player/opponent bitboards) are preserved.

```bash
datagen overwrite-scores --source ./rescored.bin --target-dir ./data --pattern "*.bin"
```

#### Options

- `--source`: Source binary file (same format as `selfplay`). Each record contributes a `(Board::canonical(), patch)` entry to the lookup table.
- `--target-dir`: Directory containing files to be updated in place.
- `--pattern`: Glob pattern relative to `--target-dir` (default: `*.bin`).

Records in target files whose canonical board is absent from the source are left unchanged. Files are rewritten via a `.tmp` sibling and renamed only after a successful write.

## Workflow

1. Generate self-play data
2. Train neural network using self-play data
