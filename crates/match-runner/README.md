# Match Runner

A tool for playing matches between two computer Reversi programs using the Go Text Protocol (GTP).

## Usage

```bash
match-runner [OPTIONS] --engine1 <ENGINE1> --engine2 <ENGINE2> --opening-file <OPENING_FILE>
```

### Options

- `-1, --engine1 <ENGINE1>`: Command for the first engine (executable path and arguments) (required)
- `--engine1-working-dir <ENGINE1_WORKING_DIR>`: Working directory for the first engine
- `-2, --engine2 <ENGINE2>`: Command for the second engine (executable path and arguments) (required)
- `--engine2-working-dir <ENGINE2_WORKING_DIR>`: Working directory for the second engine
- `-o, --opening-file <OPENING_FILE>`: File containing opening sequences, required unless `--ggs-random-discs` is used
- `--ggs-random-discs <DISCS>`: Number of discs in generated GGS random positions (4–48, requires `--pairs`, conflicts with `--opening-file`)
- `--pairs <PAIRS>`: Number of color-swapped random opening pairs (≥ 1, requires `--ggs-random-discs`)
- `--seed <SEED>`: Reproducible random opening seed (requires `--ggs-random-discs`)
- `--jsonl <FILE>`: Create a new JSON Lines log and save each completed game
- `--resume <FILE>`: Continue a saved match with the same options, mutually exclusive with `--jsonl`
- `--main-time <SECONDS>`: Main time in seconds (default: 0)
- `--byoyomi-time <SECONDS>`: Byoyomi time in seconds (default: 0)
- `--byoyomi-stones <STONES>`: Byoyomi stones (default: 0)
- `--move-timeout <SECONDS>`: Hard per-command engine timeout in seconds, at least 1 (default: none)
- `--sprt`: Stop the match early once SPRT accepts either configured Elo hypothesis
- `--sprt-elo0 <ELO>`: Elo difference under the null hypothesis H0 (default: -10, requires `--sprt`)
- `--sprt-elo1 <ELO>`: Elo difference under the alternative hypothesis H1 (default: 10, requires `--sprt`)
- `--sprt-alpha <RATE>`: Type I error rate α (default: 0.05, requires `--sprt`)
- `--sprt-beta <RATE>`: Type II error rate β (default: 0.05, requires `--sprt`)

The runner resolves relative executable paths such as `./bin/cli` from the directory where you start it. A bare program name uses `PATH`. Each engine runs in its executable's directory by default, or in the caller's directory for a bare name. Use `--engine1-working-dir` or `--engine2-working-dir` to override that directory.

### Time Control

Time control follows the GTP `time_settings` command format. The mode is automatically determined by the combination of parameters:

| Mode | Parameters | Description |
|------|------------|-------------|
| No time control | `--main-time 0 --byoyomi-time 0` | No time limit (default) |
| Byoyomi | `--main-time 0 --byoyomi-time N` | N seconds per move |
| Sudden death | `--main-time M --byoyomi-time 0` | M seconds for the whole game |
| Fischer | `--main-time M --byoyomi-time N` | M seconds + N seconds increment per move |
| Japanese byo-yomi | `--main-time M --byoyomi-time N --byoyomi-stones S` | M seconds main time, then S moves per N-second period (S ≥ 1) |
| Japanese byo-yomi (immediate) | `--main-time 0 --byoyomi-time N --byoyomi-stones S` | S moves per N-second period from the start (S ≥ 1) |

### Opening File Format

The opening file contains one opening sequence per line. Each sequence is written as a series of coordinates, such as `f5d6c4d3`.
The runner accepts UTF-8 with or without a leading BOM. It ignores blank lines and lines starting with `#`.
Each sequence must leave at least one player with a legal move. The runner handles forced passes and rejects finished games before starting either engine.

Example:

```text
# Standard opening
f5d6c4d3

# Tiger strategy
f5f6e6f4
```

For each opening sequence in the file, two games will be played (with colors swapped in the second game).

### GGS random openings

Use random board positions from the local GGS Othello server algorithms instead of an opening file.

```bash
match-runner --engine1 "cli gtp --level 10" --engine2 "cli gtp --level 10" --ggs-random-discs 10 --pairs 100 --seed 42
```

`--ggs-random-discs` accepts 4 through 48 discs on an 8 by 8 board. `--pairs` is required and must be positive. Each pair reuses the same board and side to move, with engine colors swapped. `--seed` is optional. The runner prints the chosen seed so a run can be repeated.

The runner generates one position when each pair starts. A run that stops after four pairs generates four positions, even with `--pairs 100000` and JSONL logging enabled.

The generator follows `Board::random_setup` and `Board::random_setup_2` in GGS `Service/Othello/src/OthelloImpl.C` with `NICOLET_RANDOM=1`. It fills shuffled rings around the center with randomized color balance and excludes each corner and its neighbors. For at least 10 discs, half of the attempts instead play random legal moves from a five-disc position, retry up to five times, and fall back to scattered discs. Seeds reproduce positions within this runner version. They do not reproduce the server's legacy random number stream.

Both engines must advertise `known_command setboard` as `true`. The extension is `setboard <board> <side>`, where `<board>` contains exactly 64 `X`, `O`, or `-` characters in A1 through H1, A2 through H2 order, and `<side>` is `black` or `white`. Neural Reversi supports this command and resets its move history and search state. Invalid input leaves its position unchanged. Initial forced passes preserve the supplied side and use the normal GTP pass exchange.

In GGS mode, two games form one synchro match. Sum both engine1-relative disc margins: a positive sum counts as one win, a negative sum as one loss, and zero as one draw. For example, +20 and -2 count as one win; +2 and -20 count as one loss. All W/L/D totals, live bars, recent results, Elo, LOS, and SPRT use these synchro outcomes. Elo and SPRT treat each completed match as one win/draw/loss sample; the size of the margin does not affect them. The report shows the expected score as "Score rate", counting a draw as half a win. It labels Elo and score rate "per match", and `--sprt-elo0`/`--sprt-elo1` are per-match Elo: the same bounds test a smaller per-game strength gap than in opening-file mode, so results are not directly comparable between the modes. The report also prints the GGS average rating score, which applies the GGS formula `0.5 + 0.375*r/(1 + 0.75*abs(r))` to each match's average margin `r`. Disc difference totals and per-game averages include every finished game, including the first game of an incomplete pair. Opening-file mode retains its per-game totals and pentanomial statistics.

### SPRT Early Termination

With `--sprt`, the match runs a Sequential Probability Ratio Test (a constrained
multinomial GSPRT over the pentanomial model, or the trinomial synchro model
in GGS mode, following Fishtest) after every
completed opening pair. The accumulated log-likelihood ratio (LLR) of H1
(`--sprt-elo1`) versus H0 (`--sprt-elo0`) is compared against the bounds
`ln(β / (1 - α))` and `ln((1 - β) / α)`, tightened by a dynamic overshoot
correction.

The bounds next to the LLR are the original bounds. Progress and the final
report also show the decision bounds as `adjusted (lower, upper)`. An LLR
below the adjusted lower bound accepts H0. An LLR above the adjusted upper
bound accepts H1. For example, with `LLR -2.92 (-2.94, 2.94) adjusted (-2.58, 2.94)`,
the runner accepts H0 because −2.92 is below −2.58. The runner compares
unrounded values before displaying them to two decimal places.

The defaults (`elo0 = -10`, `elo1 = +10`, `α = β = 0.05`) form a symmetric test:
H1 accepted supports engine1 − engine2 = +10 Elo, H0 accepted supports −10 Elo,
and an evenly matched pair plays through the whole opening file. For a
Fishtest-style regression test use one-sided bounds, e.g.
`--sprt --sprt-elo0 0 --sprt-elo1 10`.
The two Elo hypotheses must produce distinct expected scores at the precision used by the test.

## Examples

### Basic Match (No Time Control)

```bash
match-runner --engine1 "./cli gtp --level 10" --engine2 "./cli gtp --level 5" --opening-file openings.txt
```

### Match with Custom Working Directories

```bash
match-runner --engine1 "./cli gtp --level 10" --engine1-working-dir "./engine1_dir" --engine2 "./cli gtp --level 5" --engine2-working-dir "./engine2_dir" --opening-file openings.txt
```

### Match with Time Control (Byoyomi)

Play with 5 seconds per move:

```bash
match-runner --engine1 "./cli gtp" --engine2 "./cli gtp" --opening-file openings.txt --byoyomi-time 5
```

### Match with Time Control (Fischer)

Play with 60 seconds main time and 2 seconds increment per move:

```bash
match-runner --engine1 "./cli gtp" --engine2 "./cli gtp" --opening-file openings.txt --main-time 60 --byoyomi-time 2
```

### Match with Time Control (Japanese Byo-yomi)

Play with 5 minutes main time, then 30 seconds per move:

```bash
match-runner --engine1 "./cli gtp" --engine2 "./cli gtp" --opening-file openings.txt --main-time 300 --byoyomi-time 30 --byoyomi-stones 1
```

### Match with SPRT Early Termination

Stop as soon as SPRT decides between `engine1 − engine2 = −10` Elo (H0) and `+10` Elo (H1) (α = β = 0.05):

```bash
match-runner --engine1 "./cli gtp" --engine2 "./cli gtp" --opening-file openings.txt --byoyomi-time 2 --sprt
```

### Save and resume a match

Use `--jsonl` to start a new log. The runner refuses to overwrite an existing file.

```bash
match-runner -1 "./cli gtp --level 10" -2 "./cli gtp --level 5" -o openings.txt --jsonl match.jsonl
```

After an interruption, repeat the command from the same directory and replace `--jsonl` with `--resume`.

```bash
match-runner -1 "./cli gtp --level 10" -2 "./cli gtp --level 5" -o openings.txt --resume match.jsonl
```

The runner checks the engine commands, match settings, and openings before continuing. In GGS mode, you can omit `--seed` when resuming. The runner regenerates positions from the saved seed as it replays completed games, then continues the same sequence. Keep the same engine binaries and weights at the specified paths. The runner checks the names and versions reported by the engines when they start, but cannot detect file changes under the same name and version.

Each completed game is saved before its result appears on screen. The runner restarts an interrupted game from its opening. If the first game of a pair is complete, only the game with colors swapped remains. The runner replays the saved results in order to restore the pair statistics and SPRT. If the match already finished or SPRT already stopped it, `--resume` prints the final report without starting the engines.

The first line is a `match` record with the working directory, settings (including engine commands in plain text), and engine names. Opening-file matches use version 1 and store the full list of openings. New GGS matches use version 2 and store the seed in the header and the actual board in each game record. The runner can still resume version 1 GGS logs by checking their full list of positions, including unplayed pairs.

Each subsequent `game` record contains the following fields.

| Fields | Meaning |
|---|---|
| `game`, `pair` | Game and opening pair numbers, starting at 1 |
| `opening` | Opening moves, or the GGS board followed by the side to move |
| `engine1_color`, `score` | Engine 1's color and signed disc difference, with empty squares awarded to the winner and forfeits scored ±64 |
| `termination` | `normal`, `resign`, or `time_loss` |
| `moves` | Moves after the opening, including explicit `pass` responses. Reconstruct automatic passes from the board. |

If a write stops midway through the last game record, the runner discards the incomplete line on resume. It keeps a complete record even if the final newline is missing. Invalid complete records stop the replay.

## GTP Protocol

This tool communicates with Reversi programs using the [Go Text Protocol (GTP)](https://www.gnu.org/software/gnugo/gnugo_19.html).
The programs must support the following GTP commands:

- `name` - Return the program's name
- `version` - Return the program's version (optional)
- `clear_board` - Reset the board to the initial state
- `play <color> <move>` - Play a move of the specified color at the given coordinates
- `genmove <color>` - Generate a move for the specified color

In `--ggs-random-discs` mode, the following commands are also required:

- `known_command setboard` - Must return `true`
- `setboard <board> <side>` - Set up the 64-square board and side to move (`black` or `white`)

When time control is enabled, the following commands are also used (optional support):

- `time_settings <main_time> <byoyomi_time> <byoyomi_stones>` - Configure time control
- `time_left <color> <time> <stones>` - Update remaining time for a player

The runner enforces the clock even if an engine lacks a time command. If an engine rejects a command it supports, the match stops and the error includes the command and the engine's response.

Running out of clock time and `resign` are recorded as a loss (`±64` discs) for the moving side. Illegal moves, invalid passes, and engine failures (including `--move-timeout`) abort the match and print partial results.

## Match Output

During the match, the tool displays:
- Real-time progress visualization with win/loss/draw statistics
- Live updating score bars for each engine
- Progress bar showing game completion

After the match completes, detailed statistics are displayed including:
- Total games (or GGS synchro matches) played with win/loss/draw breakdown
- `engine1`-relative score rate and average disc difference
- Elo rating estimation with confidence intervals and LOS
- Pentanomial statistics (`Ptnml(0-2)`) in opening-file mode, or per-match Elo/score rate and GGS average rating score in `--ggs-random-discs` mode

If an opening-file match stops halfway through a pair, the game totals and disc difference include the last game. The report shows how many games belong to complete pairs. Only those games contribute to Elo, score rate, LOS, and SPRT.

With a single completed pair or identical scores across all pairs, the report shows `N/A` for the 95% confidence interval and LOS. The same rule applies to synchro match outcomes in GGS mode.

## Building

```bash
cargo build --release -p match-runner
```

### References

- [Go Text Protocol (GTP)](https://www.gnu.org/software/gnugo/gnugo_19.html)
- [XOT openings](https://berg.earthlingz.de/xot/aboutxot.php?lang=en)
