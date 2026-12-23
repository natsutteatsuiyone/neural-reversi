# Neural Reversi

[![Build](https://github.com/natsutteatsuiyone/neural-reversi/actions/workflows/test.yml/badge.svg)](https://github.com/natsutteatsuiyone/neural-reversi/actions/workflows/test.yml)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](LICENSE)

This is an experimental project to develop a highly accurate neural network evaluation function for Reversi (Othello).

**[Play online (Lite version)](https://neural-reversi.net/)** ([source](https://github.com/natsutteatsuiyone/neural-reversi-wasm))

## Features

- Neural network-based position evaluation
- High-performance multi-threaded search
- Command-line interface and native desktop GUI

## Benchmarks (v7.0.0)

Full results, including the comparison with the previous
version: [docs/7.0.0/benchmarks.md](docs/7.0.0/benchmarks.md).

### Environment

- **CPU:** AMD Ryzen 9 9950X3D
- **Threads:** 32
- **Hash size:** 2048 MB
- **CPB (Core Performance Boost):** disabled unless noted

### Evaluation Accuracy

| Test | Problems | Depth | Time | Nodes | NPS | Best Move | Score ±3 | MAE |
|:--|:-:|:-:|--:|--:|--:|--:|--:|--:|
| [Hard-30](docs/7.0.0/benchmarks/hard-30-depth15.md) | 289 | 15 | 1.420s | 383,144,579 | 269,890,659 | 84.1% | 89.3% | 1.49 |

### Endgame Solving

| Test | Problems | Depth | Time | Nodes | NPS |
|:--|:-:|:-:|--:|--:|--:|
| [FFO #40–59](docs/7.0.0/benchmarks/fforum-40-59.md) | 20 | 20–34 | 4.940s | 12,030,106,215 | 2,435,120,199 |
| [FFO #40–59 (CPB Enabled)](docs/7.0.0/benchmarks/fforum-40-59.md) | 20 | 20–34 | 4.473s | 12,129,902,893 | 2,711,802,623 |
| [FFO #60–79](docs/7.0.0/benchmarks/fforum-60-79.md) | 20 | 24–36 | 126.559s | 273,650,752,577 | 2,162,236,510 |
| [FFO #60–79 (CPB Enabled)](docs/7.0.0/benchmarks/fforum-60-79.md) | 20 | 24–36 | 112.732s | 272,903,356,990 | 2,420,812,318 |
| [Hard-20](docs/7.0.0/benchmarks/hard-20.md) | 276 | 20 | 1.043s | 1,520,134,522 | 1,456,291,155 |
| [Hard-25](docs/7.0.0/benchmarks/hard-25.md) | 311 | 25 | 16.990s | 36,794,724,155 | 2,165,666,849 |
| [Hard-30](docs/7.0.0/benchmarks/hard-30.md) | 289 | 30 | 540.426s | 1,226,519,100,168 | 2,269,540,506 |
| [Small-35](docs/7.0.0/benchmarks/small-35.md) | 30 | 35 | 5,511.753s | 12,507,404,327,572 | 2,269,224,149 |

## Getting Started

### Prerequisites

- [Rust](https://www.rust-lang.org/tools/install)
- [cargo-make](https://github.com/sagiegurari/cargo-make) (recommended)
- Desktop GUI: native platform build tools and graphics drivers; see the [GUI prerequisites](crates/gui/README.md#prerequisites). Linux requires an X11 or Wayland session, GTK 4.14 or later, and GStreamer development/runtime libraries.

### Setup

1. Clone the repository:
   ```bash
   git clone https://github.com/natsutteatsuiyone/neural-reversi.git
   cd neural-reversi
   ```

2. Download the neural network weight files from the [weights releases](https://github.com/natsutteatsuiyone/neural-reversi-weights/releases)
   and place them in the project root directory. The build embeds the
   files named in `crates/eval-weights/src/lib.rs` (`eval-*.nrw` and
   `eval_sm-*.nrw`), which are not always in the latest release.

3. Run the interface you want to use:
   ```bash
   cargo run -p cli --release    # Play in the terminal (TUI)
   ```

   ```bash
   cargo run -p gui --release    # Launch the native NSH desktop application
   ```

### Large pages

Large pages can improve search performance by reducing memory-translation
overhead for the transposition table and other large buffers.

On Windows, follow Microsoft's [Lock pages in memory setup instructions](https://learn.microsoft.com/en-us/sql/database-engine/configure-windows/enable-the-lock-pages-in-memory-option-windows).
Without this privilege, the engine silently falls back to regular pages.

On Linux, Transparent Huge Pages are used automatically via `madvise`;
no setup or special privilege is needed, as long as the kernel's THP mode
allows `madvise` requests.

## Crates

- **[reversi-core](crates/reversi-core/)**: Core library implementing the AI search algorithms.
- **[cli](crates/cli/)**: Command-line interface for terminal play (TUI), GTP, GGS, FlipSight, and position solving.
- **[gui](crates/gui/)**: Native Rust graphical user interface built with NSH, calling `reversi-core` directly.
- **[match-runner](crates/match-runner/)**: Tool for automatically running matches between Reversi engines supporting the Go Text Protocol.
- **[datagen](crates/datagen/)**: Tool for generating neural network training data, including self-play games, shuffling/filtering, and ProbCut model fitting.
- **[search-test](crates/search-test/)**: Search test suite runner for benchmarking engine performance using OBF problem files (FFO Forum, Edax hard sets).

## Neural Network

### Neural Pattern Evaluation with D₄ Group Pooling

The first hidden layer computes a feature vector from board patterns for each of the eight symmetries of the dihedral group D₄, using the same weights across all orientations. The network then applies SCReLU and averages the eight resulting vectors, yielding a D₄-invariant representation that is fed into ply-specific layers to produce the evaluation score.

![Neural network architecture](docs/7.0.0/nn_architecture_7.0.0.svg)

### Input Patterns

![Board patterns](docs/7.0.0/patterns_7.0.0.svg)

### Training

[neural-reversi-training](https://github.com/natsutteatsuiyone/neural-reversi-training)

## Build

Distribution builds are driven by [cargo-make](https://github.com/sagiegurari/cargo-make) and emit artifacts under `dist/`. The GUI is an ordinary Rust binary (`cargo build -p gui --release`): Windows/Linux distributions contain a native executable, while macOS packaging creates a `.app` and `.dmg` using Apple's command-line tools.

### Prerequisites

1. Install cargo-make:

   ```bash
   cargo install --force cargo-make
   ```

2. Download the neural network weight files from the [weights releases](https://github.com/natsutteatsuiyone/neural-reversi-weights/releases)
   and place them in the project root directory. The build embeds the
   files named in `crates/eval-weights/src/lib.rs` (`eval-*.nrw` and
   `eval_sm-*.nrw`), which are not always in the latest release.

### Distribution builds

A single task covers every binary, platform, and CPU tier:

```text
cargo make build-dist <cli|gui|all> <windows|linux|macos|all> <portable|native|x86-64-v2|x86-64-v3|x86-64-v4|apple-m1>
```

`native` optimizes for the build host. `portable` expands to `x86-64-v2`/`x86-64-v3`/`x86-64-v4` on Windows and Linux, and `apple-m1` on macOS. Choose a tier supported by the destination CPU; "portable" does not mean every CPU can run every tier. Build each GUI on its destination OS with its native toolchain; `all` does not install cross-compilers or platform SDKs. Builds are emitted under `dist/`; macOS packaging requires macOS and produces an ad-hoc signed, non-notarized `.app` and `.dmg`. See [GUI distribution and platform notes](crates/gui/README.md#distribution).

```bash
# Native CLI and GUI for Windows
cargo make build-dist all windows native

# All portable Windows CLI tiers
cargo make build-dist cli windows portable

# One AVX2-tier Linux GUI
cargo make build-dist gui linux x86-64-v3

# Apple Silicon CLI and GUI
cargo make build-dist all macos apple-m1
```

### Profile-guided native builds

```text
cargo make build-pgo <cli|gui|all>
```

For local use on the build host. The task builds an instrumented `cli` binary, runs a short endgame and midgame workload from `problem/` to collect profiles, and then runs `build-dist <cli|gui|all> <host platform> native` with the profile applied. Artifacts get a `-pgo` suffix, such as `neural-reversi-cli-<version>-windows-native-pgo.exe`. It needs an `llvm-profdata` that matches the toolchain's LLVM: install it with `rustup component add llvm-tools`, or put one on `PATH`.

### Native GUI checks

```bash
cargo check -p gui --all-targets
cargo test -p gui --all-targets
cargo run -p gui --release
```

Tests cover the Rust application model and engine, not the rendered window. Running the window requires a graphical desktop and a compatible GPU driver. See the [GUI README](crates/gui/README.md) for features, saved settings, and platform requirements.

## Verification

`verification/` holds hand-written formal models of the engine and the GGS client. They check the design, not the compiled Rust binary.

- **[Lean 4](verification/lean/README.md)**: Proofs about the core engine, such as board logic, evaluation, and search.
- **[TLA+](verification/tla/README.md)**: Model checking of concurrent behavior, such as parallel search, the thread pool, and the transposition table.

```bash
cargo make verify-lean
cargo make verify-tla
```

## License

This project is licensed under the [GNU General Public License v3 (GPL v3)](LICENSE). By using or contributing to this project, you agree to comply with the terms of the license.

Neural Reversi includes code originally licensed under GPL v3 from the following projects:

- **[Edax](https://github.com/abulmo/edax-reversi)**
- **[Stockfish](https://github.com/official-stockfish/Stockfish)**
