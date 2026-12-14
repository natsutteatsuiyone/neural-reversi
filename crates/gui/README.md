# Reversi GUI

Desktop application for playing and analyzing Reversi (Othello). It is a single native Rust binary: the UI is built with [Native Shell (NSH)](https://nsh.dev) and calls `reversi-core` in-process on a background worker thread.

## Features

- Play against the engine as either color, or two people on one machine.
- Engine strength by level or by a per-game time limit. **Stop** plays the best move found so far.
- Move history with undo/redo (left/right arrow keys) and transcript copy. Playing a move from an earlier position replaces the moves after it.
- Board setup by placing discs, or by pasting a transcript or a 64-character board string.
- Move hints, the engine's search log, and a per-move evaluation chart of the whole game (from Black's point of view).
- Endgame solver with selectable selectivity and best-move or all-moves output. It has its own history, and leaving it restores the game.
- English and Japanese UI.

In compact windows, the move history sits beside the board when there is enough horizontal space. In narrower or taller windows, the scores and move controls sit below the board. Opening AI Analysis temporarily hides the move list if space is limited. The desktop layout saves the divider positions between the board, sidebar and analysis panel.

## Prerequisites

- Rust via [rustup](https://rustup.rs/) and the native build tools for your OS.
- `eval-*.nrw` and `eval_sm-*.nrw` (named in `crates/eval-weights/src/lib.rs`) from the [weights releases](https://github.com/natsutteatsuiyone/neural-reversi-weights/releases) in the repository root before compiling. They are embedded in release executables.

### Windows

Windows 10 version 1809 or later, the MSVC toolchain, and Visual Studio Build Tools with the "Desktop development with C++" workload and a Windows SDK.

### Linux

GTK 4.14 or later and GStreamer (the NSH Linux backend links it). On Ubuntu 24.04:

```bash
sudo apt-get update
sudo apt-get install -y \
  build-essential clang cmake pkg-config libclang-dev libssl-dev \
  libgtk-4-dev libgstreamer1.0-dev libgstreamer-plugins-base1.0-dev
```

The binary links these system libraries dynamically, so it needs them at runtime too.

### macOS

macOS 14 or later with the Xcode command line tools (`xcode-select --install`). Packaging also uses `codesign`, `ditto` and `hdiutil`.

## Development

From the repository root:

```bash
cargo run -p gui --release
cargo test -p gui
cargo make lint
```

A debug build works, but the engine is much slower in it.

The tests cover the game model, the engine worker, and UI flows through NSH's headless engine. Headless tests do not draw anything, so check layout and rendering changes in the running app.

## Settings

Preferences are saved as `neural-reversi/native-settings.json` in the user's data directory:

| OS | Path |
|---|---|
| Windows | `%APPDATA%\neural-reversi\native-settings.json` |
| Linux | `$XDG_DATA_HOME/neural-reversi/native-settings.json` (default `~/.local/share`) |
| macOS | `~/Library/Application Support/neural-reversi/native-settings.json` |

The file holds the game mode, AI level or time limit, hint and analysis levels, hash size, language, solver options and panel sizes. Games are not saved. The user always starts as Black, so a saved "AI plays Black" mode starts as "AI plays White".

If `native-settings.json` does not exist, a `settings.json` left in the same directory by the earlier Tauri version is imported once and left in place. If the settings file cannot be read, the app starts with the defaults, reports the error, and does not overwrite the file.

## Distribution

With [cargo-make](https://github.com/sagiegurari/cargo-make), on the target OS:

```bash
cargo make build-dist gui windows x86-64-v3
cargo make build-dist gui linux x86-64-v3
cargo make build-dist gui macos apple-m1
```

Artifacts are written to `dist/`:

| OS | Artifact |
|---|---|
| Windows | `neural-reversi-gui-<version>-windows-x86_64-<tier>.exe` |
| Linux | `neural-reversi-gui-<version>-linux-x86_64-<tier>` |
| macOS | `Neural Reversi.app` and `neural-reversi-gui-<version>-aarch64-apple-darwin.dmg` |

The last argument selects the CPU target: `x86-64-v2`, `x86-64-v3` (needs AVX2), `x86-64-v4` (needs AVX-512), `apple-m1`, `native` (the build machine's CPU), or `portable` (all tiers for the platform). macOS builds are Apple Silicon only.

The macOS bundle is ad-hoc signed and not notarized, so Gatekeeper asks for approval on first launch. The Windows executable is unsigned.

### Third-party licenses

```bash
cargo make licenses-gui
```

This runs [cargo-about](https://github.com/EmbarkStudios/cargo-about) and writes `THIRD_PARTY_LICENSES.txt`; run it after changing dependencies. The Lucide icons and the Noto Sans font carry their own licenses in `assets/icons/LICENSE` and `assets/fonts/LICENSE`. The About dialog shows all three.
