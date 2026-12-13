//! Embedded NRW1 neural network weights for `reversi-core`.
//!
//! Release builds embed the weight files via `include_bytes!`. Debug and test
//! builds (`debug_assertions`) load them lazily from the workspace root so
//! every test and dev binary does not link the weight data.

macro_rules! eval_main_weights_literal {
    () => {
        "eval-9c7b9796.nrw"
    };
}

macro_rules! eval_small_weights_literal {
    () => {
        "eval_sm-9c7b9796.nrw"
    };
}

/// Filename for the main neural network weights (NRW1 format).
pub const MAIN_FILE_NAME: &str = eval_main_weights_literal!();

/// Filename for the small neural network weights (NRW1 format).
pub const SMALL_FILE_NAME: &str = eval_small_weights_literal!();

use std::io;

#[cfg(debug_assertions)]
fn read_workspace_weights(
    cache: &'static std::sync::OnceLock<Box<[u8]>>,
    path: &str,
) -> io::Result<&'static [u8]> {
    if let Some(bytes) = cache.get() {
        return Ok(bytes);
    }
    let bytes = std::fs::read(path)
        .map_err(|err| {
            io::Error::new(
                err.kind(),
                format!("failed to read weight file \"{path}\": {err}"),
            )
        })?
        .into_boxed_slice();
    let _ = cache.set(bytes);
    Ok(cache.get().expect("weight cache was just initialized"))
}

/// Returns the NRW1-encoded main neural network weights.
///
/// # Errors
///
/// With debug assertions enabled, returns an error if the workspace weight file
/// cannot be read.
pub fn main_bytes() -> io::Result<&'static [u8]> {
    #[cfg(not(debug_assertions))]
    {
        Ok(include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../",
            eval_main_weights_literal!()
        )))
    }

    #[cfg(debug_assertions)]
    {
        static BYTES: std::sync::OnceLock<Box<[u8]>> = std::sync::OnceLock::new();
        read_workspace_weights(
            &BYTES,
            concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../../",
                eval_main_weights_literal!()
            ),
        )
    }
}

/// Returns the NRW1-encoded small neural network weights.
///
/// # Errors
///
/// With debug assertions enabled, returns an error if the workspace weight file
/// cannot be read.
pub fn small_bytes() -> io::Result<&'static [u8]> {
    #[cfg(not(debug_assertions))]
    {
        Ok(include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../",
            eval_small_weights_literal!()
        )))
    }

    #[cfg(debug_assertions)]
    {
        static BYTES: std::sync::OnceLock<Box<[u8]>> = std::sync::OnceLock::new();
        read_workspace_weights(
            &BYTES,
            concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../../",
                eval_small_weights_literal!()
            ),
        )
    }
}

#[cfg(all(test, debug_assertions))]
mod tests {
    use super::*;

    #[test]
    fn missing_workspace_weight_file_returns_not_found_error() {
        static MISSING: std::sync::OnceLock<Box<[u8]>> = std::sync::OnceLock::new();
        let err =
            read_workspace_weights(&MISSING, "nonexistent-eval-weights-file.nrw").unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::NotFound);
        assert!(
            err.to_string()
                .contains("nonexistent-eval-weights-file.nrw")
        );
        assert!(MISSING.get().is_none());
    }
}
