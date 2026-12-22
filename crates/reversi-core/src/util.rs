//! Utility types and functions for low-level operations.
//!
//! Provides memory alignment wrappers and helper functions used throughout
//! the engine's hot paths.

pub mod align;
pub mod aligned_buffer;
pub mod large_pages;

/// Returns the high 64 bits of `a * b`.
///
/// For `n > 0`, `mul_hi64(key, n)` maps a 64-bit hash to `[0, n)` without division.
#[inline(always)]
pub fn mul_hi64(a: u64, b: u64) -> u64 {
    (((a as u128) * (b as u128)) >> 64) as u64
}

/// Uses the SysV64 ABI on Windows x86-64 for hot internal functions to avoid
/// Win64's 4-register argument limit and callee-saved `XMM6..XMM15` spills.
#[cfg(all(target_arch = "x86_64", target_os = "windows"))]
macro_rules! win_sysv64_fn {
    ($(#[$meta:meta])* $vis:vis fn $($rest:tt)*) => {
        $(#[$meta])*
        #[allow(improper_ctypes_definitions)]
        $vis extern "sysv64" fn $($rest)*
    };
}

#[cfg(not(all(target_arch = "x86_64", target_os = "windows")))]
macro_rules! win_sysv64_fn {
    ($(#[$meta:meta])* $vis:vis fn $($rest:tt)*) => {
        $(#[$meta])*
        $vis fn $($rest)*
    };
}

pub(crate) use win_sysv64_fn;
