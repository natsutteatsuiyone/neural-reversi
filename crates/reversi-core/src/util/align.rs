//! 64-byte-aligned wrapper for SIMD and cache-line optimization.

use std::fmt;
#[cfg(any(test, not(all(target_arch = "aarch64", target_feature = "neon"))))]
use std::mem::MaybeUninit;
use std::ops::{Deref, DerefMut};

/// Wrapper type ensuring 64-byte alignment for SIMD operations and cache line optimization.
#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub struct Align64<T>(pub T);

#[cfg(any(test, not(all(target_arch = "aarch64", target_feature = "neon"))))]
impl<T: Copy, const N: usize> Align64<[MaybeUninit<T>; N]> {
    /// Creates an uninitialized 64-byte-aligned array.
    #[inline(always)]
    pub const fn uninit() -> Self {
        Self([MaybeUninit::uninit(); N])
    }

    /// Reinterprets the array as initialized.
    ///
    /// # Safety
    ///
    /// Every element in `self` must have been initialized.
    #[inline(always)]
    pub unsafe fn assume_init_ref(&self) -> &Align64<[T; N]> {
        // SAFETY: `Align64<[MaybeUninit<T>; N]>` and `Align64<[T; N]>` have identical
        // `#[repr(C, align(64))]` layout, and the caller guarantees initialization.
        unsafe { &*std::ptr::from_ref(self).cast::<Align64<[T; N]>>() }
    }
}

impl<T> Deref for Align64<T> {
    type Target = T;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl<T> DerefMut for Align64<T> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

impl<T: Default> Default for Align64<T> {
    fn default() -> Self {
        Self(T::default())
    }
}

impl<T: fmt::Debug> fmt::Debug for Align64<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn debug_delegates_to_inner_value() {
        assert_eq!(format!("{:?}", Align64(42)), "42");
    }
}
