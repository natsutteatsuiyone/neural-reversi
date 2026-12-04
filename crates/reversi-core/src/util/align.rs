//! 64-byte-aligned wrapper for SIMD and cache-line optimization.

use std::fmt;
use std::mem::MaybeUninit;
use std::ops::{Deref, DerefMut};

/// Wrapper type ensuring 64-byte alignment for SIMD operations and cache line optimization.
#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub struct Align64<T>(pub T);

impl<T> Align64<T> {
    /// Returns a mutable raw pointer to the wrapped value.
    ///
    /// The returned pointer is guaranteed to be 64-byte aligned.
    #[cfg(any(
        all(target_arch = "x86_64", target_feature = "avx2"),
        all(target_arch = "aarch64", target_feature = "neon")
    ))]
    pub fn as_mut_ptr(&mut self) -> *mut T {
        &mut self.0 as *mut T
    }
}

impl<T, const N: usize> Align64<[T; N]> {
    #[inline(always)]
    pub fn sub_array_mut<const OFFSET: usize, const LEN: usize>(
        &mut self,
    ) -> &mut Align64<[T; LEN]> {
        const {
            assert!(matches!(
                OFFSET.checked_mul(std::mem::size_of::<T>()),
                Some(bytes) if bytes.is_multiple_of(64)
            ));
            assert!(matches!(OFFSET.checked_add(LEN), Some(end) if end <= N));
            assert!(matches!(
                LEN.checked_mul(std::mem::size_of::<T>()),
                Some(bytes) if std::mem::size_of::<Align64<[T; LEN]>>() == bytes
            ));
        }
        // SAFETY: the assertions above keep the aligned, padding-free subarray inside `self`.
        unsafe { &mut *self.0.as_mut_ptr().add(OFFSET).cast::<Align64<[T; LEN]>>() }
    }
}

impl<const N: usize> Align64<[MaybeUninit<u8>; N]> {
    /// Creates an uninitialized 64-byte-aligned byte array.
    #[inline(always)]
    pub fn uninit() -> Self {
        Self([const { MaybeUninit::uninit() }; N])
    }

    /// Reinterprets the array as initialized.
    ///
    /// # Safety
    ///
    /// Every element in `self` must have been initialized.
    #[inline(always)]
    pub unsafe fn assume_init_ref(&self) -> &Align64<[u8; N]> {
        // SAFETY: `Align64<[MaybeUninit<u8>; N]>` and `Align64<[u8; N]>` have identical
        // `#[repr(C, align(64))]` layout, and the caller guarantees initialization.
        unsafe { &*std::ptr::from_ref(self).cast::<Align64<[u8; N]>>() }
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

    #[test]
    fn sub_array_mut_preserves_alignment_and_isolates_adjacent_bytes() {
        let mut buf = Align64([MaybeUninit::new(0xAAu8); 256]);
        let base = buf.as_ptr().addr();

        {
            let first = buf.sub_array_mut::<0, 128>();
            assert_eq!(first.as_ptr().addr(), base);
            assert_eq!(first.as_ptr().addr() % 64, 0);
            first[0].write(0x11);
            first[127].write(0x22);
        }
        {
            let second = buf.sub_array_mut::<128, 128>();
            assert_eq!(second.as_ptr().addr(), base + 128);
            assert_eq!(second.as_ptr().addr() % 64, 0);
            assert_eq!(unsafe { second[0].assume_init() }, 0xAA);
            second[0].write(0x33);
            second[127].write(0x44);
        }

        let init = unsafe { buf.assume_init_ref() };
        assert_eq!(init.as_ptr().addr(), base);
        assert_eq!(init.as_ptr().addr() % 64, 0);
        assert_eq!(
            (init[0], init[127], init[128], init[255]),
            (0x11, 0x22, 0x33, 0x44)
        );
        assert!(init[1..127].iter().all(|&b| b == 0xAA));
        assert!(init[129..255].iter().all(|&b| b == 0xAA));
    }
}
