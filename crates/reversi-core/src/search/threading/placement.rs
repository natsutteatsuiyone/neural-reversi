//! Placement of the pool's threads on CPUs by cache topology.
//!
//! The evaluation reads weight tables far larger than a last-level cache, so
//! a thread runs faster on a core with a larger L3, and threads that write
//! the same cache lines run faster inside one L3. Each thread is bound to its
//! own CPU in this order: one CPU per core, the cores of the largest L3
//! first, then the remaining SMT siblings in the same order.
//!
//! Only Windows is supported, through CPU Sets.

use std::thread::JoinHandle;

/// A logical CPU and its place in the cache topology.
#[cfg(any(windows, test))]
#[derive(Clone, Copy)]
struct Cpu {
    /// Identifier the OS binds a thread to.
    id: u32,
    /// Processor group of the CPU.
    group: u16,
    /// Index of the CPU within its group.
    index: u8,
    /// Core of the CPU within its group, shared by SMT siblings.
    core: u8,
    /// Last-level cache of the CPU within its group.
    llc: u8,
    /// Size of the CPU's L3 cache in bytes; 0 when unknown.
    l3_size: u32,
}

/// Returns the CPU identifiers in the order threads are bound to them.
#[cfg(any(windows, test))]
fn fill_order(mut cpus: Vec<Cpu>) -> Vec<u32> {
    use std::cmp::Reverse;

    cpus.sort_unstable_by_key(|cpu| (cpu.group, cpu.core, cpu.index));
    let mut sibling = 0;
    let mut keyed: Vec<_> = (0..cpus.len())
        .map(|i| {
            let cpu = cpus[i];
            let same_core = i > 0 && (cpus[i - 1].group, cpus[i - 1].core) == (cpu.group, cpu.core);
            sibling = if same_core { sibling + 1 } else { 0 };
            let key = (sibling, Reverse(cpu.l3_size), cpu.group, cpu.llc, cpu.index);
            (key, cpu.id)
        })
        .collect();
    keyed.sort_unstable();
    keyed.into_iter().map(|(_, id)| id).collect()
}

#[cfg(windows)]
mod imp {
    use std::mem::{offset_of, size_of};
    use std::os::windows::io::AsRawHandle;
    use std::ptr;
    use std::thread::JoinHandle;

    use windows_sys::Win32::System::SystemInformation::{
        CACHE_RELATIONSHIP, CpuSetInformation, GetLogicalProcessorInformationEx,
        GetSystemCpuSetInformation, RelationCache, SYSTEM_CPU_SET_INFORMATION,
        SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX,
    };
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, SetThreadSelectedCpuSets};
    use windows_sys::core::BOOL;

    use super::{Cpu, fill_order};

    /// Windows `BOOL` false, as returned by a failing Win32 call.
    const FALSE: BOOL = 0;

    /// Fetches the variable-length records of an OS query, as an 8-byte
    /// aligned buffer and the number of bytes written to it.
    ///
    /// `query` receives the buffer, its size in bytes and the place to
    /// report the size the records need or took.
    fn fetch(query: impl Fn(*mut u8, u32, &mut u32) -> BOOL) -> Option<(Vec<u64>, usize)> {
        let mut len = 0;
        query(ptr::null_mut(), 0, &mut len);
        if len == 0 {
            return None;
        }
        let mut buf = vec![0u64; (len as usize).div_ceil(8)];
        let capacity = (buf.len() * 8) as u32;
        if query(buf.as_mut_ptr().cast(), capacity, &mut len) == FALSE || len > capacity {
            return None;
        }
        Some((buf, len as usize))
    }

    /// Returns the L3 caches as their processor group, CPU mask within the
    /// group and size in bytes.
    fn l3_caches() -> Option<Vec<(u16, usize, u32)>> {
        // A cache record is shorter than the declared union, so its fields
        // are read at their offsets instead of as a whole record.
        const SIZE: usize = offset_of!(SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX, Size);
        const CACHE: usize = offset_of!(SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX, Anonymous);

        let (buf, len) = fetch(|buf, capacity, len| {
            *len = capacity;
            // SAFETY: `buf` is null with a zero length or spans `capacity` bytes.
            unsafe { GetLogicalProcessorInformationEx(RelationCache, buf.cast(), len) }
        })?;
        let base = buf.as_ptr().cast::<u8>();
        let mut caches = Vec::new();
        let mut offset = 0;
        while offset + CACHE + size_of::<CACHE_RELATIONSHIP>() <= len {
            // SAFETY: the loop condition keeps both reads inside the `len`
            // bytes the OS wrote, and the query returns cache records only.
            let (size, cache) = unsafe {
                (
                    base.add(offset + SIZE).cast::<u32>().read_unaligned(),
                    base.add(offset + CACHE)
                        .cast::<CACHE_RELATIONSHIP>()
                        .read_unaligned(),
                )
            };
            if size == 0 {
                return None;
            }
            if cache.Level == 3 {
                // SAFETY: both union variants start with one `GROUP_AFFINITY`.
                let mask = unsafe { cache.Anonymous.GroupMask };
                caches.push((mask.Group, mask.Mask, cache.CacheSize));
            }
            offset += size as usize;
        }
        Some(caches)
    }

    /// Returns the CPUs of the system with their cache topology.
    fn cpus() -> Option<Vec<Cpu>> {
        let caches = l3_caches()?;
        let (buf, len) = fetch(|buf, capacity, len| {
            // SAFETY: `buf` is null with a zero length or spans `capacity` bytes.
            unsafe { GetSystemCpuSetInformation(buf.cast(), capacity, len, GetCurrentProcess(), 0) }
        })?;
        let base = buf.as_ptr().cast::<u8>();
        let mut cpus = Vec::new();
        let mut offset = 0;
        while offset + size_of::<SYSTEM_CPU_SET_INFORMATION>() <= len {
            // SAFETY: the loop condition keeps the read inside the `len` bytes
            // the OS wrote.
            let record = unsafe {
                base.add(offset)
                    .cast::<SYSTEM_CPU_SET_INFORMATION>()
                    .read_unaligned()
            };
            if (record.Size as usize) < size_of::<SYSTEM_CPU_SET_INFORMATION>() {
                return None;
            }
            if record.Type == CpuSetInformation {
                // SAFETY: `CpuSetInformation` records hold the `CpuSet` variant.
                let set = unsafe { record.Anonymous.CpuSet };
                let l3_size = caches
                    .iter()
                    .find(|&&(group, mask, _)| {
                        group == set.Group && mask >> set.LogicalProcessorIndex & 1 != 0
                    })
                    .map_or(0, |&(_, _, size)| size);
                cpus.push(Cpu {
                    id: set.Id,
                    group: set.Group,
                    index: set.LogicalProcessorIndex,
                    core: set.CoreIndex,
                    llc: set.LastLevelCacheIndex,
                    l3_size,
                });
            }
            offset += record.Size as usize;
        }
        Some(cpus)
    }

    pub(super) fn pin(threads: &[JoinHandle<()>]) -> bool {
        let order = cpus().map(fill_order).unwrap_or_default();
        if order.is_empty() {
            return false;
        }
        let mut pinned = true;
        for (thread, id) in threads.iter().zip(order.iter().cycle()) {
            // SAFETY: the handle stays open while its `JoinHandle` is borrowed,
            // and `id` points to one CPU Set identifier.
            pinned &= unsafe { SetThreadSelectedCpuSets(thread.as_raw_handle(), id, 1) } != FALSE;
        }
        pinned
    }
}

#[cfg(not(windows))]
mod imp {
    use std::thread::JoinHandle;

    pub(super) fn pin(_threads: &[JoinHandle<()>]) -> bool {
        false
    }
}

/// Binds each thread to its own CPU by cache topology, wrapping around when
/// there are more threads than CPUs.
///
/// Returns `false` when the platform is unsupported or the OS did not bind
/// every thread; the threads it did not bind stay where the OS schedules them.
pub(super) fn pin(threads: &[JoinHandle<()>]) -> bool {
    imp::pin(threads)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two cores of two SMT siblings under each of two L3 caches.
    fn cpus(l3_sizes: [u32; 2]) -> Vec<Cpu> {
        (0..8u8)
            .map(|index| Cpu {
                id: 100 + u32::from(index),
                group: 0,
                index,
                core: index & !1,
                llc: index & !3,
                l3_size: l3_sizes[usize::from(index / 4)],
            })
            .collect()
    }

    #[test]
    fn fill_order_takes_cores_of_the_largest_l3_first_and_siblings_last() {
        assert_eq!(
            fill_order(cpus([96, 32])),
            [100, 102, 104, 106, 101, 103, 105, 107]
        );
        assert_eq!(
            fill_order(cpus([32, 96])),
            [104, 106, 100, 102, 105, 107, 101, 103]
        );
    }

    #[cfg(windows)]
    #[test]
    fn pin_binds_running_threads() {
        let (release, wait) = std::sync::mpsc::channel::<()>();
        let thread = std::thread::spawn(move || {
            let _ = wait.recv();
        });
        assert!(pin(std::slice::from_ref(&thread)));
        drop(release);
        thread.join().unwrap();
    }
}
