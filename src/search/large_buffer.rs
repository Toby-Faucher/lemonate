//! A fixed-size slice for the transposition tables, backed by huge pages where the OS allows.
//!
//! A table of tens of megabytes probed at random misses the TLB on almost every probe with
//! 4 KB pages. With 2 MB pages the same table needs a few hundred TLB entries instead of tens
//! of thousands, so the dependent load behind each probe is faster.
//!
//! On Linux the buffer is aligned to 2 MB and marked with `madvise(MADV_HUGEPAGE)` before it is
//! first written, so the kernel backs it with transparent huge pages when THP is set to
//! `always` or `madvise` (`/sys/kernel/mm/transparent_hugepage/enabled`). When it is `never`,
//! when `madvise` fails, or on other systems, the buffer is ordinary memory: same contents,
//! same behaviour, only without the speed-up.

use std::alloc::{self, Layout};
use std::ops::{Deref, DerefMut};
use std::ptr::NonNull;

/// Huge page size on x86-64 and aarch64 Linux with 4 KB base pages.
const HUGE_PAGE: usize = 2 * 1024 * 1024;

/// A heap slice of `T` allocated on huge-page boundaries (see the module docs).
pub struct LargeBuffer<T> {
    ptr: NonNull<T>,
    len: usize,
    layout: Layout,
}

// Owned like a `Box<[T]>`.
unsafe impl<T: Send> Send for LargeBuffer<T> {}
unsafe impl<T: Sync> Sync for LargeBuffer<T> {}

impl<T> LargeBuffer<T> {
    /// A buffer of `len` elements, each initialised by `init`. `len` must not be zero.
    pub fn new(len: usize, mut init: impl FnMut() -> T) -> Self {
        assert!(len > 0, "LargeBuffer of zero elements");
        let bytes = len
            .checked_mul(size_of::<T>())
            .expect("LargeBuffer size overflows");
        // Small buffers (tests, a 1 MB helper table) are not worth a 2 MB alignment.
        let align = if bytes >= HUGE_PAGE {
            HUGE_PAGE
        } else {
            align_of::<T>()
        };
        let layout =
            Layout::from_size_align(bytes, align.max(align_of::<T>())).expect("LargeBuffer layout");

        // SAFETY: `layout` has a non-zero size (len > 0 and T is a table entry, not a ZST).
        let raw = unsafe { alloc::alloc(layout) } as *mut T;
        let Some(ptr) = NonNull::new(raw) else {
            alloc::handle_alloc_error(layout)
        };

        // Before the first write, so the page faults below are served with huge pages.
        if bytes >= HUGE_PAGE {
            advise_huge_pages(ptr.as_ptr() as *mut u8, bytes);
        }
        for i in 0..len {
            // SAFETY: `i < len`, inside the allocation; each slot is written exactly once.
            unsafe { ptr.as_ptr().add(i).write(init()) };
        }
        Self { ptr, len, layout }
    }
}

impl<T> Deref for LargeBuffer<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        // SAFETY: `len` initialised elements at `ptr`, owned by `self`.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }
}

impl<T> DerefMut for LargeBuffer<T> {
    fn deref_mut(&mut self) -> &mut [T] {
        // SAFETY: as in `deref`, and `&mut self` makes the access unique.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }
}

impl<T> Drop for LargeBuffer<T> {
    fn drop(&mut self) {
        // SAFETY: the elements were initialised in `new` and are dropped once; the memory was
        // allocated with `self.layout`.
        unsafe {
            std::ptr::drop_in_place(std::ptr::slice_from_raw_parts_mut(
                self.ptr.as_ptr(),
                self.len,
            ));
            alloc::dealloc(self.ptr.as_ptr() as *mut u8, self.layout);
        }
    }
}

/// Ask the kernel to back `[ptr, ptr + len)` with transparent huge pages. Best effort: an
/// error (THP disabled, an old kernel) leaves ordinary pages.
#[cfg(target_os = "linux")]
fn advise_huge_pages(ptr: *mut u8, len: usize) {
    const MADV_HUGEPAGE: i32 = 14;
    unsafe extern "C" {
        fn madvise(addr: *mut std::ffi::c_void, len: usize, advice: i32) -> i32;
    }
    // SAFETY: the range is one live allocation owned by the caller; MADV_HUGEPAGE changes only
    // how it is backed, never its contents.
    let _ = unsafe { madvise(ptr as *mut std::ffi::c_void, len, MADV_HUGEPAGE) };
}

#[cfg(not(target_os = "linux"))]
fn advise_huge_pages(_ptr: *mut u8, _len: usize) {}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn small_buffers_hold_what_init_wrote() {
        let mut n = 0u64;
        let mut buf = LargeBuffer::new(1000, || {
            n += 1;
            n
        });
        assert_eq!(buf.len(), 1000);
        assert_eq!(buf[0], 1);
        assert_eq!(buf[999], 1000);
        buf[5] = 5000;
        assert_eq!(buf.iter().filter(|&&v| v == 5000).count(), 1);
    }

    #[test]
    fn large_buffers_are_aligned_to_huge_pages() {
        let buf = LargeBuffer::new(HUGE_PAGE / 8 * 3, || 7u64);
        assert_eq!(buf.as_ptr() as usize % HUGE_PAGE, 0);
        assert!(buf.iter().all(|&v| v == 7));
    }

    #[test]
    fn every_element_is_dropped_once() {
        static DROPS: AtomicUsize = AtomicUsize::new(0);
        struct Counted;
        impl Drop for Counted {
            fn drop(&mut self) {
                DROPS.fetch_add(1, Ordering::Relaxed);
            }
        }
        drop(LargeBuffer::new(300, || Counted));
        assert_eq!(DROPS.load(Ordering::Relaxed), 300);
    }

    /// With THP available (`always` or `madvise`), a 64 MB buffer's mapping is eligible for huge
    /// pages: the kernel took the advice. Whether it actually finds free 2 MB pages depends on how
    /// fragmented memory is (on a loaded machine it may find none), so that is not asserted.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_large_table_is_eligible_for_huge_pages_when_the_kernel_offers_them() {
        let thp = std::fs::read_to_string("/sys/kernel/mm/transparent_hugepage/enabled")
            .unwrap_or_default();
        let offered = thp.contains("[always]") || thp.contains("[madvise]");
        let buf = LargeBuffer::new(64 * 1024 * 1024 / 8, || 1u64);
        let eligible = smaps_field(buf.as_ptr() as usize, "THPeligible:");
        assert_eq!(eligible, Some(u64::from(offered)), "THP {thp:?}");
        if offered {
            assert_eq!(buf.as_ptr() as usize % HUGE_PAGE, 0);
        }
    }

    /// A numeric field (e.g. `AnonHugePages:`, `THPeligible:`) of the mapping in /proc/self/smaps
    /// that contains `addr`, without its unit.
    #[cfg(target_os = "linux")]
    fn smaps_field(addr: usize, field: &str) -> Option<u64> {
        let smaps = std::fs::read_to_string("/proc/self/smaps").expect("read smaps");
        let mut inside = false;
        for line in smaps.lines() {
            if let Some((range, _)) = line.split_once(' ')
                && let Some((lo, hi)) = range.split_once('-')
                && let (Ok(lo), Ok(hi)) =
                    (usize::from_str_radix(lo, 16), usize::from_str_radix(hi, 16))
            {
                inside = (lo..hi).contains(&addr);
            } else if inside && let Some(v) = line.strip_prefix(field) {
                return v.trim().trim_end_matches("kB").trim().parse().ok();
            }
        }
        None
    }
}
