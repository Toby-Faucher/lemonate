//! Read-only file mapping for tablebase files, without a crate: on Unix a two-function
//! `extern "C"` shim over libc's `mmap`/`munmap` (the way the search declares
//! `clock_gettime`); elsewhere the file is read into memory.

use std::fs::File;
use std::io;
use std::path::Path;

/// A whole file, mapped read-only (or read into memory off Unix).
pub(super) struct Mapped {
    #[cfg(unix)]
    ptr: *const u8,
    #[cfg(unix)]
    len: usize,
    #[cfg(not(unix))]
    bytes: Vec<u8>,
}

// SAFETY: the mapping is read-only and private, never written after creation, and unmapped
// only in `drop`; sharing `&[u8]` views of it between threads is sound.
unsafe impl Send for Mapped {}
// SAFETY: see `Send` above.
unsafe impl Sync for Mapped {}

#[cfg(unix)]
mod sys {
    use std::ffi::c_void;

    pub const PROT_READ: i32 = 1;
    pub const MAP_PRIVATE: i32 = 2;
    pub const MAP_FAILED: *mut c_void = !0usize as *mut c_void;

    unsafe extern "C" {
        // `off_t` is a C `long` on the 64-bit and 32-bit Unix targets we build for.
        pub fn mmap(
            addr: *mut c_void,
            len: usize,
            prot: i32,
            flags: i32,
            fd: i32,
            offset: isize,
        ) -> *mut c_void;
        pub fn munmap(addr: *mut c_void, len: usize) -> i32;
    }
}

impl Mapped {
    /// Map `path` read-only. An empty file is an error: no table is empty.
    pub(super) fn open(path: &Path) -> io::Result<Self> {
        let file = File::open(path)?;
        let len = usize::try_from(file.metadata()?.len())
            .map_err(|_| io::Error::other("file too large to map"))?;
        if len == 0 {
            return Err(io::Error::other("empty file"));
        }
        Self::map(&file, len)
    }

    #[cfg(unix)]
    fn map(file: &File, len: usize) -> io::Result<Self> {
        use std::os::unix::io::AsRawFd;
        // SAFETY: a fresh private read-only mapping of an open descriptor; the kernel picks the
        // address. The descriptor may be closed afterwards, the mapping stays valid.
        let ptr = unsafe {
            sys::mmap(
                std::ptr::null_mut(),
                len,
                sys::PROT_READ,
                sys::MAP_PRIVATE,
                file.as_raw_fd(),
                0,
            )
        };
        if ptr == sys::MAP_FAILED || ptr.is_null() {
            return Err(io::Error::last_os_error());
        }
        Ok(Self {
            ptr: ptr as *const u8,
            len,
        })
    }

    #[cfg(not(unix))]
    fn map(file: &File, len: usize) -> io::Result<Self> {
        use std::io::Read;
        let mut bytes = Vec::with_capacity(len);
        let mut file = file;
        file.read_to_end(&mut bytes)?;
        Ok(Self { bytes })
    }

    /// The file's bytes.
    #[inline]
    pub(super) fn bytes(&self) -> &[u8] {
        #[cfg(unix)]
        {
            // SAFETY: `ptr` maps `len` readable bytes until `drop`, which needs `&mut self`.
            unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
        }
        #[cfg(not(unix))]
        {
            &self.bytes
        }
    }
}

impl Drop for Mapped {
    fn drop(&mut self) {
        #[cfg(unix)]
        // SAFETY: unmaps exactly the region `map` created; no view outlives `self`.
        unsafe {
            sys::munmap(self.ptr as *mut std::ffi::c_void, self.len);
        }
    }
}
