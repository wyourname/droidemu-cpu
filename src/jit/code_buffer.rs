//! Bounded native code arena. The compiler owns writes and publishes only
//! executable addresses. The engine retires every link before resetting it.
use std::{io, ptr};

const CHUNK_SIZE: usize = 2 * 1024 * 1024;
const CAPACITY: usize = 16 * CHUNK_SIZE;
const ENTRY_ALIGN: usize = 16;

struct Mapping {
    ptr: *mut u8,
    len: usize,
}

// The owning compiler serializes emission, execution and generation changes.
unsafe impl Send for Mapping {}
unsafe impl Sync for Mapping {}

impl Mapping {
    fn new(len: usize, prot: i32, flags: i32, fd: i32) -> io::Result<Self> {
        let raw = unsafe { libc::mmap(ptr::null_mut(), len, prot, flags, fd, 0) };
        if raw == libc::MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        Ok(Self {
            ptr: raw.cast(),
            len,
        })
    }
}

impl Drop for Mapping {
    fn drop(&mut self) {
        unsafe { libc::munmap(self.ptr.cast(), self.len) };
    }
}

#[cfg(target_os = "linux")]
struct Chunk {
    writable: Mapping,
    executable: Mapping,
    used: usize,
}

#[cfg(target_os = "linux")]
impl Chunk {
    fn allocate() -> io::Result<Self> {
        use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};

        let fd = unsafe { libc::memfd_create(c"droidemu-cpu".as_ptr(), libc::MFD_CLOEXEC) };
        if fd < 0 {
            return Err(io::Error::last_os_error());
        }
        let fd = unsafe { OwnedFd::from_raw_fd(fd) };
        if unsafe { libc::ftruncate(fd.as_raw_fd(), CHUNK_SIZE as libc::off_t) } != 0 {
            return Err(io::Error::last_os_error());
        }
        let map = |permission| {
            Mapping::new(
                CHUNK_SIZE,
                libc::PROT_READ | permission,
                libc::MAP_SHARED,
                fd.as_raw_fd(),
            )
        };
        Ok(Self {
            writable: map(libc::PROT_WRITE)?,
            executable: map(libc::PROT_EXEC)?,
            used: 0,
        })
    }
}

/// Published allocation inside [`CodeBuffer`], pairing its executable entry
/// pointer with its W^X-separated writable alias on Linux for safe rel32 patching.
#[derive(Clone, Copy)]
pub(crate) struct CodeAllocation {
    pub rx: *const u8,
    #[cfg(target_os = "linux")]
    rw: *mut u8,
}

unsafe impl Send for CodeAllocation {}
unsafe impl Sync for CodeAllocation {}

impl CodeAllocation {
    /// Patch a 5-byte `jmp rel32` (`0xE9 <rel32>`) at `site_offset` so it jumps
    /// directly to `target_rx`. Returns `false` if the target is outside `i32`
    /// displacement range or this host does not use dual-mapped W^X slabs.
    #[inline]
    pub(crate) unsafe fn patch_jmp_rel32(self, site_offset: usize, target_rx: *const u8) -> bool {
        #[cfg(target_os = "linux")]
        {
            let next_rx = (self.rx as usize).wrapping_add(site_offset + 5);
            let rel = (target_rx as isize).wrapping_sub(next_rx as isize);
            let Ok(rel32) = i32::try_from(rel) else {
                return false;
            };
            unsafe {
                let disp = self.rw.add(site_offset + 1);
                ptr::copy_nonoverlapping(rel32.to_le_bytes().as_ptr(), disp, 4);
            }
            true
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (site_offset, target_rx);
            false
        }
    }
}

pub struct CodeBuffer {
    #[cfg(target_os = "linux")]
    chunks: Vec<Chunk>,
    #[cfg(not(target_os = "linux"))]
    mappings: Vec<Mapping>,
    capacity: usize,
    reserved: usize,
    emitted: usize,
    full: bool,
}

impl CodeBuffer {
    pub fn new() -> Self {
        Self {
            #[cfg(target_os = "linux")]
            chunks: Vec::new(),
            #[cfg(not(target_os = "linux"))]
            mappings: Vec::new(),
            capacity: CAPACITY,
            reserved: 0,
            emitted: 0,
            full: false,
        }
    }

    pub fn emit(&mut self, bytes: &[u8]) -> Option<*const u8> {
        self.emit_patchable(bytes).map(|alloc| alloc.rx)
    }

    pub(crate) fn emit_patchable(&mut self, bytes: &[u8]) -> Option<CodeAllocation> {
        if bytes.is_empty() {
            return None;
        }
        match self.publish(bytes) {
            Ok(Some(alloc)) => {
                self.emitted += bytes.len();
                Some(alloc)
            }
            Ok(None) => {
                self.full = true;
                None
            }
            Err(error) => {
                log::warn!("DroidEmuCpu failed to publish native code: {error}");
                None
            }
        }
    }

    #[cfg(target_os = "linux")]
    fn publish(&mut self, bytes: &[u8]) -> io::Result<Option<CodeAllocation>> {
        let len = bytes.len().next_multiple_of(ENTRY_ALIGN);
        assert!(
            len <= CHUNK_SIZE,
            "native block exceeds an entire code slab"
        );
        if self
            .chunks
            .last()
            .is_none_or(|chunk| chunk.used + len > CHUNK_SIZE)
        {
            if self.reserved + CHUNK_SIZE > self.capacity {
                return Ok(None);
            }
            self.chunks.push(Chunk::allocate()?);
            self.reserved += CHUNK_SIZE;
        }
        let chunk = self.chunks.last_mut().expect("allocated code slab");
        let start = chunk.used;
        chunk.used += len;
        // Both views share the same backing bytes. No block is running while
        // emission or reset occurs, and the published entry is always RX.
        unsafe {
            let rw = chunk.writable.ptr.add(start);
            let rx = chunk.executable.ptr.add(start);
            ptr::copy_nonoverlapping(bytes.as_ptr(), rw, bytes.len());
            Ok(Some(CodeAllocation { rx, rw }))
        }
    }

    #[cfg(not(target_os = "linux"))]
    fn publish(&mut self, bytes: &[u8]) -> io::Result<Option<CodeAllocation>> {
        // On other Unix hosts seal each allocation once, without reopening
        // pages that contain already published entry points.
        let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        if page <= 0 {
            return Err(io::Error::last_os_error());
        }
        let len = bytes.len().next_multiple_of(page as usize);
        if self.reserved + len > self.capacity {
            return Ok(None);
        }
        let mapping = Mapping::new(
            len,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
            -1,
        )?;
        let entry = mapping.ptr;
        unsafe {
            ptr::copy_nonoverlapping(bytes.as_ptr(), entry, bytes.len());
            if libc::mprotect(entry.cast(), len, libc::PROT_READ | libc::PROT_EXEC) != 0 {
                return Err(io::Error::last_os_error());
            }
        }
        self.mappings.push(mapping);
        self.reserved += len;
        Ok(Some(CodeAllocation { rx: entry }))
    }

    pub fn reset(&mut self) {
        #[cfg(target_os = "linux")]
        {
            self.chunks.truncate(1);
            if let Some(first) = self.chunks.first_mut() {
                first.used = 0;
            }
            self.reserved = self.chunks.len() * CHUNK_SIZE;
        }
        #[cfg(not(target_os = "linux"))]
        {
            self.mappings.clear();
            self.reserved = 0;
        }
        self.emitted = 0;
        self.full = false;
    }

    pub fn emitted_bytes(&self) -> usize {
        self.emitted
    }

    pub fn reserved_bytes(&self) -> usize {
        self.reserved
    }

    pub fn is_full(&self) -> bool {
        self.full
    }
}

impl Default for CodeBuffer {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;

    #[test]
    fn executable_alias_is_read_only_and_reused_after_reset() {
        let mut buffer = CodeBuffer::new();
        buffer.capacity = CHUNK_SIZE;
        let entry = buffer.emit(&[0xc3]).unwrap();
        let maps = std::fs::read_to_string("/proc/self/maps").unwrap();
        for (address, expected) in [
            (entry as usize, "r-xs"),
            (buffer.chunks[0].writable.ptr as usize, "rw-s"),
        ] {
            let permissions = maps.lines().find_map(|line| {
                let mut fields = line.split_whitespace();
                let (start, end) = fields.next()?.split_once('-')?;
                let range =
                    usize::from_str_radix(start, 16).ok()?..usize::from_str_radix(end, 16).ok()?;
                range.contains(&address).then(|| fields.next().unwrap())
            });
            assert_eq!(permissions, Some(expected));
        }
        assert_eq!(unsafe { entry.read() }, 0xc3);
        assert!(buffer.emit(&vec![0x90; CHUNK_SIZE]).is_none());
        assert!(buffer.is_full());
        buffer.reset();
        assert_eq!(buffer.emit(&[0x90, 0xc3]), Some(entry));
        assert_eq!(unsafe { entry.read() }, 0x90);
        assert_eq!(buffer.reserved_bytes(), CHUNK_SIZE);
        assert_eq!(buffer.emitted_bytes(), 2);
        assert!(!buffer.is_full());
    }
}
