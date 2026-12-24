//! Bounded native code arena. The compiler owns writes and publishes only
//! executable addresses. The engine retires every link before resetting it.
use std::{io, ptr};

const CHUNK_SIZE: usize = 2 * 1024 * 1024;
const CAPACITY: usize = 16 * CHUNK_SIZE;
const ENTRY_ALIGN: usize = 16;

#[cfg(windows)]
mod win32 {
    use core::ffi::c_void;

    pub const MEM_COMMIT: u32 = 0x1000;
    pub const MEM_RESERVE: u32 = 0x2000;
    pub const MEM_RELEASE: u32 = 0x8000;
    pub const PAGE_READWRITE: u32 = 0x04;
    pub const PAGE_EXECUTE_READ: u32 = 0x20;
    pub const PAGE_SIZE: usize = 4096;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        pub fn VirtualAlloc(
            lp_address: *mut c_void,
            dw_size: usize,
            fl_allocation_type: u32,
            fl_protect: u32,
        ) -> *mut c_void;
        pub fn VirtualProtect(
            lp_address: *mut c_void,
            dw_size: usize,
            fl_new_protect: u32,
            lpfl_old_protect: *mut u32,
        ) -> i32;
        pub fn VirtualFree(lp_address: *mut c_void, dw_size: usize, dw_free_type: u32) -> i32;
        pub fn FlushInstructionCache(
            h_process: *mut c_void,
            lp_base_address: *const c_void,
            dw_size: usize,
        ) -> i32;
        pub fn GetCurrentProcess() -> *mut c_void;
    }
}

struct Mapping {
    ptr: *mut u8,
    #[cfg(unix)]
    len: usize,
}

// The owning compiler serializes emission, execution and generation changes.
unsafe impl Send for Mapping {}
unsafe impl Sync for Mapping {}

#[cfg(unix)]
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

#[cfg(unix)]
impl Drop for Mapping {
    fn drop(&mut self) {
        unsafe { libc::munmap(self.ptr.cast(), self.len) };
    }
}

#[cfg(windows)]
impl Mapping {
    fn new(len: usize, protect: u32) -> io::Result<Self> {
        let raw = unsafe {
            win32::VirtualAlloc(
                ptr::null_mut(),
                len,
                win32::MEM_COMMIT | win32::MEM_RESERVE,
                protect,
            )
        };
        if raw.is_null() {
            return Err(io::Error::last_os_error());
        }
        Ok(Self { ptr: raw.cast() })
    }
}

#[cfg(windows)]
impl Drop for Mapping {
    fn drop(&mut self) {
        unsafe {
            win32::VirtualFree(self.ptr.cast(), 0, win32::MEM_RELEASE);
        }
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

#[cfg(not(target_os = "linux"))]
struct Chunk {
    mapping: Mapping,
    used: usize,
    #[cfg(unix)]
    page_size: usize,
}

#[cfg(all(unix, not(target_os = "linux")))]
unsafe fn write_wx_bytes(dst: *mut u8, bytes: &[u8], page_size: usize) -> io::Result<()> {
    let offset_in_page = (dst as usize) & (page_size - 1);
    let page_ptr = dst.wrapping_sub(offset_in_page);
    let protect_len = (offset_in_page + bytes.len()).next_multiple_of(page_size);
    unsafe {
        if libc::mprotect(
            page_ptr.cast(),
            protect_len,
            libc::PROT_READ | libc::PROT_WRITE,
        ) != 0
        {
            return Err(io::Error::last_os_error());
        }
        ptr::copy_nonoverlapping(bytes.as_ptr(), dst, bytes.len());
        if libc::mprotect(
            page_ptr.cast(),
            protect_len,
            libc::PROT_READ | libc::PROT_EXEC,
        ) != 0
        {
            return Err(io::Error::last_os_error());
        }
    }
    Ok(())
}

#[cfg(all(unix, not(target_os = "linux")))]
impl Chunk {
    fn allocate() -> io::Result<Self> {
        let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        if page <= 0 {
            return Err(io::Error::last_os_error());
        }
        let mapping = Mapping::new(
            CHUNK_SIZE,
            libc::PROT_READ | libc::PROT_EXEC,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
            -1,
        )?;
        Ok(Self {
            mapping,
            used: 0,
            page_size: page as usize,
        })
    }

    unsafe fn write_wx(&self, start: usize, bytes: &[u8]) -> io::Result<*const u8> {
        unsafe {
            let dst = self.mapping.ptr.add(start);
            write_wx_bytes(dst, bytes, self.page_size)?;
            Ok(dst)
        }
    }
}

#[cfg(windows)]
unsafe fn write_wx_bytes(dst: *mut u8, bytes: &[u8]) -> io::Result<()> {
    let offset_in_page = (dst as usize) & (win32::PAGE_SIZE - 1);
    let page_ptr = dst.wrapping_sub(offset_in_page);
    let protect_len = (offset_in_page + bytes.len()).next_multiple_of(win32::PAGE_SIZE);
    let mut old_protect = 0u32;
    unsafe {
        if win32::VirtualProtect(
            page_ptr.cast(),
            protect_len,
            win32::PAGE_READWRITE,
            &mut old_protect,
        ) == 0
        {
            return Err(io::Error::last_os_error());
        }
        ptr::copy_nonoverlapping(bytes.as_ptr(), dst, bytes.len());
        if win32::VirtualProtect(
            page_ptr.cast(),
            protect_len,
            win32::PAGE_EXECUTE_READ,
            &mut old_protect,
        ) == 0
        {
            return Err(io::Error::last_os_error());
        }
        win32::FlushInstructionCache(win32::GetCurrentProcess(), dst.cast(), bytes.len());
    }
    Ok(())
}

#[cfg(windows)]
impl Chunk {
    fn allocate() -> io::Result<Self> {
        let mapping = Mapping::new(CHUNK_SIZE, win32::PAGE_EXECUTE_READ)?;
        Ok(Self { mapping, used: 0 })
    }

    unsafe fn write_wx(&self, start: usize, bytes: &[u8]) -> io::Result<*const u8> {
        unsafe {
            let dst = self.mapping.ptr.add(start);
            write_wx_bytes(dst, bytes)?;
            Ok(dst)
        }
    }
}

/// Published allocation inside [`CodeBuffer`], supporting W^X-safe `jmp rel32`
/// patching across Linux (dual-mapped RW/RX alias), non-Linux Unix (`mprotect`),
/// and Windows (`VirtualProtect` + `FlushInstructionCache`).
#[derive(Clone, Copy)]
pub(crate) struct CodeAllocation {
    pub rx: *const u8,
    #[cfg(target_os = "linux")]
    rw: *mut u8,
    #[cfg(all(unix, not(target_os = "linux")))]
    page_size: usize,
}

unsafe impl Send for CodeAllocation {}
unsafe impl Sync for CodeAllocation {}

impl CodeAllocation {
    /// Patch a 5-byte `jmp rel32` (`0xE9 <rel32>`) at `site_offset` so it jumps
    /// directly to `target_rx`. Returns `false` if the target is outside `i32`
    /// displacement range or the host refuses to transition page permissions.
    #[inline]
    pub(crate) unsafe fn patch_jmp_rel32(self, site_offset: usize, target_rx: *const u8) -> bool {
        let next_rx = (self.rx as usize).wrapping_add(site_offset + 5);
        let rel = (target_rx as isize).wrapping_sub(next_rx as isize);
        let Ok(rel32) = i32::try_from(rel) else {
            return false;
        };
        let bytes = rel32.to_le_bytes();
        #[cfg(target_os = "linux")]
        unsafe {
            let disp = self.rw.add(site_offset + 1);
            ptr::copy_nonoverlapping(bytes.as_ptr(), disp, 4);
            true
        }
        #[cfg(all(unix, not(target_os = "linux")))]
        unsafe {
            let disp = self.rx.cast_mut().add(site_offset + 1);
            write_wx_bytes(disp, &bytes, self.page_size).is_ok()
        }
        #[cfg(windows)]
        unsafe {
            let disp = self.rx.cast_mut().add(site_offset + 1);
            write_wx_bytes(disp, &bytes).is_ok()
        }
    }
}

pub struct CodeBuffer {
    chunks: Vec<Chunk>,
    capacity: usize,
    reserved: usize,
    emitted: usize,
    full: bool,
}

impl CodeBuffer {
    pub fn new() -> Self {
        Self {
            chunks: Vec::new(),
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

    fn reserve_slot(&mut self, len: usize) -> io::Result<Option<usize>> {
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
        Ok(Some(start))
    }

    #[cfg(target_os = "linux")]
    fn publish(&mut self, bytes: &[u8]) -> io::Result<Option<CodeAllocation>> {
        let len = bytes.len().next_multiple_of(ENTRY_ALIGN);
        let Some(start) = self.reserve_slot(len)? else {
            return Ok(None);
        };
        let chunk = self.chunks.last().expect("allocated code slab");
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
        let len = bytes.len().next_multiple_of(ENTRY_ALIGN);
        let Some(start) = self.reserve_slot(len)? else {
            return Ok(None);
        };
        let chunk = self.chunks.last().expect("allocated code slab");
        // No block executes while emission occurs; only the target page range
        // transitions RX -> RW -> RX so pages are never simultaneously W+X.
        let rx = unsafe { chunk.write_wx(start, bytes)? };
        Ok(Some(CodeAllocation {
            rx,
            #[cfg(unix)]
            page_size: chunk.page_size,
        }))
    }

    pub fn reset(&mut self) {
        self.chunks.truncate(1);
        if let Some(first) = self.chunks.first_mut() {
            first.used = 0;
        }
        self.reserved = self.chunks.len() * CHUNK_SIZE;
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn emitted_x64_stub_executes_and_reuses_slab_after_reset() {
        let mut buffer = CodeBuffer::new();
        buffer.capacity = CHUNK_SIZE;
        // mov eax, 42; ret
        let entry = buffer.emit(&[0xb8, 42, 0, 0, 0, 0xc3]).unwrap();
        let func: unsafe extern "sysv64" fn() -> u32 = unsafe { std::mem::transmute(entry) };
        assert_eq!(unsafe { func() }, 42);
        assert!(buffer.emit(&vec![0x90; CHUNK_SIZE]).is_none());
        assert!(buffer.is_full());

        buffer.reset();
        // mov eax, 99; ret
        let entry2 = buffer.emit(&[0xb8, 99, 0, 0, 0, 0xc3]).unwrap();
        assert_eq!(entry2, entry);
        let func2: unsafe extern "sysv64" fn() -> u32 = unsafe { std::mem::transmute(entry2) };
        assert_eq!(unsafe { func2() }, 99);
        assert_eq!(buffer.reserved_bytes(), CHUNK_SIZE);
        assert_eq!(buffer.emitted_bytes(), 6);
        assert!(!buffer.is_full());
    }

    #[cfg(target_os = "linux")]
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
