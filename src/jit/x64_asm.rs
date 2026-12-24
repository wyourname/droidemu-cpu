//! Minimal, typed, zero-dependency x86-64 macro assembler for DroidEmuCpu.

/// 64-bit general-purpose x86-64 register encoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Reg {
    Rax = 0,
    Rcx = 1,
    Rdx = 2,
    Rbx = 3,
    Rsp = 4,
    Rbp = 5,
    Rsi = 6,
    Rdi = 7,
    R8 = 8,
    R9 = 9,
    R10 = 10,
    R11 = 11,
    R12 = 12,
    R13 = 13,
    R14 = 14,
    R15 = 15,
}

impl Reg {
    #[inline(always)]
    pub const fn code(self) -> u8 {
        self as u8
    }

    #[inline(always)]
    pub const fn low3(self) -> u8 {
        (self as u8) & 7
    }

    #[inline(always)]
    pub const fn hi(self) -> u8 {
        (self as u8) >> 3
    }
}

/// 128-bit SSE/XMM register encoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Xmm {
    Xmm0 = 0,
    Xmm1 = 1,
    Xmm2 = 2,
    Xmm3 = 3,
    Xmm4 = 4,
    Xmm5 = 5,
    Xmm6 = 6,
    Xmm7 = 7,
    Xmm8 = 8,
    Xmm9 = 9,
    Xmm10 = 10,
    Xmm11 = 11,
    Xmm12 = 12,
    Xmm13 = 13,
    Xmm14 = 14,
    Xmm15 = 15,
}

impl Xmm {
    #[inline(always)]
    pub const fn code(self) -> u8 {
        self as u8
    }

    #[inline(always)]
    pub const fn low3(self) -> u8 {
        (self as u8) & 7
    }

    #[inline(always)]
    pub const fn hi(self) -> u8 {
        (self as u8) >> 3
    }
}

/// x86-64 condition code (low nibble of Jcc/CMOVcc/SETcc opcodes).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Cond {
    O = 0x0,
    No = 0x1,
    B = 0x2,
    Ae = 0x3,
    E = 0x4,
    Ne = 0x5,
    Be = 0x6,
    A = 0x7,
    S = 0x8,
    Ns = 0x9,
    P = 0xA,
    Np = 0xB,
    L = 0xC,
    Ge = 0xD,
    Le = 0xE,
    G = 0xF,
}

/// Handle to a code label for forward and backward relative jumps.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Label(usize);

struct Patch {
    /// Offset of the 4-byte `rel32` field in `code`.
    rel32_offset: usize,
    label: usize,
}

/// Byte buffer emitter for x86-64 machine code.
pub struct Assembler {
    code: Vec<u8>,
    labels: Vec<Option<usize>>,
    patches: Vec<Patch>,
}

impl Assembler {
    pub fn with_capacity(bytes: usize) -> Self {
        Self {
            code: Vec::with_capacity(bytes),
            labels: Vec::with_capacity(32),
            patches: Vec::with_capacity(32),
        }
    }

    #[inline(always)]
    pub fn pos(&self) -> usize {
        self.code.len()
    }

    pub fn new_label(&mut self) -> Label {
        let id = self.labels.len();
        self.labels.push(None);
        Label(id)
    }

    pub fn bind(&mut self, label: Label) {
        debug_assert!(self.labels[label.0].is_none(), "label bound twice");
        self.labels[label.0] = Some(self.code.len());
    }

    #[inline(always)]
    pub fn label_pos(&self, label: Label) -> usize {
        self.labels[label.0].expect("referenced label was never bound")
    }

    /// Resolve all pending label patches and return the assembled byte buffer.
    pub fn finish(mut self) -> Vec<u8> {
        for patch in &self.patches {
            let target = self.labels[patch.label].expect("referenced label was never bound");
            let next_ip = patch.rel32_offset + 4;
            let rel = (target as isize) - (next_ip as isize);
            let rel32 = i32::try_from(rel).expect("relative jump out of i32 range");
            self.code[patch.rel32_offset..patch.rel32_offset + 4]
                .copy_from_slice(&rel32.to_le_bytes());
        }
        self.code
    }

    #[inline(always)]
    fn emit_u8(&mut self, b: u8) {
        self.code.push(b);
    }

    #[inline(always)]
    fn emit_u16(&mut self, v: u16) {
        self.code.extend_from_slice(&v.to_le_bytes());
    }

    #[inline(always)]
    fn emit_u32(&mut self, v: u32) {
        self.code.extend_from_slice(&v.to_le_bytes());
    }

    #[inline(always)]
    fn emit_i32(&mut self, v: i32) {
        self.code.extend_from_slice(&v.to_le_bytes());
    }

    #[inline(always)]
    fn emit_u64(&mut self, v: u64) {
        self.code.extend_from_slice(&v.to_le_bytes());
    }

    #[inline(always)]
    fn emit_rex(&mut self, w: bool, r: u8, x: u8, b: u8, force: bool) {
        let bits = ((w as u8) << 3) | ((r & 1) << 2) | ((x & 1) << 1) | (b & 1);
        if force || bits != 0 {
            self.emit_u8(0x40 | bits);
        }
    }

    #[inline(always)]
    fn emit_sse_mem(&mut self, prefix: u8, opcode: u8, xmm: Xmm, base: Reg, disp: i32) {
        self.emit_u8(prefix);
        self.emit_rex(false, xmm.hi(), 0, base.hi(), false);
        self.emit_u8(0x0F);
        self.emit_u8(opcode);
        self.emit_modrm_disp(xmm.low3(), base, disp);
    }

    /// Load an unaligned 128-bit vector from `[base + disp]` into `dst`.
    pub fn movdqu_xmm_rm(&mut self, dst: Xmm, base: Reg, disp: i32) {
        self.emit_sse_mem(0xF3, 0x6F, dst, base, disp);
    }

    /// Store an unaligned 128-bit vector from `src` to `[base + disp]`.
    pub fn movdqu_mr_xmm(&mut self, base: Reg, disp: i32, src: Xmm) {
        self.emit_sse_mem(0xF3, 0x7F, src, base, disp);
    }

    /// Load an unaligned 128-bit vector from `[base + index + disp]` into `dst`.
    pub fn movdqu_xmm_rm_idx(&mut self, dst: Xmm, base: Reg, index: Reg, disp: i32) {
        self.emit_u8(0xF3);
        self.emit_rex(false, dst.hi(), index.hi(), base.hi(), false);
        self.emit_u8(0x0F);
        self.emit_u8(0x6F);
        self.emit_modrm_sib(dst.low3(), base, index, 0, disp);
    }

    /// Store an unaligned 128-bit vector from `src` to `[base + index + disp]`.
    pub fn movdqu_mr_idx_xmm(&mut self, base: Reg, index: Reg, disp: i32, src: Xmm) {
        self.emit_u8(0xF3);
        self.emit_rex(false, src.hi(), index.hi(), base.hi(), false);
        self.emit_u8(0x0F);
        self.emit_u8(0x7F);
        self.emit_modrm_sib(src.low3(), base, index, 0, disp);
    }

    /// Load a scalar f32/f64 from memory into an XMM register.
    pub fn mov_scalar_xmm_rm(&mut self, is_64: bool, dst: Xmm, base: Reg, disp: i32) {
        self.emit_sse_mem(if is_64 { 0xF2 } else { 0xF3 }, 0x10, dst, base, disp);
    }

    /// Store the low scalar f32/f64 lane of an XMM register to memory.
    pub fn mov_scalar_mr_xmm(&mut self, is_64: bool, base: Reg, disp: i32, src: Xmm) {
        self.emit_sse_mem(if is_64 { 0xF2 } else { 0xF3 }, 0x11, src, base, disp);
    }

    /// Copy a scalar f32/f64 lane between XMM registers.
    pub fn mov_scalar_xmm_xmm(&mut self, is_64: bool, dst: Xmm, src: Xmm) {
        self.emit_sse_rr(if is_64 { 0xF2 } else { 0xF3 }, 0x10, dst, src);
    }

    /// Apply ADD/SUB/MUL/DIV to the low scalar f32/f64 lane in `dst`.
    pub fn scalar_fp_rr(&mut self, is_64: bool, opcode: u8, dst: Xmm, src: Xmm) {
        self.emit_sse_rr(if is_64 { 0xF2 } else { 0xF3 }, opcode, dst, src);
    }

    /// Load a 32-bit GPR value into the low lane of an XMM register.
    pub fn movd_xmm_r32(&mut self, dst: Xmm, src: Reg) {
        self.emit_u8(0x66);
        self.emit_rex(false, dst.hi(), 0, src.hi(), false);
        self.emit_u8(0x0F);
        self.emit_u8(0x6E);
        self.emit_modrm_rr_bits(dst.low3(), src.low3());
    }

    /// Load a 64-bit GPR value into the low lane of an XMM register.
    pub fn movq_xmm_r64(&mut self, dst: Xmm, src: Reg) {
        self.emit_u8(0x66);
        self.emit_rex(true, dst.hi(), 0, src.hi(), false);
        self.emit_u8(0x0F);
        self.emit_u8(0x6E);
        self.emit_modrm_rr_bits(dst.low3(), src.low3());
    }

    /// Apply a packed scalar bitwise operation to the low FP lane.
    pub fn scalar_fp_bitwise_rr(&mut self, is_64: bool, opcode: u8, dst: Xmm, src: Xmm) {
        self.emit_sse_rr_optional(is_64.then_some(0x66), opcode, dst, src);
    }

    /// Apply a scalar FP operation where the same XMM register is both operands.
    pub fn scalar_fp_unary_rr(&mut self, is_64: bool, opcode: u8, dst: Xmm) {
        self.scalar_fp_rr(is_64, opcode, dst, dst);
    }

    /// Load a 64-bit value from `[base + disp]` into the low lane of `dst`, zeroing bits 64..127.
    pub fn movq_xmm_rm(&mut self, dst: Xmm, base: Reg, disp: i32) {
        self.emit_sse_mem(0xF3, 0x7E, dst, base, disp);
    }

    /// Store the low 64 bits of `src` to `[base + disp]`.
    pub fn movq_mr_xmm(&mut self, base: Reg, disp: i32, src: Xmm) {
        self.emit_sse_mem(0x66, 0xD6, src, base, disp);
    }

    /// Move the low 32 bits of `src` XMM into 32-bit GPR `dst` (zero-extended to 64-bit).
    pub fn movd_r32_xmm(&mut self, dst: Reg, src: Xmm) {
        self.emit_u8(0x66);
        self.emit_rex(false, src.hi(), 0, dst.hi(), false);
        self.emit_u8(0x0F);
        self.emit_u8(0x7E);
        self.emit_modrm_rr_bits(src.low3(), dst.low3());
    }

    /// Move the low 64 bits of `src` XMM into 64-bit GPR `dst`.
    pub fn movq_r64_xmm(&mut self, dst: Reg, src: Xmm) {
        self.emit_u8(0x66);
        self.emit_rex(true, src.hi(), 0, dst.hi(), false);
        self.emit_u8(0x0F);
        self.emit_u8(0x7E);
        self.emit_modrm_rr_bits(src.low3(), dst.low3());
    }

    /// Unordered scalar FP compare (`ucomiss` / `ucomisd`).
    pub fn ucomi_scalar_rr(&mut self, is_64: bool, lhs: Xmm, rhs: Xmm) {
        self.emit_sse_rr_optional(is_64.then_some(0x66), 0x2E, lhs, rhs);
    }

    /// Convert signed 32-bit or 64-bit GPR `src` to scalar f32/f64 in `dst`.
    pub fn cvtsi2fp_r(&mut self, fp_is_64: bool, int_is_64: bool, dst: Xmm, src: Reg) {
        self.emit_u8(if fp_is_64 { 0xF2 } else { 0xF3 });
        self.emit_rex(int_is_64, dst.hi(), 0, src.hi(), false);
        self.emit_u8(0x0F);
        self.emit_u8(0x2A);
        self.emit_modrm_rr_bits(dst.low3(), src.low3());
    }

    /// Convert scalar f32/f64 `src` with truncation toward zero into signed 32/64-bit GPR `dst`.
    pub fn cvttfp2si_r(&mut self, fp_is_64: bool, int_is_64: bool, dst: Reg, src: Xmm) {
        self.emit_u8(if fp_is_64 { 0xF2 } else { 0xF3 });
        self.emit_rex(int_is_64, dst.hi(), 0, src.hi(), false);
        self.emit_u8(0x0F);
        self.emit_u8(0x2C);
        self.emit_modrm_rr_bits(dst.low3(), src.low3());
    }

    /// Convert scalar f32 -> f64 (`cvtss2sd`) or f64 -> f32 (`cvtsd2ss`).
    pub fn cvt_scalar_fp_rr(&mut self, src_is_64: bool, dst: Xmm, src: Xmm) {
        self.emit_sse_rr(if src_is_64 { 0xF2 } else { 0xF3 }, 0x5A, dst, src);
    }

    /// Apply packed f32/f64 arithmetic (`ADD`/`SUB`/`MUL`/`DIV`: `0x58`/`0x5C`/`0x59`/`0x5E`).
    pub fn packed_fp_rr(&mut self, is_64: bool, opcode: u8, dst: Xmm, src: Xmm) {
        self.emit_sse_rr_optional(is_64.then_some(0x66), opcode, dst, src);
    }

    /// Emit a `66 0F <opcode> dst, src` SSE2 packed integer instruction.
    pub fn sse2_rr(&mut self, opcode: u8, dst: Xmm, src: Xmm) {
        self.emit_sse_rr(0x66, opcode, dst, src);
    }

    /// Emit a `66 0F <opcode> /<ext> dst, imm8` SSE2 packed shift-by-immediate instruction.
    pub fn sse2_shift_ri(&mut self, opcode: u8, ext: u8, dst: Xmm, imm8: u8) {
        self.emit_u8(0x66);
        self.emit_rex(false, 0, 0, dst.hi(), false);
        self.emit_u8(0x0F);
        self.emit_u8(opcode);
        self.emit_modrm_rr_bits(ext, dst.low3());
        self.emit_u8(imm8);
    }

    /// Emit `shufps dst, src, imm8` (`0F C6 /r ib`).
    pub fn shufps_rri(&mut self, dst: Xmm, src: Xmm, imm8: u8) {
        self.emit_sse_rr_optional(None, 0xC6, dst, src);
        self.emit_u8(imm8);
    }

    /// Emit `pshufd` (`0x66`), `pshuflw` (`0xF2`), or `pshufhw` (`0xF3`) with `imm8`.
    pub fn pshuf_rri(&mut self, prefix: u8, dst: Xmm, src: Xmm, imm8: u8) {
        self.emit_sse_rr(prefix, 0x70, dst, src);
        self.emit_u8(imm8);
    }

    #[inline(always)]
    fn emit_sse_rr_optional(&mut self, prefix: Option<u8>, opcode: u8, dst: Xmm, src: Xmm) {
        if let Some(prefix) = prefix {
            self.emit_u8(prefix);
        }
        self.emit_rex(false, dst.hi(), 0, src.hi(), false);
        self.emit_u8(0x0F);
        self.emit_u8(opcode);
        self.emit_modrm_rr_bits(dst.low3(), src.low3());
    }

    #[inline(always)]
    fn emit_sse_rr(&mut self, prefix: u8, opcode: u8, dst: Xmm, src: Xmm) {
        self.emit_sse_rr_optional(Some(prefix), opcode, dst, src);
    }

    #[inline(always)]
    fn emit_modrm_rr_bits(&mut self, reg: u8, rm: u8) {
        self.emit_u8(0xC0 | ((reg & 7) << 3) | (rm & 7));
    }

    #[inline(always)]
    fn emit_modrm_rr(&mut self, reg: u8, rm: Reg) {
        self.emit_modrm_rr_bits(reg, rm.low3());
    }

    fn emit_modrm_disp(&mut self, reg: u8, base: Reg, disp: i32) {
        let base_low = base.low3();
        let reg_bits = (reg & 7) << 3;
        if disp == 0 && base_low != 5 {
            self.emit_u8(reg_bits | base_low);
            if base_low == 4 {
                self.emit_u8(0x24); // SIB: base=RSP/R12, no index
            }
        } else if (-128..=127).contains(&disp) {
            self.emit_u8(0x40 | reg_bits | base_low);
            if base_low == 4 {
                self.emit_u8(0x24);
            }
            self.emit_u8(disp as i8 as u8);
        } else {
            self.emit_u8(0x80 | reg_bits | base_low);
            if base_low == 4 {
                self.emit_u8(0x24);
            }
            self.emit_i32(disp);
        }
    }

    fn emit_modrm_sib(&mut self, reg: u8, base: Reg, index: Reg, scale: u8, disp: i32) {
        debug_assert!(index != Reg::Rsp, "RSP cannot be encoded as SIB index");
        let base_low = base.low3();
        let reg_bits = (reg & 7) << 3;
        let sib = ((scale & 3) << 6) | (index.low3() << 3) | base_low;
        if disp == 0 && base_low != 5 {
            self.emit_u8(reg_bits | 4);
            self.emit_u8(sib);
        } else if (-128..=127).contains(&disp) {
            self.emit_u8(0x40 | reg_bits | 4);
            self.emit_u8(sib);
            self.emit_u8(disp as i8 as u8);
        } else {
            self.emit_u8(0x80 | reg_bits | 4);
            self.emit_u8(sib);
            self.emit_i32(disp);
        }
    }

    // ===== Stack & Control =====

    pub fn push(&mut self, reg: Reg) {
        self.emit_rex(false, 0, 0, reg.hi(), false);
        self.emit_u8(0x50 + reg.low3());
    }

    pub fn pop(&mut self, reg: Reg) {
        self.emit_rex(false, 0, 0, reg.hi(), false);
        self.emit_u8(0x58 + reg.low3());
    }

    pub fn ret(&mut self) {
        self.emit_u8(0xC3);
    }

    pub fn nop(&mut self) {
        self.emit_u8(0x90);
    }

    pub fn call_r(&mut self, target: Reg) {
        self.emit_rex(false, 0, 0, target.hi(), false);
        self.emit_u8(0xFF);
        self.emit_modrm_rr(2, target);
    }

    pub fn jmp_r(&mut self, target: Reg) {
        self.emit_rex(false, 0, 0, target.hi(), false);
        self.emit_u8(0xFF);
        self.emit_modrm_rr(4, target);
    }

    pub fn jmp_m(&mut self, base: Reg, disp: i32) {
        self.emit_rex(false, 0, 0, base.hi(), false);
        self.emit_u8(0xFF);
        self.emit_modrm_disp(4, base, disp);
    }

    pub fn jmp(&mut self, label: Label) {
        self.emit_u8(0xE9);
        let rel32_offset = self.code.len();
        self.emit_i32(0);
        self.patches.push(Patch {
            rel32_offset,
            label: label.0,
        });
    }

    pub fn jcc(&mut self, cond: Cond, label: Label) {
        self.emit_u8(0x0F);
        self.emit_u8(0x80 | cond as u8);
        let rel32_offset = self.code.len();
        self.emit_i32(0);
        self.patches.push(Patch {
            rel32_offset,
            label: label.0,
        });
    }

    // ===== Moves & Loads/Stores =====

    pub fn mov_rr(&mut self, dst: Reg, src: Reg) {
        if dst == src {
            return;
        }
        self.emit_rex(true, src.hi(), 0, dst.hi(), false);
        self.emit_u8(0x89);
        self.emit_modrm_rr(src.low3(), dst);
    }

    pub fn mov32_rr(&mut self, dst: Reg, src: Reg) {
        self.emit_rex(false, src.hi(), 0, dst.hi(), false);
        self.emit_u8(0x89);
        self.emit_modrm_rr(src.low3(), dst);
    }

    /// Move 32-bit zero-extended immediate into `dst`.
    pub fn mov_ri32(&mut self, dst: Reg, imm: u32) {
        if imm == 0 {
            self.xor32_rr(dst, dst);
            return;
        }
        self.emit_rex(false, 0, 0, dst.hi(), false);
        self.emit_u8(0xB8 + dst.low3());
        self.emit_u32(imm);
    }

    /// Move 64-bit immediate into `dst`, picking the shortest encoding.
    pub fn mov_ri64(&mut self, dst: Reg, imm: u64) {
        if imm == 0 {
            self.xor32_rr(dst, dst);
        } else if imm <= u32::MAX as u64 {
            self.mov_ri32(dst, imm as u32);
        } else if (imm as i64) >= i32::MIN as i64 && (imm as i64) <= i32::MAX as i64 {
            // mov r/m64, sign-extended imm32
            self.emit_rex(true, 0, 0, dst.hi(), false);
            self.emit_u8(0xC7);
            self.emit_modrm_rr(0, dst);
            self.emit_i32(imm as i32);
        } else {
            self.emit_rex(true, 0, 0, dst.hi(), false);
            self.emit_u8(0xB8 + dst.low3());
            self.emit_u64(imm);
        }
    }

    /// `dst = *(u64*)(base + disp)`
    pub fn mov_rm(&mut self, dst: Reg, base: Reg, disp: i32) {
        self.emit_rex(true, dst.hi(), 0, base.hi(), false);
        self.emit_u8(0x8B);
        self.emit_modrm_disp(dst.low3(), base, disp);
    }

    /// `*(u64*)(base + disp) = src`
    pub fn mov_mr(&mut self, base: Reg, disp: i32, src: Reg) {
        self.emit_rex(true, src.hi(), 0, base.hi(), false);
        self.emit_u8(0x89);
        self.emit_modrm_disp(src.low3(), base, disp);
    }

    /// `dst = *(u32*)(base + disp)` (zero-extended to 64-bit)
    pub fn mov32_rm(&mut self, dst: Reg, base: Reg, disp: i32) {
        self.emit_rex(false, dst.hi(), 0, base.hi(), false);
        self.emit_u8(0x8B);
        self.emit_modrm_disp(dst.low3(), base, disp);
    }

    /// `*(u32*)(base + disp) = src as u32`
    pub fn mov32_mr(&mut self, base: Reg, disp: i32, src: Reg) {
        self.emit_rex(false, src.hi(), 0, base.hi(), false);
        self.emit_u8(0x89);
        self.emit_modrm_disp(src.low3(), base, disp);
    }

    pub fn movzx8_rm(&mut self, dst: Reg, base: Reg, disp: i32) {
        self.emit_rex(false, dst.hi(), 0, base.hi(), false);
        self.emit_u8(0x0F);
        self.emit_u8(0xB6);
        self.emit_modrm_disp(dst.low3(), base, disp);
    }

    pub fn movzx16_rm(&mut self, dst: Reg, base: Reg, disp: i32) {
        self.emit_rex(false, dst.hi(), 0, base.hi(), false);
        self.emit_u8(0x0F);
        self.emit_u8(0xB7);
        self.emit_modrm_disp(dst.low3(), base, disp);
    }

    pub fn movsx8_rm(&mut self, dst: Reg, base: Reg, disp: i32) {
        self.emit_rex(true, dst.hi(), 0, base.hi(), false);
        self.emit_u8(0x0F);
        self.emit_u8(0xBE);
        self.emit_modrm_disp(dst.low3(), base, disp);
    }

    pub fn movsx16_rm(&mut self, dst: Reg, base: Reg, disp: i32) {
        self.emit_rex(true, dst.hi(), 0, base.hi(), false);
        self.emit_u8(0x0F);
        self.emit_u8(0xBF);
        self.emit_modrm_disp(dst.low3(), base, disp);
    }

    pub fn movsx32_rm(&mut self, dst: Reg, base: Reg, disp: i32) {
        self.emit_rex(true, dst.hi(), 0, base.hi(), false);
        self.emit_u8(0x63);
        self.emit_modrm_disp(dst.low3(), base, disp);
    }

    pub fn mov8_mr(&mut self, base: Reg, disp: i32, src: Reg) {
        self.emit_rex(false, src.hi(), 0, base.hi(), src.code() >= 4);
        self.emit_u8(0x88);
        self.emit_modrm_disp(src.low3(), base, disp);
    }

    pub fn mov16_mr(&mut self, base: Reg, disp: i32, src: Reg) {
        self.emit_u8(0x66);
        self.emit_rex(false, src.hi(), 0, base.hi(), false);
        self.emit_u8(0x89);
        self.emit_modrm_disp(src.low3(), base, disp);
    }

    /// `*(u32*)(base + disp) = imm32`
    pub fn mov32_mi(&mut self, base: Reg, disp: i32, imm: u32) {
        self.emit_rex(false, 0, 0, base.hi(), false);
        self.emit_u8(0xC7);
        self.emit_modrm_disp(0, base, disp);
        self.emit_u32(imm);
    }

    /// `*(u64*)(base + disp) = sign_ext(imm32)`
    pub fn mov64_mi32(&mut self, base: Reg, disp: i32, imm: i32) {
        self.emit_rex(true, 0, 0, base.hi(), false);
        self.emit_u8(0xC7);
        self.emit_modrm_disp(0, base, disp);
        self.emit_i32(imm);
    }

    /// `dst = *(u64*)(base + index)`
    pub fn mov_rm_idx(&mut self, dst: Reg, base: Reg, index: Reg) {
        self.emit_rex(true, dst.hi(), index.hi(), base.hi(), false);
        self.emit_u8(0x8B);
        self.emit_modrm_sib(dst.low3(), base, index, 0, 0);
    }

    /// `*(u64*)(base + index) = src`
    pub fn mov_mr_idx(&mut self, base: Reg, index: Reg, src: Reg) {
        self.emit_rex(true, src.hi(), index.hi(), base.hi(), false);
        self.emit_u8(0x89);
        self.emit_modrm_sib(src.low3(), base, index, 0, 0);
    }

    /// `dst = *(u32*)(base + index)` (zero-extended)
    pub fn mov32_rm_idx(&mut self, dst: Reg, base: Reg, index: Reg) {
        self.emit_rex(false, dst.hi(), index.hi(), base.hi(), false);
        self.emit_u8(0x8B);
        self.emit_modrm_sib(dst.low3(), base, index, 0, 0);
    }

    /// `*(u32*)(base + index) = src as u32`
    pub fn mov32_mr_idx(&mut self, base: Reg, index: Reg, src: Reg) {
        self.emit_rex(false, src.hi(), index.hi(), base.hi(), false);
        self.emit_u8(0x89);
        self.emit_modrm_sib(src.low3(), base, index, 0, 0);
    }

    /// `dst = *(u16*)(base + index)` (zero-extended)
    pub fn movzx16_rm_idx(&mut self, dst: Reg, base: Reg, index: Reg) {
        self.emit_rex(false, dst.hi(), index.hi(), base.hi(), false);
        self.emit_u8(0x0F);
        self.emit_u8(0xB7);
        self.emit_modrm_sib(dst.low3(), base, index, 0, 0);
    }

    /// `*(u16*)(base + index) = src as u16`
    pub fn mov16_mr_idx(&mut self, base: Reg, index: Reg, src: Reg) {
        self.emit_u8(0x66);
        self.emit_rex(false, src.hi(), index.hi(), base.hi(), false);
        self.emit_u8(0x89);
        self.emit_modrm_sib(src.low3(), base, index, 0, 0);
    }

    /// `dst = *(u8*)(base + index)` (zero-extended)
    pub fn movzx8_rm_idx(&mut self, dst: Reg, base: Reg, index: Reg) {
        self.emit_rex(false, dst.hi(), index.hi(), base.hi(), false);
        self.emit_u8(0x0F);
        self.emit_u8(0xB6);
        self.emit_modrm_sib(dst.low3(), base, index, 0, 0);
    }

    /// `*(u8*)(base + index) = src as u8`
    pub fn mov8_mr_idx(&mut self, base: Reg, index: Reg, src: Reg) {
        let force_rex = src.code() >= 4;
        self.emit_rex(false, src.hi(), index.hi(), base.hi(), force_rex);
        self.emit_u8(0x88);
        self.emit_modrm_sib(src.low3(), base, index, 0, 0);
    }

    pub fn movsx8_rm_idx(&mut self, dst: Reg, base: Reg, index: Reg) {
        self.emit_rex(true, dst.hi(), index.hi(), base.hi(), false);
        self.emit_u8(0x0F);
        self.emit_u8(0xBE);
        self.emit_modrm_sib(dst.low3(), base, index, 0, 0);
    }

    pub fn movsx16_rm_idx(&mut self, dst: Reg, base: Reg, index: Reg) {
        self.emit_rex(true, dst.hi(), index.hi(), base.hi(), false);
        self.emit_u8(0x0F);
        self.emit_u8(0xBF);
        self.emit_modrm_sib(dst.low3(), base, index, 0, 0);
    }

    pub fn movsx32_rm_idx(&mut self, dst: Reg, base: Reg, index: Reg) {
        self.emit_rex(true, dst.hi(), index.hi(), base.hi(), false);
        self.emit_u8(0x63);
        self.emit_modrm_sib(dst.low3(), base, index, 0, 0);
    }

    pub fn movzx8_rr(&mut self, dst: Reg, src: Reg) {
        let force_rex = src.code() >= 4;
        self.emit_rex(false, dst.hi(), 0, src.hi(), force_rex);
        self.emit_u8(0x0F);
        self.emit_u8(0xB6);
        self.emit_modrm_rr(dst.low3(), src);
    }

    pub fn movzx16_rr(&mut self, dst: Reg, src: Reg) {
        self.emit_rex(false, dst.hi(), 0, src.hi(), false);
        self.emit_u8(0x0F);
        self.emit_u8(0xB7);
        self.emit_modrm_rr(dst.low3(), src);
    }

    pub fn movsx8_rr(&mut self, dst: Reg, src: Reg) {
        self.emit_rex(true, dst.hi(), 0, src.hi(), false);
        self.emit_u8(0x0F);
        self.emit_u8(0xBE);
        self.emit_modrm_rr(dst.low3(), src);
    }

    pub fn movsx16_rr(&mut self, dst: Reg, src: Reg) {
        self.emit_rex(true, dst.hi(), 0, src.hi(), false);
        self.emit_u8(0x0F);
        self.emit_u8(0xBF);
        self.emit_modrm_rr(dst.low3(), src);
    }

    pub fn movsx32_rr(&mut self, dst: Reg, src: Reg) {
        self.emit_rex(true, dst.hi(), 0, src.hi(), false);
        self.emit_u8(0x63);
        self.emit_modrm_rr(dst.low3(), src);
    }

    pub fn lea_disp(&mut self, dst: Reg, base: Reg, disp: i32) {
        self.emit_rex(true, dst.hi(), 0, base.hi(), false);
        self.emit_u8(0x8D);
        self.emit_modrm_disp(dst.low3(), base, disp);
    }

    pub fn lea32_disp(&mut self, dst: Reg, base: Reg, disp: i32) {
        self.emit_rex(false, dst.hi(), 0, base.hi(), false);
        self.emit_u8(0x8D);
        self.emit_modrm_disp(dst.low3(), base, disp);
    }

    // ===== ALU =====

    fn alu_rr(&mut self, op: u8, w: bool, dst: Reg, src: Reg) {
        self.emit_rex(w, src.hi(), 0, dst.hi(), false);
        self.emit_u8(op);
        self.emit_modrm_rr(src.low3(), dst);
    }

    fn alu_ri(&mut self, ext: u8, w: bool, dst: Reg, imm: i32) {
        self.emit_rex(w, 0, 0, dst.hi(), false);
        if (-128..=127).contains(&imm) {
            self.emit_u8(0x83);
            self.emit_modrm_rr(ext, dst);
            self.emit_u8(imm as i8 as u8);
        } else {
            self.emit_u8(0x81);
            self.emit_modrm_rr(ext, dst);
            self.emit_i32(imm);
        }
    }

    pub fn add_rr(&mut self, dst: Reg, src: Reg) {
        self.alu_rr(0x01, true, dst, src);
    }
    pub fn add32_rr(&mut self, dst: Reg, src: Reg) {
        self.alu_rr(0x01, false, dst, src);
    }
    pub fn add_ri32(&mut self, dst: Reg, imm: i32) {
        self.alu_ri(0, true, dst, imm);
    }
    pub fn add32_ri32(&mut self, dst: Reg, imm: i32) {
        self.alu_ri(0, false, dst, imm);
    }
    /// `*(u64*)(base + disp) += imm`
    pub fn add64_mi32(&mut self, base: Reg, disp: i32, imm: i32) {
        self.emit_rex(true, 0, 0, base.hi(), false);
        if (-128..=127).contains(&imm) {
            self.emit_u8(0x83);
            self.emit_modrm_disp(0, base, disp);
            self.emit_u8(imm as i8 as u8);
        } else {
            self.emit_u8(0x81);
            self.emit_modrm_disp(0, base, disp);
            self.emit_i32(imm);
        }
    }

    pub fn sub_rr(&mut self, dst: Reg, src: Reg) {
        self.alu_rr(0x29, true, dst, src);
    }
    pub fn sub32_rr(&mut self, dst: Reg, src: Reg) {
        self.alu_rr(0x29, false, dst, src);
    }
    pub fn sub_ri32(&mut self, dst: Reg, imm: i32) {
        self.alu_ri(5, true, dst, imm);
    }
    pub fn sub32_ri32(&mut self, dst: Reg, imm: i32) {
        self.alu_ri(5, false, dst, imm);
    }

    pub fn and_rr(&mut self, dst: Reg, src: Reg) {
        self.alu_rr(0x21, true, dst, src);
    }
    pub fn and32_rr(&mut self, dst: Reg, src: Reg) {
        self.alu_rr(0x21, false, dst, src);
    }
    pub fn and_ri32(&mut self, dst: Reg, imm: i32) {
        self.alu_ri(4, true, dst, imm);
    }
    pub fn and32_ri32(&mut self, dst: Reg, imm: i32) {
        self.alu_ri(4, false, dst, imm);
    }

    pub fn or_rr(&mut self, dst: Reg, src: Reg) {
        self.alu_rr(0x09, true, dst, src);
    }
    pub fn or32_rr(&mut self, dst: Reg, src: Reg) {
        self.alu_rr(0x09, false, dst, src);
    }
    pub fn or_ri32(&mut self, dst: Reg, imm: i32) {
        self.alu_ri(1, true, dst, imm);
    }
    pub fn or32_ri32(&mut self, dst: Reg, imm: i32) {
        self.alu_ri(1, false, dst, imm);
    }

    pub fn xor_rr(&mut self, dst: Reg, src: Reg) {
        self.alu_rr(0x31, true, dst, src);
    }
    pub fn xor32_rr(&mut self, dst: Reg, src: Reg) {
        self.alu_rr(0x31, false, dst, src);
    }
    pub fn xor_ri32(&mut self, dst: Reg, imm: i32) {
        self.alu_ri(6, true, dst, imm);
    }
    pub fn xor32_ri32(&mut self, dst: Reg, imm: i32) {
        self.alu_ri(6, false, dst, imm);
    }

    pub fn cmp_rr(&mut self, lhs: Reg, rhs: Reg) {
        self.alu_rr(0x39, true, lhs, rhs);
    }
    pub fn cmp32_rr(&mut self, lhs: Reg, rhs: Reg) {
        self.alu_rr(0x39, false, lhs, rhs);
    }
    pub fn cmp_ri32(&mut self, lhs: Reg, imm: i32) {
        self.alu_ri(7, true, lhs, imm);
    }
    pub fn cmp32_ri32(&mut self, lhs: Reg, imm: i32) {
        self.alu_ri(7, false, lhs, imm);
    }
    /// `cmp lhs, *(u64*)(base + disp)`
    pub fn cmp_rm(&mut self, lhs: Reg, base: Reg, disp: i32) {
        self.emit_rex(true, lhs.hi(), 0, base.hi(), false);
        self.emit_u8(0x3B);
        self.emit_modrm_disp(lhs.low3(), base, disp);
    }

    pub fn test_rr(&mut self, lhs: Reg, rhs: Reg) {
        self.alu_rr(0x85, true, lhs, rhs);
    }
    pub fn test32_rr(&mut self, lhs: Reg, rhs: Reg) {
        self.alu_rr(0x85, false, lhs, rhs);
    }
    pub fn test_ri32(&mut self, lhs: Reg, imm: u32) {
        self.emit_rex(true, 0, 0, lhs.hi(), false);
        self.emit_u8(0xF7);
        self.emit_modrm_rr(0, lhs);
        self.emit_u32(imm);
    }
    pub fn test32_ri32(&mut self, lhs: Reg, imm: u32) {
        self.emit_rex(false, 0, 0, lhs.hi(), false);
        self.emit_u8(0xF7);
        self.emit_modrm_rr(0, lhs);
        self.emit_u32(imm);
    }
    /// `test dword ptr [base + disp], imm32`
    pub fn test32_mi32(&mut self, base: Reg, disp: i32, imm: u32) {
        self.emit_rex(false, 0, 0, base.hi(), false);
        self.emit_u8(0xF7);
        self.emit_modrm_disp(0, base, disp);
        self.emit_u32(imm);
    }

    pub fn not_r(&mut self, dst: Reg) {
        self.emit_rex(true, 0, 0, dst.hi(), false);
        self.emit_u8(0xF7);
        self.emit_modrm_rr(2, dst);
    }
    pub fn not32_r(&mut self, dst: Reg) {
        self.emit_rex(false, 0, 0, dst.hi(), false);
        self.emit_u8(0xF7);
        self.emit_modrm_rr(2, dst);
    }
    pub fn neg_r(&mut self, dst: Reg) {
        self.emit_rex(true, 0, 0, dst.hi(), false);
        self.emit_u8(0xF7);
        self.emit_modrm_rr(3, dst);
    }
    pub fn neg32_r(&mut self, dst: Reg) {
        self.emit_rex(false, 0, 0, dst.hi(), false);
        self.emit_u8(0xF7);
        self.emit_modrm_rr(3, dst);
    }

    // ===== Shifts & Rotates =====

    fn shift_ri(&mut self, ext: u8, w: bool, dst: Reg, imm: u8) {
        if imm == 0 {
            return;
        }
        self.emit_rex(w, 0, 0, dst.hi(), false);
        self.emit_u8(0xC1);
        self.emit_modrm_rr(ext, dst);
        self.emit_u8(imm);
    }

    fn shift_cl(&mut self, ext: u8, w: bool, dst: Reg) {
        self.emit_rex(w, 0, 0, dst.hi(), false);
        self.emit_u8(0xD3);
        self.emit_modrm_rr(ext, dst);
    }

    pub fn shl_ri(&mut self, dst: Reg, imm: u8) {
        self.shift_ri(4, true, dst, imm);
    }
    pub fn shr_ri(&mut self, dst: Reg, imm: u8) {
        self.shift_ri(5, true, dst, imm);
    }
    pub fn sar_ri(&mut self, dst: Reg, imm: u8) {
        self.shift_ri(7, true, dst, imm);
    }
    pub fn ror_ri(&mut self, dst: Reg, imm: u8) {
        self.shift_ri(1, true, dst, imm);
    }

    pub fn shl32_ri(&mut self, dst: Reg, imm: u8) {
        self.shift_ri(4, false, dst, imm);
    }
    pub fn shr32_ri(&mut self, dst: Reg, imm: u8) {
        self.shift_ri(5, false, dst, imm);
    }
    pub fn sar32_ri(&mut self, dst: Reg, imm: u8) {
        self.shift_ri(7, false, dst, imm);
    }
    pub fn ror32_ri(&mut self, dst: Reg, imm: u8) {
        self.shift_ri(1, false, dst, imm);
    }

    pub fn shl_cl(&mut self, dst: Reg) {
        self.shift_cl(4, true, dst);
    }
    pub fn shr_cl(&mut self, dst: Reg) {
        self.shift_cl(5, true, dst);
    }
    pub fn sar_cl(&mut self, dst: Reg) {
        self.shift_cl(7, true, dst);
    }
    pub fn ror_cl(&mut self, dst: Reg) {
        self.shift_cl(1, true, dst);
    }

    pub fn shl32_cl(&mut self, dst: Reg) {
        self.shift_cl(4, false, dst);
    }
    pub fn shr32_cl(&mut self, dst: Reg) {
        self.shift_cl(5, false, dst);
    }
    pub fn sar32_cl(&mut self, dst: Reg) {
        self.shift_cl(7, false, dst);
    }
    pub fn ror32_cl(&mut self, dst: Reg) {
        self.shift_cl(1, false, dst);
    }

    // ===== Multiply / Divide / Bit Ops =====

    pub fn imul32_rr(&mut self, dst: Reg, src: Reg) {
        self.emit_rex(false, dst.hi(), 0, src.hi(), false);
        self.emit_u8(0x0F);
        self.emit_u8(0xAF);
        self.emit_modrm_rr(dst.low3(), src);
    }

    pub fn imul_rr(&mut self, dst: Reg, src: Reg) {
        self.emit_rex(true, dst.hi(), 0, src.hi(), false);
        self.emit_u8(0x0F);
        self.emit_u8(0xAF);
        self.emit_modrm_rr(dst.low3(), src);
    }

    /// `RDX:RAX = unsigned RAX * src`
    pub fn mul_r(&mut self, src: Reg) {
        self.emit_rex(true, 0, 0, src.hi(), false);
        self.emit_u8(0xF7);
        self.emit_modrm_rr(4, src);
    }

    /// `RDX:RAX = signed RAX * src`
    pub fn imul_r(&mut self, src: Reg) {
        self.emit_rex(true, 0, 0, src.hi(), false);
        self.emit_u8(0xF7);
        self.emit_modrm_rr(5, src);
    }

    pub fn cqo(&mut self) {
        self.emit_u16(0x9948);
    }

    pub fn div_r(&mut self, divisor: Reg) {
        self.emit_rex(true, 0, 0, divisor.hi(), false);
        self.emit_u8(0xF7);
        self.emit_modrm_rr(6, divisor);
    }

    pub fn idiv_r(&mut self, divisor: Reg) {
        self.emit_rex(true, 0, 0, divisor.hi(), false);
        self.emit_u8(0xF7);
        self.emit_modrm_rr(7, divisor);
    }

    pub fn bswap64(&mut self, dst: Reg) {
        self.emit_rex(true, 0, 0, dst.hi(), false);
        self.emit_u8(0x0F);
        self.emit_u8(0xC8 + dst.low3());
    }

    pub fn bswap32(&mut self, dst: Reg) {
        self.emit_rex(false, 0, 0, dst.hi(), false);
        self.emit_u8(0x0F);
        self.emit_u8(0xC8 + dst.low3());
    }

    pub fn bsr64(&mut self, dst: Reg, src: Reg) {
        self.emit_rex(true, dst.hi(), 0, src.hi(), false);
        self.emit_u8(0x0F);
        self.emit_u8(0xBD);
        self.emit_modrm_rr(dst.low3(), src);
    }

    pub fn bsr32(&mut self, dst: Reg, src: Reg) {
        self.emit_rex(false, dst.hi(), 0, src.hi(), false);
        self.emit_u8(0x0F);
        self.emit_u8(0xBD);
        self.emit_modrm_rr(dst.low3(), src);
    }

    // ===== Conditional Ops =====

    /// Write 0 or 1 into the low 8 bits of `dst` (caller should zero `dst` first if needed).
    pub fn setcc(&mut self, cond: Cond, dst: Reg) {
        let force_rex = dst.code() >= 4;
        self.emit_rex(false, 0, 0, dst.hi(), force_rex);
        self.emit_u8(0x0F);
        self.emit_u8(0x90 | cond as u8);
        self.emit_modrm_rr(0, dst);
    }

    pub fn cmovcc(&mut self, cond: Cond, dst: Reg, src: Reg) {
        self.emit_rex(true, dst.hi(), 0, src.hi(), false);
        self.emit_u8(0x0F);
        self.emit_u8(0x40 | cond as u8);
        self.emit_modrm_rr(dst.low3(), src);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encodes_core_register_and_memory_forms() {
        let mut a = Assembler::with_capacity(64);
        a.mov_rr(Reg::Rax, Reg::Rbx);
        a.mov_rm(Reg::R8, Reg::R12, 0);
        a.mov_rm(Reg::R9, Reg::R13, 0);
        a.mov_rm_idx(Reg::Rax, Reg::Rdi, Reg::Rdx);
        a.setcc(Cond::E, Reg::Rsi);
        a.ret();
        let bytes = a.finish();

        // mov rax, rbx -> 48 89 D8
        assert_eq!(&bytes[0..3], &[0x48, 0x89, 0xD8]);
        // mov r8, [r12] -> 4D 8B 04 24
        assert_eq!(&bytes[3..7], &[0x4D, 0x8B, 0x04, 0x24]);
        // mov r9, [r13 + 0] -> 4D 8B 4D 00
        assert_eq!(&bytes[7..11], &[0x4D, 0x8B, 0x4D, 0x00]);
        // mov rax, [rdi + rdx] -> 48 8B 04 17
        assert_eq!(&bytes[11..15], &[0x48, 0x8B, 0x04, 0x17]);
        // sete sil -> 40 0F 94 C6
        assert_eq!(&bytes[15..19], &[0x40, 0x0F, 0x94, 0xC6]);
        // ret -> C3
        assert_eq!(bytes[19], 0xC3);
    }

    #[test]
    fn patches_forward_and_backward_labels() {
        let mut a = Assembler::with_capacity(32);
        let top = a.new_label();
        let done = a.new_label();
        a.bind(top);
        a.jcc(Cond::E, done);
        a.jmp(top);
        a.bind(done);
        a.ret();
        let bytes = a.finish();

        // je +5 (skips 5-byte jmp)
        assert_eq!(&bytes[0..2], &[0x0F, 0x84]);
        assert_eq!(i32::from_le_bytes(bytes[2..6].try_into().unwrap()), 5);
        // jmp -11 (back to offset 0 from offset 11)
        assert_eq!(bytes[6], 0xE9);
        assert_eq!(i32::from_le_bytes(bytes[7..11].try_into().unwrap()), -11);
    }
}
