/// Decoded AArch64 (A64) instruction variants.
///
/// Phase 1: Minimal set for basic ARM64 programs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum A64NarrowOp {
    /// Keep the low half of each source element (XTN/SHRN/RSHRN).
    Truncate,
    /// Saturate a signed source into a signed destination.
    SaturateSigned,
    /// Saturate an unsigned source into an unsigned destination.
    SaturateUnsigned,
    /// Saturate a signed source into an unsigned destination.
    SaturateSignedToUnsigned,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum A64NarrowMode {
    /// Narrow without shifting (XTN family).
    Move,
    /// Shift each source element right before narrowing.
    ShiftRight { amount: u8, rounding: bool },
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum A64Inst {
    // Wide immediate moves
    Movz {
        rd: u8,
        imm16: u16,
        shift: u8,
    },
    Movk {
        rd: u8,
        imm16: u16,
        shift: u8,
        is_64: bool,
    },
    Movn {
        rd: u8,
        imm16: u16,
        shift: u8,
        is_64: bool,
    },

    // Arithmetic (immediate)
    AddImm {
        rd: u8,
        rn: u8,
        imm12: u16,
        shift: bool,
        is_64: bool,
    },
    SubImm {
        rd: u8,
        rn: u8,
        imm12: u16,
        shift: bool,
        is_64: bool,
    },
    AddsImm {
        rd: u8,
        rn: u8,
        imm12: u16,
        shift: bool,
        is_64: bool,
    },
    SubsImm {
        rd: u8,
        rn: u8,
        imm12: u16,
        shift: bool,
        is_64: bool,
    },

    // Arithmetic (register)
    AddReg {
        rd: u8,
        rn: u8,
        rm: u8,
        shift: u8,
        amount: u8,
        is_64: bool,
    },
    SubReg {
        rd: u8,
        rn: u8,
        rm: u8,
        shift: u8,
        amount: u8,
        is_64: bool,
    },
    AddsReg {
        rd: u8,
        rn: u8,
        rm: u8,
        shift: u8,
        amount: u8,
        is_64: bool,
    },
    SubsReg {
        rd: u8,
        rn: u8,
        rm: u8,
        shift: u8,
        amount: u8,
        is_64: bool,
    },
    // Arithmetic (extended register)
    AddExt {
        rd: u8,
        rn: u8,
        rm: u8,
        extend: u8,
        amount: u8,
        is_64: bool,
    },
    SubExt {
        rd: u8,
        rn: u8,
        rm: u8,
        extend: u8,
        amount: u8,
        is_64: bool,
    },
    AddsExt {
        rd: u8,
        rn: u8,
        rm: u8,
        extend: u8,
        amount: u8,
        is_64: bool,
    },
    SubsExt {
        rd: u8,
        rn: u8,
        rm: u8,
        extend: u8,
        amount: u8,
        is_64: bool,
    },

    // Logical (immediate)
    AndImm {
        rd: u8,
        rn: u8,
        immr: u8,
        imms: u8,
        n: bool,
        is_64: bool,
    },
    OrrImm {
        rd: u8,
        rn: u8,
        immr: u8,
        imms: u8,
        n: bool,
        is_64: bool,
    },
    EorImm {
        rd: u8,
        rn: u8,
        immr: u8,
        imms: u8,
        n: bool,
        is_64: bool,
    },
    AndsImm {
        rd: u8,
        rn: u8,
        immr: u8,
        imms: u8,
        n: bool,
        is_64: bool,
    },

    // Logical (register)
    LogicalReg {
        op: crate::ir::LogicalOp,
        width: crate::ir::Width,
        rd: u8,
        rn: u8,
        rm: u8,
        shift: u8,
        amount: u8,
    },

    // Shift (register)
    Lslv {
        rd: u8,
        rn: u8,
        rm: u8,
        is_64: bool,
    },
    Lsrv {
        rd: u8,
        rn: u8,
        rm: u8,
        is_64: bool,
    },
    Asrv {
        rd: u8,
        rn: u8,
        rm: u8,
        is_64: bool,
    },
    Rorv {
        rd: u8,
        rn: u8,
        rm: u8,
        is_64: bool,
    },

    // CRC32
    /// sz: 0=byte, 1=halfword, 2=word, 3=doubleword; c: 0=CRC32, 1=CRC32C
    Crc32 {
        rd: u8,
        rn: u8,
        rm: u8,
        sz: u8,
        c: bool,
    },

    // Data processing (1 source)
    Rbit {
        rd: u8,
        rn: u8,
        sf: bool,
    },
    Rev16 {
        rd: u8,
        rn: u8,
        sf: bool,
    },
    Rev32 {
        rd: u8,
        rn: u8,
        sf: bool,
    },
    Rev64 {
        rd: u8,
        rn: u8,
    },
    Clz {
        rd: u8,
        rn: u8,
        sf: bool,
    },
    Cls {
        rd: u8,
        rn: u8,
        sf: bool,
    },

    Integer {
        op: crate::ir::IntegerOp,
        rd: u8,
        rn: u8,
        rm: u8,
    },
    Smulh {
        rd: u8,
        rn: u8,
        rm: u8,
    },
    Umulh {
        rd: u8,
        rn: u8,
        rm: u8,
    },

    // Divide
    Sdiv {
        rd: u8,
        rn: u8,
        rm: u8,
        is_64: bool,
    },
    Udiv {
        rd: u8,
        rn: u8,
        rm: u8,
        is_64: bool,
    },

    // Conditional select
    Csel {
        rd: u8,
        rn: u8,
        rm: u8,
        cond: u8,
        is_64: bool,
    },
    Csinc {
        rd: u8,
        rn: u8,
        rm: u8,
        cond: u8,
        is_64: bool,
    },
    Csinv {
        rd: u8,
        rn: u8,
        rm: u8,
        cond: u8,
        is_64: bool,
    },
    Csneg {
        rd: u8,
        rn: u8,
        rm: u8,
        cond: u8,
        is_64: bool,
    },

    // Bitfield
    Sbfm {
        rd: u8,
        rn: u8,
        immr: u8,
        imms: u8,
        is_64: bool,
    },
    Bfm {
        rd: u8,
        rn: u8,
        immr: u8,
        imms: u8,
        is_64: bool,
    },
    Ubfm {
        rd: u8,
        rn: u8,
        immr: u8,
        imms: u8,
        is_64: bool,
    },

    // Load/Store (register offset)
    LdrReg {
        rt: u8,
        rn: u8,
        rm: u8,
        extend: u8,
        amount: u8,
        size: u8,
    },
    StrReg {
        rt: u8,
        rn: u8,
        rm: u8,
        extend: u8,
        amount: u8,
        size: u8,
    },
    LdrsbReg {
        rt: u8,
        rn: u8,
        rm: u8,
        extend: u8,
        amount: u8,
        is_64: bool,
    },
    LdrshReg {
        rt: u8,
        rn: u8,
        rm: u8,
        extend: u8,
        amount: u8,
        is_64: bool,
    },
    LdrswReg {
        rt: u8,
        rn: u8,
        rm: u8,
        extend: u8,
        amount: u8,
    },

    // Immediate scalar and paired integer loads/stores
    Transfer(crate::ir::transfer::Transfer),

    // Floating-point load/store pair
    LdpFp {
        rt: u8,
        rt2: u8,
        rn: u8,
        simm7: i16,
        size: u8,
    },
    StpFp {
        rt: u8,
        rt2: u8,
        rn: u8,
        simm7: i16,
        size: u8,
    },
    LdpFpPost {
        rt: u8,
        rt2: u8,
        rn: u8,
        simm7: i16,
        size: u8,
    },
    StpFpPost {
        rt: u8,
        rt2: u8,
        rn: u8,
        simm7: i16,
        size: u8,
    },
    LdpFpPre {
        rt: u8,
        rt2: u8,
        rn: u8,
        simm7: i16,
        size: u8,
    },
    StpFpPre {
        rt: u8,
        rt2: u8,
        rn: u8,
        simm7: i16,
        size: u8,
    },

    // Floating-point load/store (unsigned immediate)
    LdrFpImm {
        rt: u8,
        rn: u8,
        imm12: u16,
        size: u8,
    },
    StrFpImm {
        rt: u8,
        rn: u8,
        imm12: u16,
        size: u8,
    },

    // Floating-point load/store (register offset)
    LdrFpReg {
        rt: u8,
        rn: u8,
        rm: u8,
        extend: u8,
        amount: u8,
        size: u8,
    },
    StrFpReg {
        rt: u8,
        rn: u8,
        rm: u8,
        extend: u8,
        amount: u8,
        size: u8,
    },

    // Floating-point load/store (pre-index / post-index)
    LdrFpPre {
        rt: u8,
        rn: u8,
        simm9: i16,
        size: u8,
    },
    StrFpPre {
        rt: u8,
        rn: u8,
        simm9: i16,
        size: u8,
    },
    LdrFpPost {
        rt: u8,
        rn: u8,
        simm9: i16,
        size: u8,
    },
    StrFpPost {
        rt: u8,
        rn: u8,
        simm9: i16,
        size: u8,
    },
    LdrFpUnscaled {
        rt: u8,
        rn: u8,
        simm9: i16,
        size: u8,
    },
    StrFpUnscaled {
        rt: u8,
        rn: u8,
        simm9: i16,
        size: u8,
    },

    // Load register literal
    LdrLit {
        rt: u8,
        imm19: i32,
        size: u8,
    },
    LdrswLit {
        rt: u8,
        imm19: i32,
    },
    LdrFpLit {
        rt: u8,
        imm19: i32,
        size: u8,
    },

    // Advanced SIMD load/store multiple structures (LD1..LD4 / ST1..ST4)
    SimdLdStMulti {
        rt: u8,
        rn: u8,
        rm: Option<u8>,
        load: bool,
        q: u8,
        size: u8,
        regs: u8,
        structs: u8,
    },

    // Add/Subtract with carry (ADC/ADCS/SBC/SBCS)
    Adc {
        rd: u8,
        rn: u8,
        rm: u8,
        is_64: bool,
        sub: bool,
        set_flags: bool,
    },

    // Exclusive load/store
    Ldxr {
        rt: u8,
        rn: u8,
        size: u8,
    },
    Stxr {
        rs: u8,
        rt: u8,
        rn: u8,
        size: u8,
    },
    Ldaxr {
        rt: u8,
        rn: u8,
        size: u8,
    },
    Stlxr {
        rs: u8,
        rt: u8,
        rn: u8,
        size: u8,
    },
    Ldar {
        rt: u8,
        rn: u8,
        size: u8,
    },
    Stlr {
        rt: u8,
        rn: u8,
        size: u8,
    },

    // Atomic operations (ARMv8.1 LSE)
    /// op: 0=CAS, 1=LDADD, 2=LDCLR, 3=LDSET, 4=LDEOR, 5=SWP
    /// aq: acquire, rl: release
    AtomicOp {
        op: u8,
        rs: u8,
        rt: u8,
        rn: u8,
        size: u8,
        aq: bool,
        rl: bool,
    },

    // Address generation
    Adr {
        rd: u8,
        imm21: i32,
    },
    Adrp {
        rd: u8,
        imm21: i32,
    },

    // PC-relative address calculation (alias)
    /// ADD Xd, Xn, #imm where Xn is SP
    AddImmSP {
        rd: u8,
        rn: u8,
        imm12: u16,
        shift: bool,
    },

    // Branches
    B {
        imm26: i32,
    },
    Bl {
        imm26: i32,
    },
    Br {
        rn: u8,
    },
    Blr {
        rn: u8,
    },
    Ret {
        rn: u8,
    },
    Bcond {
        cond: u8,
        imm19: i32,
    },
    Cbz {
        rt: u8,
        imm19: i32,
        is_64: bool,
    },
    Cbnz {
        rt: u8,
        imm19: i32,
        is_64: bool,
    },
    Tbz {
        rt: u8,
        b40: u8,
        imm14: i16,
    },
    Tbnz {
        rt: u8,
        b40: u8,
        imm14: i16,
    },

    // System
    Svc {
        imm16: u16,
    },
    Brk {
        imm16: u16,
    },
    Nop,
    Mrs {
        rt: u8,
        o0: u8,
        op1: u8,
        crn: u8,
        crm: u8,
        op2: u8,
    },
    Msr {
        rt: u8,
        o0: u8,
        op1: u8,
        crn: u8,
        crm: u8,
        op2: u8,
    },
    Dmb {
        option: u8,
    },
    Dsb {
        option: u8,
    },
    Isb,

    // Conditional compare
    CcmnImm {
        rn: u8,
        imm5: u8,
        nzcv: u8,
        cond: u8,
        sf: bool,
    },
    CcmpImm {
        rn: u8,
        imm5: u8,
        nzcv: u8,
        cond: u8,
        sf: bool,
    },
    CcmnReg {
        rn: u8,
        rm: u8,
        nzcv: u8,
        cond: u8,
        sf: bool,
    },
    CcmpReg {
        rn: u8,
        rm: u8,
        nzcv: u8,
        cond: u8,
        sf: bool,
    },

    // Hint instructions
    Hint {
        imm: u8,
    },
    Yield,
    Wfe,
    Wfi,
    Sev,
    Clrex {
        crm: u8,
    },

    // Floating-point
    FmovImm {
        rd: u8,
        imm8: u8,
        is_64: bool,
    },
    FmovReg {
        rd: u8,
        rn: u8,
        is_64: bool,
    },
    FmovFromGp {
        rd: u8,
        rn: u8,
        is_64: bool,
    },
    FmovToGp {
        rd: u8,
        rn: u8,
        is_64: bool,
    },
    Fadd {
        rd: u8,
        rn: u8,
        rm: u8,
        is_64: bool,
    },
    Fsub {
        rd: u8,
        rn: u8,
        rm: u8,
        is_64: bool,
    },
    Fmul {
        rd: u8,
        rn: u8,
        rm: u8,
        is_64: bool,
    },
    Fdiv {
        rd: u8,
        rn: u8,
        rm: u8,
        is_64: bool,
    },
    Fnmul {
        rd: u8,
        rn: u8,
        rm: u8,
        is_64: bool,
    },
    Fmax {
        rd: u8,
        rn: u8,
        rm: u8,
        is_64: bool,
    },
    Fmin {
        rd: u8,
        rn: u8,
        rm: u8,
        is_64: bool,
    },
    Fcmp {
        rn: u8,
        rm: u8,
        is_64: bool,
    },
    Fcmpe {
        rn: u8,
        rm: u8,
        is_64: bool,
    },
    FcmpImm {
        rn: u8,
        is_64: bool,
        signaling: bool,
    },
    Fcsel {
        rd: u8,
        rn: u8,
        rm: u8,
        cond: u8,
        is_64: bool,
    },
    Scvtf {
        rd: u8,
        rn: u8,
        int_width: crate::ir::Width,
        fp_is_64: bool,
    },
    Ucvtf {
        rd: u8,
        rn: u8,
        int_width: crate::ir::Width,
        fp_is_64: bool,
    },
    Fcvtns {
        rd: u8,
        rn: u8,
        int_width: crate::ir::Width,
        fp_is_64: bool,
    },
    Fcvtnu {
        rd: u8,
        rn: u8,
        int_width: crate::ir::Width,
        fp_is_64: bool,
    },
    Fcvtps {
        rd: u8,
        rn: u8,
        int_width: crate::ir::Width,
        fp_is_64: bool,
    },
    Fcvtpu {
        rd: u8,
        rn: u8,
        int_width: crate::ir::Width,
        fp_is_64: bool,
    },
    Fcvtms {
        rd: u8,
        rn: u8,
        int_width: crate::ir::Width,
        fp_is_64: bool,
    },
    Fcvtmu {
        rd: u8,
        rn: u8,
        int_width: crate::ir::Width,
        fp_is_64: bool,
    },
    Fcvtzs {
        rd: u8,
        rn: u8,
        int_width: crate::ir::Width,
        fp_is_64: bool,
    },
    Fcvtzu {
        rd: u8,
        rn: u8,
        int_width: crate::ir::Width,
        fp_is_64: bool,
    },
    Fabs {
        rd: u8,
        rn: u8,
        is_64: bool,
    },
    Fneg {
        rd: u8,
        rn: u8,
        is_64: bool,
    },
    Fsqrt {
        rd: u8,
        rn: u8,
        is_64: bool,
    },
    Fmadd {
        rd: u8,
        rn: u8,
        rm: u8,
        ra: u8,
        is_64: bool,
    },
    Fmsub {
        rd: u8,
        rn: u8,
        rm: u8,
        ra: u8,
        is_64: bool,
    },
    Fnmadd {
        rd: u8,
        rn: u8,
        rm: u8,
        ra: u8,
        is_64: bool,
    },
    Fnmsub {
        rd: u8,
        rn: u8,
        rm: u8,
        ra: u8,
        is_64: bool,
    },
    Fmaxnm {
        rd: u8,
        rn: u8,
        rm: u8,
        is_64: bool,
    },
    Fminnm {
        rd: u8,
        rn: u8,
        rm: u8,
        is_64: bool,
    },
    Fccmp {
        rn: u8,
        rm: u8,
        nzcv: u8,
        cond: u8,
        is_64: bool,
    },
    Fccmpe {
        rn: u8,
        rm: u8,
        nzcv: u8,
        cond: u8,
        is_64: bool,
    },
    Fcvtas {
        rd: u8,
        rn: u8,
        int_width: crate::ir::Width,
        fp_is_64: bool,
    },
    Fcvtau {
        rd: u8,
        rn: u8,
        int_width: crate::ir::Width,
        fp_is_64: bool,
    },

    // Floating-point convert
    Fcvt {
        rd: u8,
        rn: u8,
        src_is_64: bool,
        dst_is_64: bool,
    },

    // Floating-point round to integer
    Frintn {
        rd: u8,
        rn: u8,
        is_64: bool,
    }, // round to nearest ties to even
    Frintp {
        rd: u8,
        rn: u8,
        is_64: bool,
    }, // round toward +inf (ceil)
    Frintm {
        rd: u8,
        rn: u8,
        is_64: bool,
    }, // round toward -inf (floor)
    Frintz {
        rd: u8,
        rn: u8,
        is_64: bool,
    }, // round toward zero (trunc)
    Frinta {
        rd: u8,
        rn: u8,
        is_64: bool,
    }, // round to nearest ties away
    Frintx {
        rd: u8,
        rn: u8,
        is_64: bool,
    }, // round using current mode, exact
    Frinti {
        rd: u8,
        rn: u8,
        is_64: bool,
    }, // round using current mode

    // Advanced SIMD (NEON) integer vector operations
    // Three-same: ADD/SUB/AND/ORR/EOR/BIC etc.
    // q: 0=64-bit, 1=128-bit; size: 00=8, 01=16, 10=32, 11=64 bit elements
    SimdAdd {
        rd: u8,
        rn: u8,
        rm: u8,
        q: u8,
        size: u8,
    },
    SimdSub {
        rd: u8,
        rn: u8,
        rm: u8,
        q: u8,
        size: u8,
    },
    SimdMul {
        rd: u8,
        rn: u8,
        rm: u8,
        q: u8,
        size: u8,
    },
    SimdAnd {
        rd: u8,
        rn: u8,
        rm: u8,
        q: u8,
    },
    SimdOrr {
        rd: u8,
        rn: u8,
        rm: u8,
        q: u8,
    },
    SimdOrn {
        rd: u8,
        rn: u8,
        rm: u8,
        q: u8,
    },
    SimdEor {
        rd: u8,
        rn: u8,
        rm: u8,
        q: u8,
    },
    SimdBic {
        rd: u8,
        rn: u8,
        rm: u8,
        q: u8,
    },
    SimdSmax {
        rd: u8,
        rn: u8,
        rm: u8,
        q: u8,
        size: u8,
    },
    SimdSmin {
        rd: u8,
        rn: u8,
        rm: u8,
        q: u8,
        size: u8,
    },
    SimdUmax {
        rd: u8,
        rn: u8,
        rm: u8,
        q: u8,
        size: u8,
    },
    SimdUmin {
        rd: u8,
        rn: u8,
        rm: u8,
        q: u8,
        size: u8,
    },
    SimdShl {
        rd: u8,
        rn: u8,
        rm: u8,
        q: u8,
        size: u8,
    },
    SimdSshl {
        rd: u8,
        rn: u8,
        rm: u8,
        q: u8,
        size: u8,
    },
    SimdUshl {
        rd: u8,
        rn: u8,
        rm: u8,
        q: u8,
        size: u8,
    },
    SimdBsl {
        rd: u8,
        rn: u8,
        rm: u8,
        q: u8,
    },
    SimdBit {
        rd: u8,
        rn: u8,
        rm: u8,
        q: u8,
    },
    SimdBif {
        rd: u8,
        rn: u8,
        rm: u8,
        q: u8,
    },
    SimdMla {
        rd: u8,
        rn: u8,
        rm: u8,
        q: u8,
        size: u8,
    },
    SimdMls {
        rd: u8,
        rn: u8,
        rm: u8,
        q: u8,
        size: u8,
    },
    SimdPmul {
        rd: u8,
        rn: u8,
        rm: u8,
        q: u8,
    },

    // Three-same FP vector ops
    SimdFadd {
        rd: u8,
        rn: u8,
        rm: u8,
        q: u8,
        size: u8,
    },
    SimdFsub {
        rd: u8,
        rn: u8,
        rm: u8,
        q: u8,
        size: u8,
    },
    SimdFmul {
        rd: u8,
        rn: u8,
        rm: u8,
        q: u8,
        size: u8,
    },
    SimdFdiv {
        rd: u8,
        rn: u8,
        rm: u8,
        q: u8,
        size: u8,
    },
    SimdFmax {
        rd: u8,
        rn: u8,
        rm: u8,
        q: u8,
        size: u8,
    },
    SimdFmin {
        rd: u8,
        rn: u8,
        rm: u8,
        q: u8,
        size: u8,
    },
    SimdFmla {
        rd: u8,
        rn: u8,
        rm: u8,
        q: u8,
        size: u8,
    },
    SimdFmls {
        rd: u8,
        rn: u8,
        rm: u8,
        q: u8,
        size: u8,
    },
    SimdFneg {
        rd: u8,
        rn: u8,
        q: u8,
        size: u8,
    },
    SimdFabs {
        rd: u8,
        rn: u8,
        q: u8,
        size: u8,
    },
    SimdFsqrt {
        rd: u8,
        rn: u8,
        q: u8,
        size: u8,
    },
    SimdFcmp {
        rd: u8,
        rn: u8,
        rm: u8,
        q: u8,
        size: u8,
        eq: bool,
    },
    SimdFcmgtZero {
        rd: u8,
        rn: u8,
        q: u8,
        size: u8,
    },
    SimdFcmgeZero {
        rd: u8,
        rn: u8,
        q: u8,
        size: u8,
    },
    SimdFcmeqZero {
        rd: u8,
        rn: u8,
        q: u8,
        size: u8,
    },
    SimdFcmleZero {
        rd: u8,
        rn: u8,
        q: u8,
        size: u8,
    },
    SimdFcmltZero {
        rd: u8,
        rn: u8,
        q: u8,
        size: u8,
    },
    SimdFrecpe {
        rd: u8,
        rn: u8,
        q: u8,
        size: u8,
    },
    SimdFrsqrte {
        rd: u8,
        rn: u8,
        q: u8,
        size: u8,
    },

    // FP three-same: FMAXNM, FMINNM, FABD (distinct from FMAX/FMIN/FSUB)
    SimdFmaxnm {
        rd: u8,
        rn: u8,
        rm: u8,
        q: u8,
        size: u8,
    },
    SimdFminnm {
        rd: u8,
        rn: u8,
        rm: u8,
        q: u8,
        size: u8,
    },
    SimdFabd {
        rd: u8,
        rn: u8,
        rm: u8,
        q: u8,
        size: u8,
    },

    // FP three-same comparisons (register form)
    SimdFcmgtReg {
        rd: u8,
        rn: u8,
        rm: u8,
        q: u8,
        size: u8,
    },
    SimdFcmgeReg {
        rd: u8,
        rn: u8,
        rm: u8,
        q: u8,
        size: u8,
    },
    SimdFcmeqReg {
        rd: u8,
        rn: u8,
        rm: u8,
        q: u8,
        size: u8,
    },
    SimdFcmleReg {
        rd: u8,
        rn: u8,
        rm: u8,
        q: u8,
        size: u8,
    },
    SimdFcmltReg {
        rd: u8,
        rn: u8,
        rm: u8,
        q: u8,
        size: u8,
    },
    // FP three-same extra
    SimdFmulx {
        rd: u8,
        rn: u8,
        rm: u8,
        q: u8,
        size: u8,
    },
    SimdFacge {
        rd: u8,
        rn: u8,
        rm: u8,
        q: u8,
        size: u8,
    },
    SimdFacgt {
        rd: u8,
        rn: u8,
        rm: u8,
        q: u8,
        size: u8,
    },

    // FP pairwise operations
    SimdFaddp {
        rd: u8,
        rn: u8,
        rm: u8,
        q: u8,
        size: u8,
    },
    SimdFmaxp {
        rd: u8,
        rn: u8,
        rm: u8,
        q: u8,
        size: u8,
    },
    SimdFminp {
        rd: u8,
        rn: u8,
        rm: u8,
        q: u8,
        size: u8,
    },
    SimdFmaxnmp {
        rd: u8,
        rn: u8,
        rm: u8,
        q: u8,
        size: u8,
    },
    SimdFminnmp {
        rd: u8,
        rn: u8,
        rm: u8,
        q: u8,
        size: u8,
    },

    // Integer pairwise operations
    SimdAddp {
        rd: u8,
        rn: u8,
        rm: u8,
        q: u8,
        size: u8,
    },
    SimdAddpScalar {
        rd: u8,
        rn: u8,
    },
    SimdMinmaxp {
        rd: u8,
        rn: u8,
        rm: u8,
        q: u8,
        size: u8,
        unsigned: bool,
        is_max: bool,
    },
    SimdAddlp {
        rd: u8,
        rn: u8,
        q: u8,
        size: u8,
        unsigned: bool,
        accumulate: bool,
    },

    // Saturating arithmetic
    SimdSqadd {
        rd: u8,
        rn: u8,
        rm: u8,
        q: u8,
        size: u8,
    },
    SimdUqadd {
        rd: u8,
        rn: u8,
        rm: u8,
        q: u8,
        size: u8,
    },
    SimdSqsub {
        rd: u8,
        rn: u8,
        rm: u8,
        q: u8,
        size: u8,
    },
    SimdUqsub {
        rd: u8,
        rn: u8,
        rm: u8,
        q: u8,
        size: u8,
    },

    // Saturating doubling multiply high
    SimdSqdmulh {
        rd: u8,
        rn: u8,
        rm: u8,
        q: u8,
        size: u8,
    },
    SimdSqrdmulh {
        rd: u8,
        rn: u8,
        rm: u8,
        q: u8,
        size: u8,
    },

    // Halving subtract
    SimdShsub {
        rd: u8,
        rn: u8,
        rm: u8,
        q: u8,
        size: u8,
    },
    SimdUhsub {
        rd: u8,
        rn: u8,
        rm: u8,
        q: u8,
        size: u8,
    },

    // Narrowing operations. `q` selects the upper destination half (XTN2 /
    // *2); it does not select the source width.
    SimdNarrow {
        rd: u8,
        rn: u8,
        q: u8,
        source_bits: u8,
        op: A64NarrowOp,
        mode: A64NarrowMode,
    },

    // FP reciprocal estimate / reciprocal step
    SimdFrecps {
        rd: u8,
        rn: u8,
        rm: u8,
        q: u8,
        size: u8,
    },
    SimdFrsqrts {
        rd: u8,
        rn: u8,
        rm: u8,
        q: u8,
        size: u8,
    },

    // Unary operations
    SimdNeg {
        rd: u8,
        rn: u8,
        q: u8,
        size: u8,
    },
    SimdAbs {
        rd: u8,
        rn: u8,
        q: u8,
        size: u8,
    },
    SimdCls {
        rd: u8,
        rn: u8,
        q: u8,
        size: u8,
    },
    SimdClz {
        rd: u8,
        rn: u8,
        q: u8,
        size: u8,
    },
    SimdNot {
        rd: u8,
        rn: u8,
        q: u8,
    },
    SimdCmeq {
        rd: u8,
        rn: u8,
        rm: u8,
        q: u8,
        size: u8,
    },
    SimdCmgt {
        rd: u8,
        rn: u8,
        rm: u8,
        q: u8,
        size: u8,
    },
    SimdCmge {
        rd: u8,
        rn: u8,
        rm: u8,
        q: u8,
        size: u8,
    },
    SimdCmhi {
        rd: u8,
        rn: u8,
        rm: u8,
        q: u8,
        size: u8,
    },
    SimdCmhs {
        rd: u8,
        rn: u8,
        rm: u8,
        q: u8,
        size: u8,
    },
    SimdCmtst {
        rd: u8,
        rn: u8,
        rm: u8,
        q: u8,
        size: u8,
    },
    // Integer compare with zero: op 0=CMGT, 1=CMGE, 2=CMEQ, 3=CMLE, 4=CMLT
    SimdCmZero {
        rd: u8,
        rn: u8,
        q: u8,
        size: u8,
        op: u8,
    },
    // Advanced SIMD scalar SCVTF/UCVTF (Sd/Dd <- Sd/Dd)
    ScalarSimdCvtf {
        rd: u8,
        rn: u8,
        is_64: bool,
        unsigned: bool,
    },
    // Advanced SIMD scalar FABD (Sd/Dd <- |Sn/Dn - Sm/Dm|)
    ScalarSimdFabd {
        rd: u8,
        rn: u8,
        rm: u8,
        is_64: bool,
    },

    // Advanced SIMD modified immediate (MOVI/ORR/MVNI/BIC/FMOV)
    SimdMovi {
        rd: u8,
        q: u8,
        op: u8,
        cmode: u8,
        imm8: u8,
    },
    SimdFmovImm {
        rd: u8,
        q: u8,
        imm8: u8,
        is_64: bool,
    },

    // DUP (general) — duplicate GP register element to vector
    SimdDup {
        rd: u8,
        rn: u8,
        q: u8,
        size: u8,
    },
    // DUP (element / scalar) — duplicate vector element to vector or scalar register
    SimdDupElem {
        rd: u8,
        rn: u8,
        q: u8,
        size: u8,
        idx: u8,
        scalar: bool,
    },
    // INS (general) — insert GP register into vector element
    SimdIns {
        rd: u8,
        rn: u8,
        q: u8,
        size: u8,
        idx: u8,
    },
    // INS (element) — copy vector element into vector element
    SimdInsElem {
        rd: u8,
        rn: u8,
        size: u8,
        dst_idx: u8,
        src_idx: u8,
    },
    // UMOV — move unsigned vector element to GP register
    SimdUmov {
        rd: u8,
        rn: u8,
        q: u8,
        size: u8,
        idx: u8,
    },
    // SMOV — move signed vector element to GP register
    SimdSmov {
        rd: u8,
        rn: u8,
        q: u8,
        size: u8,
        idx: u8,
    },

    // TBL/TBX — table lookup
    SimdTbl {
        rd: u8,
        rn: u8,
        rm: u8,
        q: u8,
        len: u8,
        is_tbx: bool,
    },
    // ZIP/UZP/TRN — vector permutations
    SimdZip {
        rd: u8,
        rn: u8,
        rm: u8,
        q: u8,
        size: u8,
        part: u8,
    },
    SimdUzp {
        rd: u8,
        rn: u8,
        rm: u8,
        q: u8,
        size: u8,
        part: u8,
    },
    SimdTrn {
        rd: u8,
        rn: u8,
        rm: u8,
        q: u8,
        size: u8,
        part: u8,
    },

    // REV — reverse elements
    SimdRev {
        rd: u8,
        rn: u8,
        q: u8,
        size: u8,
        opc: u8,
    },
    // EXT — extract and concatenate
    SimdExt {
        rd: u8,
        rn: u8,
        rm: u8,
        q: u8,
        imm4: u8,
    },
    // CNT — population count per byte
    SimdCnt {
        rd: u8,
        rn: u8,
        q: u8,
    },
    // SHL/SLI/SRI — shift left/right by immediate
    SimdShlImm {
        rd: u8,
        rn: u8,
        q: u8,
        size: u8,
        imm: u8,
    },
    SimdSli {
        rd: u8,
        rn: u8,
        q: u8,
        size: u8,
        imm: u8,
    },
    SimdSri {
        rd: u8,
        rn: u8,
        q: u8,
        size: u8,
        imm: u8,
    },
    // USHR/SSHR/URSHR/SRSHR — shift right by immediate
    SimdUshrImm {
        rd: u8,
        rn: u8,
        q: u8,
        size: u8,
        imm: u8,
        rounding: bool,
    },
    SimdSshrImm {
        rd: u8,
        rn: u8,
        q: u8,
        size: u8,
        imm: u8,
        rounding: bool,
    },
    // USRA/SSRA/URSRA/SRSRA — shift right and accumulate
    SimdUsra {
        rd: u8,
        rn: u8,
        q: u8,
        size: u8,
        imm: u8,
        rounding: bool,
    },
    SimdSsra {
        rd: u8,
        rn: u8,
        q: u8,
        size: u8,
        imm: u8,
        rounding: bool,
    },
    // SRSHL/URSHL — rounding shift left (register)
    SimdSrshl {
        rd: u8,
        rn: u8,
        rm: u8,
        q: u8,
        size: u8,
    },
    SimdUrshl {
        rd: u8,
        rn: u8,
        rm: u8,
        q: u8,
        size: u8,
    },
    // SQSHL/UQSHL/SQSHLU — saturating shift left
    SimdSqshl {
        rd: u8,
        rn: u8,
        q: u8,
        size: u8,
        imm: u8,
        scalar: bool,
    },
    SimdUqshl {
        rd: u8,
        rn: u8,
        q: u8,
        size: u8,
        imm: u8,
        scalar: bool,
    },
    SimdSqshlu {
        rd: u8,
        rn: u8,
        q: u8,
        size: u8,
        imm: u8,
        scalar: bool,
    },
    // SSHLL/USHLL — shift left long (widening)
    SimdSshll {
        rd: u8,
        rn: u8,
        q: u8,
        size: u8,
        imm: u8,
    },
    SimdUshll {
        rd: u8,
        rn: u8,
        q: u8,
        size: u8,
        imm: u8,
    },
    // Across-lane reductions
    SimdAddv {
        rd: u8,
        rn: u8,
        q: u8,
        size: u8,
    },
    SimdAddlv {
        rd: u8,
        rn: u8,
        q: u8,
        size: u8,
        unsigned: bool,
    },
    SimdSmaxv {
        rd: u8,
        rn: u8,
        q: u8,
        size: u8,
    },
    SimdUmaxv {
        rd: u8,
        rn: u8,
        q: u8,
        size: u8,
    },
    SimdSminv {
        rd: u8,
        rn: u8,
        q: u8,
        size: u8,
    },
    SimdUminv {
        rd: u8,
        rn: u8,
        q: u8,
        size: u8,
    },
    SimdFmaxv {
        rd: u8,
        rn: u8,
        q: u8,
        size: u8,
    },
    SimdFminv {
        rd: u8,
        rn: u8,
        q: u8,
        size: u8,
    },
    SimdFmaxnmv {
        rd: u8,
        rn: u8,
        q: u8,
        size: u8,
    },
    SimdFminnmv {
        rd: u8,
        rn: u8,
        q: u8,
        size: u8,
    },

    // SHA crypto (three-same, size=00)
    /// SHA1 hash update (choose): Vd = SHA1C(Vd, Vn, Vm)
    Sha1C {
        rd: u8,
        rn: u8,
        rm: u8,
    },
    /// SHA1 hash update (parity): Vd = SHA1P(Vd, Vn, Vm)
    Sha1P {
        rd: u8,
        rn: u8,
        rm: u8,
    },
    /// SHA1 hash update (majority): Vd = SHA1M(Vd, Vn, Vm)
    Sha1M {
        rd: u8,
        rn: u8,
        rm: u8,
    },
    /// SHA1 schedule update 0: Vd = SHA1SU0(Vd, Vn, Vm)
    Sha1Su0 {
        rd: u8,
        rn: u8,
        rm: u8,
    },
    /// SHA1 schedule update 1: Vd = SHA1SU1(Vd, Vn) (two-reg)
    Sha1Su1 {
        rd: u8,
        rn: u8,
    },
    /// SHA1 fixed rotate: Sd = ROR(Sn, 2), upper vector bits are cleared.
    Sha1H {
        rd: u8,
        rn: u8,
    },
    /// SHA256 hash update: Vd = SHA256H(Vd, Vn, Vm)
    Sha256H {
        rd: u8,
        rn: u8,
        rm: u8,
    },
    /// SHA256 hash update (half): Vd = SHA256H2(Vd, Vn, Vm)
    Sha256H2 {
        rd: u8,
        rn: u8,
        rm: u8,
    },
    /// SHA256 schedule update 0: Vd = SHA256SU0(Vd, Vn) (two-reg)
    Sha256Su0 {
        rd: u8,
        rn: u8,
    },
    /// SHA256 schedule update 1: Vd = SHA256SU1(Vd, Vn, Vm)
    Sha256Su1 {
        rd: u8,
        rn: u8,
        rm: u8,
    },

    // AES crypto (Advanced SIMD two-register, 128-bit vectors)
    AesEncrypt {
        rd: u8,
        rn: u8,
    },
    AesDecrypt {
        rd: u8,
        rn: u8,
    },
    AesMixColumns {
        rd: u8,
        rn: u8,
    },
    AesInverseMixColumns {
        rd: u8,
        rn: u8,
    },

    // Unimplemented
    Unimplemented(u32),
}
