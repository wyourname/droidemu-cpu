/// Integer operation encoded by an ARMv7 Advanced SIMD three-register
/// instruction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NeonThreeSameOp {
    Add,
    Sub,
    Mul,
    SaturatingAdd { unsigned: bool },
    SaturatingSub { unsigned: bool },
    And,
    Orr,
    Eor,
    Bic,
    Orn,
}

/// Post-index mode used by ARMv7 Advanced SIMD structure loads/stores.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NeonPostIndex {
    None,
    Immediate,
    Register(u8),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NeonStructureMode {
    Multiple { load: bool },
    SingleLane { load: bool, lane: u8 },
    Duplicate,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NeonNarrowOp {
    Truncate,
    SaturatingSigned,
    SaturatingUnsigned,
    SaturatingSignedToUnsigned,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NeonNarrowMode {
    Move,
    ShiftRight { amount: u8, rounding: bool },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NeonAesOp {
    EncryptRound,
    DecryptRound,
    MixColumns,
    InverseMixColumns,
}

/// Three-register operations in the ARMv8 A32/T32 SHA-256 extension.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NeonSha256ThreeOp {
    HashUpdate1,
    HashUpdate2,
    ScheduleUpdate1,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NeonSha1ThreeOp {
    Choose,
    Parity,
    Majority,
    ScheduleUpdate0,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NeonSha1TwoOp {
    FixedRotate,
    ScheduleUpdate1,
}

/// Integer operations on two halfwords or four bytes of a core register.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParallelOp {
    Add16,
    Asx,
    Sax,
    Sub16,
    Add8,
    Sub8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParallelMode {
    SetGe,
    Saturating,
    Halving,
}

/// Core data processing operations, including Thumb's ORN extension.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DataProcessingOp {
    And,
    Eor,
    Sub,
    Rsb,
    Add,
    Adc,
    Sbc,
    Rsc,
    Tst,
    Teq,
    Cmp,
    Cmn,
    Orr,
    Mov,
    Bic,
    Mvn,
    Orn,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShiftAmount {
    Immediate(u8),
    /// Register containing a shift count; only its low byte is used.
    Register(u8),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DataOperand {
    /// Expanded immediate and the expansion's Carry output, if it changes C.
    Immediate { value: u32, carry: Option<bool> },
    ShiftedRegister {
        rm: u8,
        shift_type: u8,
        amount: ShiftAmount,
    },
}

/// Decoded ARM32 (A32) instruction variants.
///
/// Supports ARM and Thumb instruction sets.
#[derive(Debug, Clone, PartialEq)]
pub enum A32Inst {
    /// Register-controlled shifts and operations whose operand has explicit
    /// Carry metadata. Existing immediate-shift variants retain their fields.
    DataProcessing {
        op: DataProcessingOp,
        rd: u8,
        rn: u8,
        operand: DataOperand,
        s: bool,
    },
    // Data processing (register)
    AndReg {
        rd: u8,
        rn: u8,
        rm: u8,
        shift_type: u8,
        shift_imm: u8,
        s: bool,
    },
    EorReg {
        rd: u8,
        rn: u8,
        rm: u8,
        shift_type: u8,
        shift_imm: u8,
        s: bool,
    },
    SubReg {
        rd: u8,
        rn: u8,
        rm: u8,
        shift_type: u8,
        shift_imm: u8,
        s: bool,
    },
    RsbReg {
        rd: u8,
        rn: u8,
        rm: u8,
        shift_type: u8,
        shift_imm: u8,
        s: bool,
    },
    AddReg {
        rd: u8,
        rn: u8,
        rm: u8,
        shift_type: u8,
        shift_imm: u8,
        s: bool,
    },
    AdcReg {
        rd: u8,
        rn: u8,
        rm: u8,
        shift_type: u8,
        shift_imm: u8,
        s: bool,
    },
    SbcReg {
        rd: u8,
        rn: u8,
        rm: u8,
        shift_type: u8,
        shift_imm: u8,
        s: bool,
    },
    RscReg {
        rd: u8,
        rn: u8,
        rm: u8,
        shift_type: u8,
        shift_imm: u8,
        s: bool,
    },
    OrrReg {
        rd: u8,
        rn: u8,
        rm: u8,
        shift_type: u8,
        shift_imm: u8,
        s: bool,
    },
    TstReg {
        rn: u8,
        rm: u8,
        shift_type: u8,
        shift_imm: u8,
    },
    TeqReg {
        rn: u8,
        rm: u8,
        shift_type: u8,
        shift_imm: u8,
    },
    CmpReg {
        rn: u8,
        rm: u8,
        shift_type: u8,
        shift_imm: u8,
    },
    CmnReg {
        rn: u8,
        rm: u8,
        shift_type: u8,
        shift_imm: u8,
    },
    MovReg {
        rd: u8,
        rm: u8,
        shift_type: u8,
        shift_imm: u8,
        s: bool,
    },
    BicReg {
        rd: u8,
        rn: u8,
        rm: u8,
        shift_type: u8,
        shift_imm: u8,
        s: bool,
    },
    MvnReg {
        rd: u8,
        rm: u8,
        shift_type: u8,
        shift_imm: u8,
        s: bool,
    },

    // Data processing (immediate)
    AndImm {
        rd: u8,
        rn: u8,
        imm: u32,
        rotate: u8,
        s: bool,
    },
    EorImm {
        rd: u8,
        rn: u8,
        imm: u32,
        rotate: u8,
        s: bool,
    },
    SubImm {
        rd: u8,
        rn: u8,
        imm: u32,
        rotate: u8,
        s: bool,
    },
    RsbImm {
        rd: u8,
        rn: u8,
        imm: u32,
        rotate: u8,
        s: bool,
    },
    AddImm {
        rd: u8,
        rn: u8,
        imm: u32,
        rotate: u8,
        s: bool,
    },
    AdcImm {
        rd: u8,
        rn: u8,
        imm: u32,
        rotate: u8,
        s: bool,
    },
    SbcImm {
        rd: u8,
        rn: u8,
        imm: u32,
        rotate: u8,
        s: bool,
    },
    RscImm {
        rd: u8,
        rn: u8,
        imm: u32,
        rotate: u8,
        s: bool,
    },
    TstImm {
        rn: u8,
        imm: u32,
        rotate: u8,
    },
    TeqImm {
        rn: u8,
        imm: u32,
        rotate: u8,
    },
    CmpImm {
        rn: u8,
        imm: u32,
        rotate: u8,
    },
    CmnImm {
        rn: u8,
        imm: u32,
        rotate: u8,
    },
    OrrImm {
        rd: u8,
        rn: u8,
        imm: u32,
        rotate: u8,
        s: bool,
    },
    MovImm {
        rd: u8,
        imm: u32,
        rotate: u8,
        s: bool,
    },
    MovWide {
        rd: u8,
        imm16: u16,
    },
    MovTop {
        rd: u8,
        imm16: u16,
    },
    BicImm {
        rd: u8,
        rn: u8,
        imm: u32,
        rotate: u8,
        s: bool,
    },
    MvnImm {
        rd: u8,
        imm: u32,
        rotate: u8,
        s: bool,
    },

    // Multiply
    Mul {
        rd: u8,
        rm: u8,
        rs: u8,
        s: bool,
    },
    Mla {
        rd: u8,
        rm: u8,
        rs: u8,
        rn: u8,
        s: bool,
    },
    Umull {
        rd_lo: u8,
        rd_hi: u8,
        rm: u8,
        rs: u8,
        s: bool,
    },
    Smull {
        rd_lo: u8,
        rd_hi: u8,
        rm: u8,
        rs: u8,
        s: bool,
    },
    Umlal {
        rd_lo: u8,
        rd_hi: u8,
        rm: u8,
        rs: u8,
        s: bool,
    },
    Smlal {
        rd_lo: u8,
        rd_hi: u8,
        rm: u8,
        rs: u8,
        s: bool,
    },

    // Divide
    Sdiv {
        rd: u8,
        rn: u8,
        rm: u8,
    },
    Udiv {
        rd: u8,
        rn: u8,
        rm: u8,
    },

    // Load/Store (immediate offset)
    LdrImm {
        rt: u8,
        rn: u8,
        imm12: i32,
        p: bool,
        u: bool,
        w: bool,
    },
    StrImm {
        rt: u8,
        rn: u8,
        imm12: i32,
        p: bool,
        u: bool,
        w: bool,
    },
    LdrbImm {
        rt: u8,
        rn: u8,
        imm12: i32,
        p: bool,
        u: bool,
        w: bool,
    },
    StrbImm {
        rt: u8,
        rn: u8,
        imm12: i32,
        p: bool,
        u: bool,
        w: bool,
    },

    // Load/Store (register offset)
    LdrReg {
        rt: u8,
        rn: u8,
        rm: u8,
        shift_type: u8,
        shift_imm: u8,
        p: bool,
        u: bool,
        w: bool,
    },
    StrReg {
        rt: u8,
        rn: u8,
        rm: u8,
        shift_type: u8,
        shift_imm: u8,
        p: bool,
        u: bool,
        w: bool,
    },
    LdrbReg {
        rt: u8,
        rn: u8,
        rm: u8,
        shift_type: u8,
        shift_imm: u8,
        p: bool,
        u: bool,
        w: bool,
    },
    StrbReg {
        rt: u8,
        rn: u8,
        rm: u8,
        shift_type: u8,
        shift_imm: u8,
        p: bool,
        u: bool,
        w: bool,
    },

    // Load/Store halfword and signed byte (extra load/store)
    LdrhImm {
        rt: u8,
        rn: u8,
        imm8: i32,
        p: bool,
        u: bool,
        w: bool,
    },
    StrhImm {
        rt: u8,
        rn: u8,
        imm8: i32,
        p: bool,
        u: bool,
        w: bool,
    },
    LdrsbImm {
        rt: u8,
        rn: u8,
        imm8: i32,
        p: bool,
        u: bool,
        w: bool,
    },
    LdrshImm {
        rt: u8,
        rn: u8,
        imm8: i32,
        p: bool,
        u: bool,
        w: bool,
    },
    LdrhReg {
        rt: u8,
        rn: u8,
        rm: u8,
        p: bool,
        u: bool,
        w: bool,
    },
    StrhReg {
        rt: u8,
        rn: u8,
        rm: u8,
        p: bool,
        u: bool,
        w: bool,
    },
    LdrsbReg {
        rt: u8,
        rn: u8,
        rm: u8,
        p: bool,
        u: bool,
        w: bool,
    },
    LdrshReg {
        rt: u8,
        rn: u8,
        rm: u8,
        p: bool,
        u: bool,
        w: bool,
    },

    // Load/Store multiple
    Ldm {
        rn: u8,
        register_list: u16,
        p: bool,
        u: bool,
        s: bool,
        w: bool,
    },
    Stm {
        rn: u8,
        register_list: u16,
        p: bool,
        u: bool,
        s: bool,
        w: bool,
    },
    Ldmia {
        rn: u8,
        register_list: u16,
        w: bool,
    },
    Stmia {
        rn: u8,
        register_list: u16,
        w: bool,
    },
    Ldmdb {
        rn: u8,
        register_list: u16,
        w: bool,
    },
    Stmdb {
        rn: u8,
        register_list: u16,
        w: bool,
    },

    // Load/Store dual
    Ldrd {
        rt: u8,
        rn: u8,
        imm8: i32,
        p: bool,
        u: bool,
        w: bool,
    },
    Strd {
        rt: u8,
        rn: u8,
        imm8: i32,
        p: bool,
        u: bool,
        w: bool,
    },

    // Exclusive
    Ldrex {
        rt: u8,
        rn: u8,
        imm: u16,
    },
    Strex {
        rd: u8,
        rt: u8,
        rn: u8,
        imm: u16,
    },
    Ldrexh {
        rt: u8,
        rn: u8,
    },
    Strexh {
        rd: u8,
        rt: u8,
        rn: u8,
    },
    Ldrexd {
        rt: u8,
        rt2: u8,
        rn: u8,
    },
    Strexd {
        rd: u8,
        rt: u8,
        rt2: u8,
        rn: u8,
    },

    // Branches
    B {
        imm24: i32,
    },
    /// Thumb T2 unconditional branch. `imm` is the signed byte offset from
    /// the architectural Thumb PC (current instruction + 4).
    BThumb {
        imm: i32,
    },
    Bl {
        imm24: i32,
    },
    /// Thumb-2 BL/BLX immediate. `imm` is the signed byte offset; BLX aligns
    /// the architectural PC and switches to ARM state.
    BlThumb {
        imm: i32,
        exchange: bool,
    },
    Bx {
        rm: u8,
    },
    Blx {
        rm: u8,
    },
    BlxImm {
        imm24: i32,
        h: bool,
    },
    Bxj {
        rm: u8,
    },

    // Conditional branch (Thumb)
    Bcond {
        cond: u8,
        imm8: i8,
    },

    // Compare and branch (Thumb)
    Cbz {
        rn: u8,
        imm: i16,
    },
    Cbnz {
        rn: u8,
        imm: i16,
    },

    // System
    Swi {
        imm24: u32,
    },
    Bkpt {
        imm: u16,
    },
    Nop,
    Wfi,
    Wfe,
    Yield,
    It {
        first_cond: u8,
        mask: u8,
    },
    Dmb,
    Dsb,
    Isb,

    // Status register
    Mrs {
        rd: u8,
        r: bool,
    },
    Msr {
        r: u8,
        mask: u8,
        field_mask: u8,
    },
    MsrReg {
        rm: u8,
        mask: u8,
    },

    // Coprocessor (for CP15 access)
    Mcrr {
        cp: u8,
        opc1: u8,
        rt: u8,
        rt2: u8,
        crm: u8,
    },
    Mrrc {
        cp: u8,
        opc1: u8,
        rt: u8,
        rt2: u8,
        crm: u8,
    },
    Mcr {
        cp: u8,
        opc1: u8,
        rt: u8,
        crn: u8,
        crm: u8,
        opc2: u8,
    },
    Mrc {
        cp: u8,
        opc1: u8,
        rt: u8,
        crn: u8,
        crm: u8,
        opc2: u8,
    },

    // Media: Parallel add/sub
    Parallel {
        op: ParallelOp,
        mode: ParallelMode,
        unsigned: bool,
        rd: u8,
        rn: u8,
        rm: u8,
    },
    Sadd8 {
        rd: u8,
        rn: u8,
        rm: u8,
    },
    Ssub8 {
        rd: u8,
        rn: u8,
        rm: u8,
    },
    Uadd8 {
        rd: u8,
        rn: u8,
        rm: u8,
    },
    Usub8 {
        rd: u8,
        rn: u8,
        rm: u8,
    },
    Shadd8 {
        rd: u8,
        rn: u8,
        rm: u8,
    },
    Shsub8 {
        rd: u8,
        rn: u8,
        rm: u8,
    },
    Uhadd8 {
        rd: u8,
        rn: u8,
        rm: u8,
    },
    Uhsub8 {
        rd: u8,
        rn: u8,
        rm: u8,
    },
    Qadd {
        rd: u8,
        rn: u8,
        rm: u8,
    },
    Qsub {
        rd: u8,
        rn: u8,
        rm: u8,
    },
    Qdadd {
        rd: u8,
        rn: u8,
        rm: u8,
    },
    Qdsub {
        rd: u8,
        rn: u8,
        rm: u8,
    },

    // Media: Packing, saturation, reversal
    Pkhbt {
        rd: u8,
        rn: u8,
        rm: u8,
        imm5: u8,
    },
    Pkhtb {
        rd: u8,
        rn: u8,
        rm: u8,
        imm5: u8,
    },
    Ssat {
        rd: u8,
        rn: u8,
        imm5: u8,
        rm: u8,
    },
    Ssat16 {
        rd: u8,
        rn: u8,
        imm5: u8,
    },
    Usat {
        rd: u8,
        rn: u8,
        imm5: u8,
    },
    Usat16 {
        rd: u8,
        rn: u8,
        imm5: u8,
    },
    /// SSAT/USAT with a pre-shift. Signed widths encode bits-1, unsigned widths bits.
    SaturateShifted {
        rd: u8,
        rn: u8,
        imm5: u8,
        unsigned: bool,
        asr: bool,
        shift: u8,
    },
    Rev {
        rd: u8,
        rn: u8,
    },
    Rev16 {
        rd: u8,
        rn: u8,
    },
    Revsh {
        rd: u8,
        rn: u8,
    },
    Rbit {
        rd: u8,
        rn: u8,
    },
    Sel {
        rd: u8,
        rn: u8,
        rm: u8,
    },

    // Media: Signed/unsigned multiply
    SmlaHalf {
        rd: u8,
        rn: u8,
        rm: u8,
        ra: u8,
        n_high: bool,
        m_high: bool,
    },
    SmulHalf {
        rd: u8,
        rn: u8,
        rm: u8,
        n_high: bool,
        m_high: bool,
    },
    Smlaw {
        rd: u8,
        rn: u8,
        rm: u8,
        ra: u8,
        m_high: bool,
    },
    Smulw {
        rd: u8,
        rn: u8,
        rm: u8,
        m_high: bool,
    },
    SmlalHalf {
        rd_lo: u8,
        rd_hi: u8,
        rn: u8,
        rm: u8,
        n_high: bool,
        m_high: bool,
    },
    Smlad {
        rd: u8,
        rn: u8,
        rm: u8,
        ra: u8,
        exchange: bool,
    },
    Smlsd {
        rd: u8,
        rn: u8,
        rm: u8,
        ra: u8,
        exchange: bool,
    },
    Smlald {
        rd_lo: u8,
        rd_hi: u8,
        rn: u8,
        rm: u8,
        exchange: bool,
    },
    Smlsld {
        rd_lo: u8,
        rd_hi: u8,
        rn: u8,
        rm: u8,
        exchange: bool,
    },
    Smmla {
        rd: u8,
        rn: u8,
        rm: u8,
        ra: u8,
        round: bool,
    },
    Smmls {
        rd: u8,
        rn: u8,
        rm: u8,
        ra: u8,
        round: bool,
    },
    Smmul {
        rd: u8,
        rn: u8,
        rm: u8,
    },
    Smmulr {
        rd: u8,
        rn: u8,
        rm: u8,
    },
    Smuad {
        rd: u8,
        rn: u8,
        rm: u8,
    },
    Smuadx {
        rd: u8,
        rn: u8,
        rm: u8,
    },
    Smusd {
        rd: u8,
        rn: u8,
        rm: u8,
    },
    Smusdx {
        rd: u8,
        rn: u8,
        rm: u8,
    },
    Usad8 {
        rd: u8,
        rn: u8,
        rm: u8,
    },
    Usada8 {
        rd: u8,
        rn: u8,
        rm: u8,
        ra: u8,
    },

    // Media: Bitfield
    Bfi {
        rd: u8,
        rn: u8,
        lsbit: u8,
        widthminus1: u8,
    },
    Bfc {
        rd: u8,
        lsbit: u8,
        widthminus1: u8,
    },
    Ubfx {
        rd: u8,
        rn: u8,
        lsbit: u8,
        widthminus1: u8,
    },
    Sbfx {
        rd: u8,
        rn: u8,
        lsbit: u8,
        widthminus1: u8,
    },

    // Media: Byte/halfword extend
    Sxth {
        rd: u8,
        rm: u8,
        rotate: u8,
    },
    Uxth {
        rd: u8,
        rm: u8,
        rotate: u8,
    },
    Sxtb {
        rd: u8,
        rm: u8,
        rotate: u8,
    },
    Uxtb {
        rd: u8,
        rm: u8,
        rotate: u8,
    },
    Sxtb16 {
        rd: u8,
        rm: u8,
        rotate: u8,
    },
    Uxtb16 {
        rd: u8,
        rm: u8,
        rotate: u8,
    },

    // Media: Count leading zeros
    Clz {
        rd: u8,
        rm: u8,
    },

    // VFP floating-point (single precision, S0-S31)
    VfpAdd {
        dd: u8,
        dn: u8,
        dm: u8,
        is_64: bool,
    },
    VfpSub {
        dd: u8,
        dn: u8,
        dm: u8,
        is_64: bool,
    },
    VfpMul {
        dd: u8,
        dn: u8,
        dm: u8,
        is_64: bool,
    },
    VfpDiv {
        dd: u8,
        dn: u8,
        dm: u8,
        is_64: bool,
    },
    VfpNeg {
        dd: u8,
        dm: u8,
        is_64: bool,
    },
    VfpAbs {
        dd: u8,
        dm: u8,
        is_64: bool,
    },
    VfpSqrt {
        dd: u8,
        dm: u8,
        is_64: bool,
    },
    VfpCmp {
        dn: u8,
        dm: u8,
        is_64: bool,
    },
    VfpCmpe {
        dn: u8,
        dm: u8,
        is_64: bool,
    },
    VfpCmpz {
        dn: u8,
        is_64: bool,
    },
    VfpCmpez {
        dn: u8,
        is_64: bool,
    },
    VfpMov {
        dd: u8,
        dm: u8,
        is_64: bool,
    },
    VfpMovImm {
        dd: u8,
        imm8: u8,
        is_64: bool,
    },
    VfpMovFromGp {
        dd: u8,
        rt: u8,
        is_64: bool,
    },
    VfpMovToGp {
        rt: u8,
        dm: u8,
        is_64: bool,
    },
    Vmrs {
        rt: u8,
    },
    Vmsr {
        rt: u8,
    },
    VfpCvtFloatInt {
        dd: u8,
        dm: u8,
        is_64: bool,
        unsigned: bool,
    },
    VfpCvtFloatFloat {
        dd: u8,
        dm: u8,
        to_64: bool,
    },
    VfpCvtFloatFixedPoint {
        dd: u8,
        dm: u8,
        is_64: bool,
        unsigned: bool,
        fb: u8,
    },
    VfpCvtHalf {
        dd: u8,
        dm: u8,
    },
    VfpFma {
        dd: u8,
        dn: u8,
        dm: u8,
        is_64: bool,
    },
    VfpFms {
        dd: u8,
        dn: u8,
        dm: u8,
        is_64: bool,
    },
    VldrVfp {
        dd: u8,
        rn: u8,
        imm32: u32,
        is_64: bool,
        add: bool,
    },
    VstrVfp {
        dd: u8,
        rn: u8,
        imm32: u32,
        is_64: bool,
        add: bool,
    },
    VfpLoadStoreMultiple {
        dd: u8,
        rn: u8,
        registers: u8,
        load: bool,
        add: bool,
        wback: bool,
    },
    VfpMovCorePair {
        dm: u8,
        rt: u8,
        rt2: u8,
        to_gp: bool,
    },
    NeonShrImm {
        dd: u8,
        dm: u8,
        element_bits: u8,
        shift: u8,
        unsigned: bool,
        q: bool,
    },
    /// ARMv7 Advanced SIMD integer/bitwise three-register operation.
    ///
    /// `dd`, `dn`, and `dm` are D-register indices.  When `q` is true each
    /// index names the first D register of a Q-register pair and must be
    /// followed by its adjacent D register.
    NeonThreeSame {
        dd: u8,
        dn: u8,
        dm: u8,
        element_bits: u8,
        q: bool,
        op: NeonThreeSameOp,
    },
    /// ARMv7 Advanced SIMD narrowing from a Q register into a D register.
    ///
    /// `dm` names the first D register of the Q source and must be even.
    /// The operation descriptor keeps truncation/saturation and optional
    /// rounded right shift in one representation so the decoder and
    /// interpreter cannot disagree about source signedness.
    NeonNarrow {
        dd: u8,
        dm: u8,
        source_bits: u8,
        mode: NeonNarrowMode,
        op: NeonNarrowOp,
    },
    /// ARMv8 AES extension in the A32/T32 Advanced SIMD encoding space.
    NeonAes {
        dd: u8,
        dm: u8,
        op: NeonAesOp,
    },
    /// SHA256H, SHA256H2, or SHA256SU1. All operands name even D-register
    /// indices that form 128-bit Q registers.
    NeonSha256Three {
        dd: u8,
        dn: u8,
        dm: u8,
        op: NeonSha256ThreeOp,
    },
    /// SHA256SU0 has a distinct two-register encoding class.
    NeonSha256Schedule0 {
        dd: u8,
        dm: u8,
    },
    /// SHA1C/P/M/SU0 three-register class.
    NeonSha1Three {
        dd: u8,
        dn: u8,
        dm: u8,
        op: NeonSha1ThreeOp,
    },
    /// SHA1H/SU1 two-register class.
    NeonSha1Two {
        dd: u8,
        dm: u8,
        op: NeonSha1TwoOp,
    },
    /// VLD1-VLD4/VST1-VST4 multiple structures, single lane, or VLD all-lanes duplicate.
    NeonLoadStoreStructures {
        mode: NeonStructureMode,
        vd: u8,
        rn: u8,
        structure_count: u8,
        register_count: u8,
        register_stride: u8,
        element_bits: u8,
        alignment_bits: Option<u16>,
        post_index: NeonPostIndex,
    },

    // Multiply-subtract
    Mls {
        rd: u8,
        rn: u8,
        rm: u8,
        ra: u8,
    },

    // Conditional branch (Thumb32 wide) — 32-bit signed offset
    Bcond32 {
        cond: u8,
        imm32: i32,
    },

    // Table branch
    Tbb {
        rn: u8,
        rm: u8,
    },
    Tbh {
        rn: u8,
        rm: u8,
    },

    // Condition wrapper: wraps any A32 instruction with its condition field (bits[31:28])
    WithCond {
        cond: u8,
        inst: Box<A32Inst>,
    },

    // Unimplemented
    Unimplemented(u32),
}
