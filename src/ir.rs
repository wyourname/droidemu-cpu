//! Typed guest operations shared by the interpreter and native code generator.

#[cfg(all(feature = "jit", target_arch = "x86_64", any(unix, windows)))]
pub(crate) mod arithmetic;
pub mod transfer;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Width {
    W32,
    W64,
}

impl Width {
    pub(crate) fn bits(self) -> u8 {
        match self {
            Self::W32 => 32,
            Self::W64 => 64,
        }
    }

    pub(crate) fn truncate(self, value: u64) -> u64 {
        match self {
            Self::W32 => value as u32 as u64,
            Self::W64 => value,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LogicalOp {
    And,
    Orr,
    Eor,
    Ands,
    Bic,
    Orn,
    Eon,
    Bics,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LogicalKind {
    And,
    Or,
    Xor,
}

impl LogicalOp {
    pub(crate) fn kind(self) -> LogicalKind {
        match self {
            Self::And | Self::Ands | Self::Bic | Self::Bics => LogicalKind::And,
            Self::Orr | Self::Orn => LogicalKind::Or,
            Self::Eor | Self::Eon => LogicalKind::Xor,
        }
    }

    pub(crate) fn inverts_rhs(self) -> bool {
        matches!(self, Self::Bic | Self::Orn | Self::Eon | Self::Bics)
    }

    pub(crate) fn sets_flags(self) -> bool {
        matches!(self, Self::Ands | Self::Bics)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Product {
    Low(Width),
    SignedLong,
    UnsignedLong,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IntegerOp {
    MultiplyAccumulate {
        product: Product,
        accumulator: u8,
        subtract: bool,
    },
    Extract {
        width: Width,
        lsb: u8,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Input {
    Word,
    SignedWord,
    Doubleword,
}

impl IntegerOp {
    pub(crate) fn widths(self) -> (Input, Width) {
        match self {
            Self::Extract { width, .. }
            | Self::MultiplyAccumulate {
                product: Product::Low(width),
                ..
            } => match width {
                Width::W32 => (Input::Word, Width::W32),
                Width::W64 => (Input::Doubleword, Width::W64),
            },
            Self::MultiplyAccumulate {
                product: Product::SignedLong,
                ..
            } => (Input::SignedWord, Width::W64),
            Self::MultiplyAccumulate {
                product: Product::UnsignedLong,
                ..
            } => (Input::Word, Width::W64),
        }
    }
}
