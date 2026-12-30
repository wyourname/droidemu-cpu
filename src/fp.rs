//! Bit-level scalar S/D conversion and integral rounding.
//!
//! This models baseline AH=0/FIZ=0 RMode/FZ/DN with effective exception enables
//! zero and cumulative status flags. Exception traps, AFP alternate handling,
//! FP16 and general FP arithmetic are outside this module; no operation depends
//! on the host floating-point environment.

use crate::ir::Width;
use core::cmp::Ordering;

pub(crate) const IOC: u32 = 1 << 0;
pub(crate) const OFC: u32 = 1 << 2;
pub(crate) const UFC: u32 = 1 << 3;
pub(crate) const IXC: u32 = 1 << 4;
pub(crate) const IDC: u32 = 1 << 7;
const FZ: u32 = 1 << 24;
const DN: u32 = 1 << 25;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Format {
    Single,
    Double,
}

impl Format {
    pub(crate) fn from_is_64(is_64: bool) -> Self {
        if is_64 { Self::Double } else { Self::Single }
    }

    fn width(self) -> Width {
        match self {
            Self::Single => Width::W32,
            Self::Double => Width::W64,
        }
    }

    fn fraction_bits(self) -> u32 {
        match self {
            Self::Single => 23,
            Self::Double => 52,
        }
    }

    fn exponent_mask(self) -> u64 {
        match self {
            Self::Single => 0xff,
            Self::Double => 0x7ff,
        }
    }

    fn bias(self) -> i32 {
        match self {
            Self::Single => 127,
            Self::Double => 1023,
        }
    }

    fn fraction_mask(self) -> u64 {
        (1u64 << self.fraction_bits()) - 1
    }

    fn sign(self, negative: bool) -> u64 {
        u64::from(negative) << (self.width().bits() - 1)
    }

    fn infinity(self, negative: bool) -> u64 {
        self.sign(negative) | (self.exponent_mask() << self.fraction_bits())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RoundingMode {
    NearestEven,
    NearestAway,
    PositiveInfinity,
    NegativeInfinity,
    Zero,
}

impl RoundingMode {
    pub(crate) fn from_fpcr(fpcr: u32) -> Self {
        match (fpcr >> 22) & 3 {
            0 => Self::NearestEven,
            1 => Self::PositiveInfinity,
            2 => Self::NegativeInfinity,
            _ => Self::Zero,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct FpResult {
    pub(crate) bits: u64,
    pub(crate) flags: u32,
}

enum Float {
    Zero {
        negative: bool,
    },
    Finite {
        negative: bool,
        significand: u64,
        exponent: i32,
    },
    Infinity {
        negative: bool,
    },
    NaN {
        negative: bool,
        payload: u64,
        signaling: bool,
    },
}

fn unpack(bits: u64, format: Format, fpcr: u32) -> (Float, u32) {
    let negative = bits & format.sign(true) != 0;
    let fraction = bits & format.fraction_mask();
    let exponent = (bits >> format.fraction_bits()) & format.exponent_mask();
    if exponent == format.exponent_mask() {
        return if fraction == 0 {
            (Float::Infinity { negative }, 0)
        } else {
            (
                Float::NaN {
                    negative,
                    payload: fraction,
                    signaling: fraction & (1 << (format.fraction_bits() - 1)) == 0,
                },
                0,
            )
        };
    }
    if exponent == 0 {
        if fraction == 0 {
            return (Float::Zero { negative }, 0);
        }
        if fpcr & FZ != 0 {
            return (Float::Zero { negative }, IDC);
        }
        return (
            Float::Finite {
                negative,
                significand: fraction,
                exponent: 1 - format.bias() - format.fraction_bits() as i32,
            },
            0,
        );
    }
    (
        Float::Finite {
            negative,
            significand: (1 << format.fraction_bits()) | fraction,
            exponent: exponent as i32 - format.bias() - format.fraction_bits() as i32,
        },
        0,
    )
}

/// Round a positive significand after discarding `shift` low bits. Very small
/// inputs can have shifts greater than 64; directed rounding must still see them.
fn round_shift(value: u64, shift: u32, negative: bool, mode: RoundingMode) -> (u64, bool) {
    if shift == 0 {
        return (value, false);
    }
    let (truncated, remainder, half) = if shift < 64 {
        let remainder = value & ((1u64 << shift) - 1);
        (
            value >> shift,
            remainder,
            remainder.cmp(&(1u64 << (shift - 1))),
        )
    } else if shift == 64 {
        (0, value, value.cmp(&(1u64 << 63)))
    } else {
        (0, value, Ordering::Less)
    };
    let inexact = remainder != 0;
    let increment = match mode {
        RoundingMode::NearestEven => {
            half == Ordering::Greater || (half == Ordering::Equal && truncated & 1 != 0)
        }
        RoundingMode::NearestAway => half != Ordering::Less,
        RoundingMode::PositiveInfinity => !negative && inexact,
        RoundingMode::NegativeInfinity => negative && inexact,
        RoundingMode::Zero => false,
    };
    (truncated + u64::from(increment), inexact)
}

fn nan_result(
    negative: bool,
    payload: u64,
    signaling: bool,
    source: Format,
    destination: Format,
    fpcr: u32,
) -> FpResult {
    let quiet = 1 << (destination.fraction_bits() - 1);
    let bits = if fpcr & DN != 0 {
        destination.infinity(false) | quiet
    } else {
        let payload = if destination.fraction_bits() >= source.fraction_bits() {
            payload << (destination.fraction_bits() - source.fraction_bits())
        } else {
            payload >> (source.fraction_bits() - destination.fraction_bits())
        };
        destination.infinity(negative) | quiet | payload
    };
    FpResult {
        bits,
        flags: if signaling { IOC } else { 0 },
    }
}

fn overflow(negative: bool, format: Format, mode: RoundingMode) -> FpResult {
    let to_infinity = match mode {
        RoundingMode::NearestEven | RoundingMode::NearestAway => true,
        RoundingMode::PositiveInfinity => !negative,
        RoundingMode::NegativeInfinity => negative,
        RoundingMode::Zero => false,
    };
    FpResult {
        bits: format.infinity(negative) - u64::from(!to_infinity),
        flags: OFC | IXC,
    }
}

/// Encode the exact nonzero value `significand * 2^exponent` with one rounding.
fn pack(
    negative: bool,
    significand: u64,
    exponent: i32,
    format: Format,
    mode: RoundingMode,
    fpcr: u32,
) -> FpResult {
    let leading_exponent = 63 - significand.leading_zeros() as i32 + exponent;
    let minimum_exponent = 1 - format.bias();
    let tiny = leading_exponent < minimum_exponent;
    // Baseline Arm detects tininess before rounding. FZ raises UFC directly,
    // without IXC, even when an unflushed value would round to minimum-normal.
    if tiny && fpcr & FZ != 0 {
        return FpResult {
            bits: format.sign(negative),
            flags: UFC,
        };
    }
    let quantum = leading_exponent.max(minimum_exponent) - format.fraction_bits() as i32;
    let shift = quantum - exponent;
    let (mut rounded, inexact) = if shift > 0 {
        round_shift(significand, shift as u32, negative, mode)
    } else {
        (significand << (-shift) as u32, false)
    };
    let mut biased_exponent = if tiny {
        0
    } else {
        leading_exponent + format.bias()
    };
    if rounded >= 1u64 << (format.fraction_bits() + 1) {
        rounded >>= 1;
        biased_exponent += 1;
    }
    if biased_exponent == 0 && rounded >= 1u64 << format.fraction_bits() {
        biased_exponent = 1;
    }
    if biased_exponent >= format.exponent_mask() as i32 {
        return overflow(negative, format, mode);
    }
    FpResult {
        bits: format.sign(negative)
            | ((biased_exponent as u64) << format.fraction_bits())
            | (rounded & format.fraction_mask()),
        flags: if inexact {
            IXC | if tiny { UFC } else { 0 }
        } else {
            0
        },
    }
}

fn integer_limit(width: Width, unsigned: bool, negative: bool) -> u64 {
    if unsigned {
        if negative {
            0
        } else {
            width.truncate(u64::MAX)
        }
    } else {
        (1u64 << (width.bits() - 1)) - u64::from(!negative)
    }
}

fn integer_bits(magnitude: u64, negative: bool, width: Width) -> u64 {
    width.truncate(if negative {
        magnitude.wrapping_neg()
    } else {
        magnitude
    })
}

pub(crate) fn float_to_int(
    bits: u64,
    format: Format,
    width: Width,
    unsigned: bool,
    mode: RoundingMode,
    fpcr: u32,
) -> FpResult {
    let (value, flags) = unpack(bits, format, fpcr);
    let (negative, significand, exponent) = match value {
        Float::Zero { .. } => return FpResult { bits: 0, flags },
        Float::NaN { .. } => {
            return FpResult {
                bits: 0,
                flags: flags | IOC,
            };
        }
        Float::Infinity { negative } => {
            return FpResult {
                bits: integer_bits(integer_limit(width, unsigned, negative), negative, width),
                flags: flags | IOC,
            };
        }
        Float::Finite {
            negative,
            significand,
            exponent,
        } => (negative, significand, exponent),
    };
    let limit = integer_limit(width, unsigned, negative);
    if exponent >= 64 {
        return FpResult {
            bits: integer_bits(limit, negative, width),
            flags: flags | IOC,
        };
    }
    let (magnitude, inexact) = if exponent >= 0 {
        ((significand as u128) << exponent as u32, false)
    } else {
        let (rounded, inexact) = round_shift(significand, (-exponent) as u32, negative, mode);
        (rounded as u128, inexact)
    };
    // Saturation is applied after rounding; invalid suppresses this operation's
    // inexact flag, but existing FPSR bits are retained by the caller.
    if magnitude > limit as u128 {
        return FpResult {
            bits: integer_bits(limit, negative, width),
            flags: flags | IOC,
        };
    }
    FpResult {
        bits: integer_bits(magnitude as u64, negative, width),
        flags: flags | if inexact { IXC } else { 0 },
    }
}

pub(crate) fn int_to_float(
    bits: u64,
    width: Width,
    unsigned: bool,
    format: Format,
    fpcr: u32,
) -> FpResult {
    let integer = width.truncate(bits);
    let negative = !unsigned && integer & (1u64 << (width.bits() - 1)) != 0;
    let magnitude = if negative {
        width.truncate(integer.wrapping_neg())
    } else {
        integer
    };
    if magnitude == 0 {
        return FpResult { bits: 0, flags: 0 };
    }
    pack(
        negative,
        magnitude,
        0,
        format,
        RoundingMode::from_fpcr(fpcr),
        fpcr,
    )
}

pub(crate) fn convert(bits: u64, source: Format, destination: Format, fpcr: u32) -> FpResult {
    let (value, flags) = unpack(bits, source, fpcr);
    let mut result = match value {
        Float::Zero { negative } => FpResult {
            bits: destination.sign(negative),
            flags: 0,
        },
        Float::Infinity { negative } => FpResult {
            bits: destination.infinity(negative),
            flags: 0,
        },
        Float::NaN {
            negative,
            payload,
            signaling,
        } => nan_result(negative, payload, signaling, source, destination, fpcr),
        Float::Finite {
            negative,
            significand,
            exponent,
        } => pack(
            negative,
            significand,
            exponent,
            destination,
            RoundingMode::from_fpcr(fpcr),
            fpcr,
        ),
    };
    result.flags |= flags;
    result
}

pub(crate) fn round_integral(
    bits: u64,
    format: Format,
    mode: RoundingMode,
    exact: bool,
    fpcr: u32,
) -> FpResult {
    let (value, flags) = unpack(bits, format, fpcr);
    let (negative, significand, exponent) = match value {
        Float::Zero { negative } => {
            return FpResult {
                bits: format.sign(negative),
                flags,
            };
        }
        Float::Infinity { negative } => {
            return FpResult {
                bits: format.infinity(negative),
                flags,
            };
        }
        Float::NaN {
            negative,
            payload,
            signaling,
        } => {
            return nan_result(negative, payload, signaling, format, format, fpcr);
        }
        Float::Finite {
            negative,
            significand,
            exponent,
        } => (negative, significand, exponent),
    };
    if exponent >= 0 {
        return FpResult {
            bits: format.width().truncate(bits),
            flags,
        };
    }
    let (rounded, inexact) = round_shift(significand, (-exponent) as u32, negative, mode);
    let result = if rounded == 0 {
        format.sign(negative)
    } else {
        pack(negative, rounded, 0, format, mode, fpcr).bits
    };
    FpResult {
        bits: result,
        flags: flags | if exact && inexact { IXC } else { 0 },
    }
}
