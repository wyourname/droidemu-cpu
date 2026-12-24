use super::CpuState;

impl CpuState {
    /// Decode the logical immediate bitmask.
    /// Returns (imm, is_valid) for the given N, immr, imms fields.
    pub fn decode_bitmask(sf: bool, n: bool, immr: u8, imms: u8) -> Option<u64> {
        if !sf && n {
            return None; // Invalid for 32-bit
        }

        // Determine element size (esize)
        // len is the highest bit position in (N:NOT(imms)), esize = 2^len
        let combined = if sf && n {
            (1u64 << 6) | (!(imms as u64) & 0x3F)
        } else {
            !(imms as u64) & 0x3F
        };

        if combined == 0 {
            return None;
        }

        // len is the bit position of the highest set bit
        let len = 63 - combined.leading_zeros();
        let esize = 1u64 << len;
        let levels = esize - 1;
        let s = (imms as u64) & levels;
        let r = (immr as u64) & levels;

        // Create welem: s+1 consecutive 1s
        let welem = (1u64 << (s + 1)) - 1;

        // Rotate right by r within esize bits
        let element = if r == 0 {
            welem
        } else {
            let mask = if esize >= 64 {
                u64::MAX
            } else {
                (1u64 << esize) - 1
            };
            ((welem >> r) | (welem << (esize - r))) & mask
        };

        // Replicate to fill 64 bits
        let mut result = element;
        let mut bits = esize;
        while bits < 64 {
            result |= result << bits;
            bits *= 2;
        }

        if !sf {
            result &= 0xFFFFFFFF;
        }

        Some(result)
    }
}
