/// Execute the four SHA-256 compression rounds shared by SHA256H and
/// SHA256H2.
///
/// The vectors use architectural lane order: lane 0 contains `a`/`e` and
/// lane 3 contains `d`/`h`. `wk` contains four pre-added message schedule and
/// round-constant words. Both halves are returned because SHA256H writes the
/// first half while SHA256H2 writes the second half.
pub(crate) fn sha256_hash(
    mut abcd: [u32; 4],
    mut efgh: [u32; 4],
    wk: [u32; 4],
) -> ([u32; 4], [u32; 4]) {
    for round_word in wk {
        let t = choose(efgh[0], efgh[1], efgh[2])
            .wrapping_add(efgh[3])
            .wrapping_add(big_sigma1(efgh[0]))
            .wrapping_add(round_word);
        let next_a = t
            .wrapping_add(big_sigma0(abcd[0]))
            .wrapping_add(majority(abcd[0], abcd[1], abcd[2]));
        let next_e = abcd[3].wrapping_add(t);

        abcd = [next_a, abcd[0], abcd[1], abcd[2]];
        efgh = [next_e, efgh[0], efgh[1], efgh[2]];
    }
    (abcd, efgh)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Sha1HashFunction {
    Choose,
    Parity,
    Majority,
}

/// Execute the four dependent rounds performed by SHA1C, SHA1P, or SHA1M.
/// `abcd` is the destination vector, `e` is the low 32-bit scalar from the
/// second operand, and `wk` contains four message words with round constants
/// already added.
pub(crate) fn sha1_hash(
    mut abcd: [u32; 4],
    mut e: u32,
    wk: [u32; 4],
    function: Sha1HashFunction,
) -> [u32; 4] {
    for round_word in wk {
        let logical = match function {
            Sha1HashFunction::Choose => choose(abcd[1], abcd[2], abcd[3]),
            Sha1HashFunction::Parity => abcd[1] ^ abcd[2] ^ abcd[3],
            Sha1HashFunction::Majority => majority(abcd[1], abcd[2], abcd[3]),
        };
        let next_a = abcd[0]
            .rotate_left(5)
            .wrapping_add(logical)
            .wrapping_add(e)
            .wrapping_add(round_word);
        e = abcd[3];
        abcd = [next_a, abcd[0], abcd[1].rotate_right(2), abcd[2]];
    }
    abcd
}

pub(crate) fn sha1_schedule0(
    words_0_3: [u32; 4],
    words_4_7: [u32; 4],
    words_8_11: [u32; 4],
) -> [u32; 4] {
    [
        words_0_3[0] ^ words_0_3[2] ^ words_8_11[0],
        words_0_3[1] ^ words_0_3[3] ^ words_8_11[1],
        words_0_3[2] ^ words_4_7[0] ^ words_8_11[2],
        words_0_3[3] ^ words_4_7[1] ^ words_8_11[3],
    ]
}

pub(crate) fn sha1_schedule1(words_0_3: [u32; 4], words_4_7: [u32; 4]) -> [u32; 4] {
    let mut result = [0u32; 4];
    result[0] = (words_0_3[0] ^ words_4_7[1]).rotate_left(1);
    result[1] = (words_0_3[1] ^ words_4_7[2]).rotate_left(1);
    result[2] = (words_0_3[2] ^ words_4_7[3]).rotate_left(1);
    result[3] = (words_0_3[3] ^ result[0]).rotate_left(1);
    result
}

pub(crate) fn sha1_fixed_rotate(source: [u32; 4]) -> [u32; 4] {
    [source[0].rotate_right(2), 0, 0, 0]
}

/// Execute SHA256SU0 over four 32-bit lanes.
pub(crate) fn sha256_schedule0(words_0_3: [u32; 4], words_4_7: [u32; 4]) -> [u32; 4] {
    let following = [words_0_3[1], words_0_3[2], words_0_3[3], words_4_7[0]];
    std::array::from_fn(|lane| words_0_3[lane].wrapping_add(small_sigma0(following[lane])))
}

/// Execute SHA256SU1 over four 32-bit lanes.
///
/// Lanes 2 and 3 depend on the newly generated lanes 0 and 1. Keeping those
/// dependencies explicit prevents this instruction from being mistaken for
/// an ordinary lane-wise SIMD operation.
pub(crate) fn sha256_schedule1(
    words_0_3: [u32; 4],
    words_4_7: [u32; 4],
    words_8_11: [u32; 4],
) -> [u32; 4] {
    let mut result = [0u32; 4];
    result[0] = words_0_3[0]
        .wrapping_add(small_sigma1(words_8_11[2]))
        .wrapping_add(words_4_7[1]);
    result[1] = words_0_3[1]
        .wrapping_add(small_sigma1(words_8_11[3]))
        .wrapping_add(words_4_7[2]);
    result[2] = words_0_3[2]
        .wrapping_add(small_sigma1(result[0]))
        .wrapping_add(words_4_7[3]);
    result[3] = words_0_3[3]
        .wrapping_add(small_sigma1(result[1]))
        .wrapping_add(words_8_11[0]);
    result
}

pub(crate) fn words_from_u64x2(lo: u64, hi: u64) -> [u32; 4] {
    [lo as u32, (lo >> 32) as u32, hi as u32, (hi >> 32) as u32]
}

pub(crate) fn words_to_u64x2(words: [u32; 4]) -> (u64, u64) {
    (
        words[0] as u64 | ((words[1] as u64) << 32),
        words[2] as u64 | ((words[3] as u64) << 32),
    )
}

pub(crate) fn aes_round(mut state: [u8; 16], key: [u8; 16], decrypt: bool) -> [u8; 16] {
    for (value, round_key) in state.iter_mut().zip(key) {
        *value ^= round_key;
        *value = if decrypt {
            aes_inverse_sbox(*value)
        } else {
            aes_sbox(*value)
        };
    }
    aes_shift_rows(state, decrypt)
}

pub(crate) fn aes_mix_columns(input: [u8; 16], inverse: bool) -> [u8; 16] {
    let mut output = [0u8; 16];
    for column in 0..4 {
        let offset = column * 4;
        let a0 = input[offset];
        let a1 = input[offset + 1];
        let a2 = input[offset + 2];
        let a3 = input[offset + 3];
        if inverse {
            output[offset] =
                gf_mul(a0, 0x0e) ^ gf_mul(a1, 0x0b) ^ gf_mul(a2, 0x0d) ^ gf_mul(a3, 0x09);
            output[offset + 1] =
                gf_mul(a0, 0x09) ^ gf_mul(a1, 0x0e) ^ gf_mul(a2, 0x0b) ^ gf_mul(a3, 0x0d);
            output[offset + 2] =
                gf_mul(a0, 0x0d) ^ gf_mul(a1, 0x09) ^ gf_mul(a2, 0x0e) ^ gf_mul(a3, 0x0b);
            output[offset + 3] =
                gf_mul(a0, 0x0b) ^ gf_mul(a1, 0x0d) ^ gf_mul(a2, 0x09) ^ gf_mul(a3, 0x0e);
        } else {
            output[offset] = gf_mul(a0, 2) ^ gf_mul(a1, 3) ^ a2 ^ a3;
            output[offset + 1] = a0 ^ gf_mul(a1, 2) ^ gf_mul(a2, 3) ^ a3;
            output[offset + 2] = a0 ^ a1 ^ gf_mul(a2, 2) ^ gf_mul(a3, 3);
            output[offset + 3] = gf_mul(a0, 3) ^ a1 ^ a2 ^ gf_mul(a3, 2);
        }
    }
    output
}

pub(crate) fn bytes_from_u64x2(lo: u64, hi: u64) -> [u8; 16] {
    let mut bytes = [0u8; 16];
    bytes[..8].copy_from_slice(&lo.to_le_bytes());
    bytes[8..].copy_from_slice(&hi.to_le_bytes());
    bytes
}

pub(crate) fn bytes_to_u64x2(bytes: [u8; 16]) -> (u64, u64) {
    (
        u64::from_le_bytes(bytes[..8].try_into().unwrap()),
        u64::from_le_bytes(bytes[8..].try_into().unwrap()),
    )
}

fn aes_shift_rows(input: [u8; 16], inverse: bool) -> [u8; 16] {
    let mut output = [0u8; 16];
    for column in 0..4 {
        for row in 0..4 {
            let source_column = if inverse {
                (column + 4 - row) % 4
            } else {
                (column + row) % 4
            };
            output[column * 4 + row] = input[source_column * 4 + row];
        }
    }
    output
}

fn aes_sbox(value: u8) -> u8 {
    let inverse = if value == 0 { 0 } else { gf_pow(value, 254) };
    inverse
        ^ inverse.rotate_left(1)
        ^ inverse.rotate_left(2)
        ^ inverse.rotate_left(3)
        ^ inverse.rotate_left(4)
        ^ 0x63
}

fn aes_inverse_sbox(value: u8) -> u8 {
    let affine_inverse = value.rotate_left(1) ^ value.rotate_left(3) ^ value.rotate_left(6) ^ 0x05;
    if affine_inverse == 0 {
        0
    } else {
        gf_pow(affine_inverse, 254)
    }
}

fn gf_pow(mut value: u8, mut exponent: u16) -> u8 {
    let mut result = 1u8;
    while exponent != 0 {
        if exponent & 1 != 0 {
            result = gf_mul(result, value);
        }
        value = gf_mul(value, value);
        exponent >>= 1;
    }
    result
}

fn gf_mul(mut lhs: u8, mut rhs: u8) -> u8 {
    let mut result = 0u8;
    for _ in 0..8 {
        if rhs & 1 != 0 {
            result ^= lhs;
        }
        let high = lhs & 0x80 != 0;
        lhs <<= 1;
        if high {
            lhs ^= 0x1b;
        }
        rhs >>= 1;
    }
    result
}

fn choose(x: u32, y: u32, z: u32) -> u32 {
    (x & y) ^ (!x & z)
}

fn majority(x: u32, y: u32, z: u32) -> u32 {
    (x & y) ^ (x & z) ^ (y & z)
}

fn big_sigma0(value: u32) -> u32 {
    value.rotate_right(2) ^ value.rotate_right(13) ^ value.rotate_right(22)
}

fn big_sigma1(value: u32) -> u32 {
    value.rotate_right(6) ^ value.rotate_right(11) ^ value.rotate_right(25)
}

fn small_sigma0(value: u32) -> u32 {
    value.rotate_right(7) ^ value.rotate_right(18) ^ (value >> 3)
}

fn small_sigma1(value: u32) -> u32 {
    value.rotate_right(17) ^ value.rotate_right(19) ^ (value >> 10)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_hash_executes_four_dependent_compression_rounds() {
        let abcd = [0x6a09_e667, 0xbb67_ae85, 0x3c6e_f372, 0xa54f_f53a];
        let efgh = [0x510e_527f, 0x9b05_688c, 0x1f83_d9ab, 0x5be0_cd19];
        let wk = [0xa3ec_9318, 0x7137_4491, 0xb5c0_fbcf, 0xe9b5_dba5];

        assert_eq!(
            sha256_hash(abcd, efgh, wk),
            (
                [0xd550_f666, 0xc8c3_47a7, 0x5a6a_d9ad, 0x5d6a_ebcd],
                [0x24e0_0850, 0xf929_39eb, 0x78ce_7989, 0xfa2a_4622],
            )
        );
    }

    #[test]
    fn sha1_hash_executes_four_dependent_rounds_for_each_boolean_function() {
        let abcd = [0x6745_2301, 0xefcd_ab89, 0x98ba_dcfe, 0x1032_5476];
        let e = 0xc3d2_e1f0;
        let wk = [0xbbe4_dd19, 0x5a82_7999, 0x5a82_7999, 0x5a82_7999];
        assert_eq!(
            sha1_hash(abcd, e, wk, Sha1HashFunction::Choose),
            [0xcdd8_e11b, 0xa139_0f08, 0x6264_14db, 0xc045_bf0c]
        );
        assert_eq!(
            sha1_hash(abcd, e, wk, Sha1HashFunction::Parity),
            [0x9e05_83aa, 0x3df5_f767, 0x78ba_6a81, 0xb3e8_508d]
        );
        assert_eq!(
            sha1_hash(abcd, e, wk, Sha1HashFunction::Majority),
            [0xe150_d70a, 0x7e08_a99a, 0x4261_efd4, 0xc045_bf0c]
        );
    }

    #[test]
    fn sha1_schedule_and_fixed_rotate_preserve_architectural_dependencies() {
        let words_0_3 = [0x0011_2233, 0x4455_6677, 0x8899_aabb, 0xccdd_eeff];
        let words_4_7 = [0x1021_3243, 0x5465_7687, 0x98a9_bacb, 0xdced_fe0f];
        let words_8_11 = [0x0f1e_2d3c, 0x4b5a_6978, 0x8796_a5b4, 0xc3d2_e1f0];
        assert_eq!(
            sha1_schedule0(words_0_3, words_4_7, words_8_11),
            [0x8796_a5b4, 0xc3d2_e1f0, 0x1f2e_3d4c, 0x5b6a_7988]
        );
        assert_eq!(
            sha1_schedule1(words_0_3, words_4_7),
            [0xa8e8_a968, 0xb9f9_b979, 0xa8e8_a968, 0xc86a_8f2e]
        );
        assert_eq!(
            sha1_fixed_rotate([0x1234_5678, u32::MAX, u32::MAX, u32::MAX]),
            [0x048d_159e, 0, 0, 0]
        );
    }

    #[test]
    fn sha256_schedule_updates_honor_cross_lane_dependencies() {
        let words_0_3 = [0x0011_2233, 0x4455_6677, 0x8899_aabb, 0xccdd_eeff];
        let words_4_7 = [0x1021_3243, 0x5465_7687, 0x98a9_bacb, 0xdced_fe0f];
        let words_8_11 = [0x0f1e_2d3c, 0x4b5a_6978, 0x8796_a5b4, 0xc3d2_e1f0];

        assert_eq!(
            sha256_schedule0(words_0_3, words_4_7),
            [0xbfb0_f94a, 0x5102_4a9b, 0x2657_9ff0, 0x9592_8f23]
        );
        assert_eq!(
            sha256_schedule1(words_0_3, words_4_7, words_8_11),
            [0xdac3_cf4a, 0x09f5_ae6d, 0x0402_2f94, 0x3ef5_74ea]
        );
    }

    #[test]
    fn sha256_word_conversion_preserves_architectural_lane_order() {
        let words = [0x0011_2233, 0x4455_6677, 0x8899_aabb, 0xccdd_eeff];
        let pair = words_to_u64x2(words);
        assert_eq!(pair, (0x4455_6677_0011_2233, 0xccdd_eeff_8899_aabb));
        assert_eq!(words_from_u64x2(pair.0, pair.1), words);
    }

    #[test]
    fn aes_primitives_match_standard_intermediate_states() {
        let state = [
            0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xaa, 0xbb, 0xcc, 0xdd,
            0xee, 0xff,
        ];
        let key = [
            0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0a, 0x0b, 0x0c, 0x0d,
            0x0e, 0x0f,
        ];
        assert_eq!(aes_sbox(0x53), 0xed);
        for value in 0..=u8::MAX {
            assert_eq!(aes_inverse_sbox(aes_sbox(value)), value);
        }
        assert_eq!(
            aes_round(state, key, false),
            [
                0x63, 0x53, 0xe0, 0x8c, 0x09, 0x60, 0xe1, 0x04, 0xcd, 0x70, 0xb7, 0x51, 0xba, 0xca,
                0xd0, 0xe7,
            ]
        );
        assert_eq!(aes_mix_columns(aes_mix_columns(state, false), true), state);
    }
}
