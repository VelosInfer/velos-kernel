//! OCP FP8 `e4m3` scalar codec — the encode/decode pair shared by the quantized
//! matmul (which decodes) and the [`quantize`](crate::ops::quant) op (which
//! encodes).
//!
//! `e4m3` is 1 sign bit, 4 exponent bits (bias 7), 3 mantissa bits. Unlike IEEE
//! binary formats it has **no infinities**: `S.1111.111` is the only NaN and the
//! largest finite magnitude is `S.1111.110` = `448`. Subnormals (exponent field
//! `0`) step by `2⁻⁹`; the smallest normal is `2⁻⁶`.
//!
//! The encoder rounds to nearest, ties to even, and **saturates** overflow to
//! ±448 (there is no infinity to overflow to) — matching CUDA's
//! `__nv_fp8_e4m3` under `__NV_SATFINITE`, so the CPU reference and the hand-
//! written CUDA kernel agree bit-for-bit.

/// Largest finite `e4m3` magnitude (`S.1111.110`).
pub(crate) const E4M3_MAX: f32 = 448.0;

/// Decodes one OCP `e4m3` byte to f32. `S.1111.111` is NaN; there are no
/// infinities.
pub(crate) fn fp8_e4m3_to_f32(byte: u8) -> f32 {
    let sign = if byte & 0x80 != 0 { -1.0 } else { 1.0 };
    let exp = ((byte >> 3) & 0x0F) as i32;
    let mant = (byte & 0x07) as f32;
    let mag = if exp == 0 {
        // Subnormal: no implicit leading 1, exponent fixed at 1 - bias.
        (mant / 8.0) * 2.0f32.powi(-6)
    } else if exp == 0x0F && mant as u8 == 0x07 {
        f32::NAN
    } else {
        (1.0 + mant / 8.0) * 2.0f32.powi(exp - 7)
    };
    sign * mag
}

/// Rounds `x / 2^shift` to the nearest integer, ties to even. Exact: operates on
/// the integer bits, so no float rounding creeps in. `shift == 0` is identity.
fn round_shift_ties_even(x: u64, shift: u32) -> u64 {
    if shift == 0 {
        return x;
    }
    if shift >= 64 {
        return 0; // `x / 2^shift` is < ½ for any 24-bit significand → rounds to 0
    }
    let quotient = x >> shift;
    let remainder = x & ((1u64 << shift) - 1);
    let half = 1u64 << (shift - 1);
    if remainder > half || (remainder == half && (quotient & 1) == 1) {
        quotient + 1
    } else {
        quotient
    }
}

/// Encodes an f32 to one OCP `e4m3` byte: round to nearest (ties to even),
/// saturate to ±448, NaN → `S.1111.111`. The inverse of
/// [`fp8_e4m3_to_f32`] on the representable grid.
pub(crate) fn f32_to_e4m3(x: f32) -> u8 {
    let bits = x.to_bits();
    let sign_bit = ((bits >> 31) as u8) << 7;

    if x.is_nan() {
        return sign_bit | 0x7F;
    }
    let a = f32::from_bits(bits & 0x7FFF_FFFF); // |x|, +inf preserved
    if a > E4M3_MAX {
        return sign_bit | 0x7E; // saturate (covers +inf): no infinity in e4m3
    }
    if a == 0.0 {
        return sign_bit; // ±0
    }

    // |x| as a normal f32: value = (2²³ + fman) · 2^(fexp − 23).
    let fexp = ((bits >> 23) & 0xFF) as i32 - 127; // unbiased exponent
    let fman = (bits & 0x7F_FFFF) as u64; // 23-bit mantissa, no implicit 1

    if fexp < -6 {
        // Below 2⁻⁶ → e4m3 subnormal: round to a multiple of 2⁻⁹, ties to even.
        // value / 2⁻⁹ = (2²³ + fman) / 2^(14 − fexp).
        let mant = round_shift_ties_even((1u64 << 23) + fman, (14 - fexp) as u32);
        // `mant == 8` lands exactly on the smallest normal, which byte 0x08
        // (exp field 1, mantissa 0) already encodes — so no special-casing.
        return sign_bit | (mant as u8);
    }

    // Normal: 3-bit mantissa = round(fman / 2²⁰), ties to even, in 0..=8.
    let mut mant = round_shift_ties_even(fman, 20);
    let mut e_field = fexp + 7;
    if mant == 8 {
        e_field += 1; // mantissa carried into the exponent
        mant = 0;
    }
    // Saturate anything that reached (or passed) the NaN slot to max finite.
    if e_field > 15 || (e_field == 15 && mant >= 7) {
        return sign_bit | 0x7E;
    }
    sign_bit | ((e_field as u8) << 3) | (mant as u8)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every byte that decodes to a finite value re-encodes to itself (the
    /// encoder is exact on the representable grid, and preserves the sign of
    /// zero). NaN bytes decode to NaN and re-encode to the canonical `0x7F`.
    #[test]
    fn round_trip_is_idempotent_on_the_grid() {
        for byte in 0u8..=255 {
            let v = fp8_e4m3_to_f32(byte);
            if v.is_nan() {
                // 0x7F / 0xFF are the only NaN encodings; the sign is preserved.
                assert!(byte & 0x7F == 0x7F, "unexpected NaN byte {byte:#04x}");
                assert_eq!(f32_to_e4m3(v) & 0x7F, 0x7F, "NaN must re-encode to a NaN byte");
                continue;
            }
            assert_eq!(f32_to_e4m3(v), byte, "byte {byte:#04x} (= {v}) did not round-trip");
        }
    }

    /// Values above the max finite saturate to ±448 rather than overflowing to a
    /// (nonexistent) infinity; +inf saturates too.
    #[test]
    fn saturates_overflow_to_max_finite() {
        assert_eq!(f32_to_e4m3(448.0), 0x7E);
        assert_eq!(f32_to_e4m3(449.0), 0x7E);
        assert_eq!(f32_to_e4m3(1.0e30), 0x7E);
        assert_eq!(f32_to_e4m3(f32::INFINITY), 0x7E);
        assert_eq!(f32_to_e4m3(-449.0), 0xFE);
        assert_eq!(f32_to_e4m3(f32::NEG_INFINITY), 0xFE);
    }

    /// NaN encodes to the canonical NaN byte, sign dropped.
    #[test]
    fn nan_encodes_to_canonical() {
        assert_eq!(f32_to_e4m3(f32::NAN), 0x7F);
    }

    /// A midpoint between two representable values rounds to the even mantissa.
    /// At exponent 0 the step is 2⁻³ = 0.125: 1.0625 sits exactly between
    /// 1.0 (mantissa 0, even) and 1.125 (mantissa 1, odd) → rounds to 1.0.
    #[test]
    fn ties_round_to_even() {
        // 1.0 = 0x38 (exp field 7, mantissa 0); 1.125 = 0x39.
        assert_eq!(f32_to_e4m3(1.0), 0x38);
        assert_eq!(f32_to_e4m3(1.125), 0x39);
        assert_eq!(f32_to_e4m3(1.0625), 0x38, "tie must round to the even mantissa (1.0)");
        // 1.1875 sits between 1.125 (odd) and 1.25 (mantissa 2, even) → 1.25.
        assert_eq!(f32_to_e4m3(1.25), 0x3A);
        assert_eq!(f32_to_e4m3(1.1875), 0x3A, "tie must round to the even mantissa (1.25)");
    }

    /// The smallest subnormal (2⁻⁹) and the subnormal→normal boundary encode as
    /// expected, and a value below half the smallest subnormal rounds to zero.
    #[test]
    fn subnormals_and_flush_to_zero() {
        let min_sub = 2f32.powi(-9);
        assert_eq!(f32_to_e4m3(min_sub), 0x01);
        assert_eq!(fp8_e4m3_to_f32(0x01), min_sub);
        // 2⁻⁶ is the smallest normal (exp field 1, mantissa 0).
        assert_eq!(f32_to_e4m3(2f32.powi(-6)), 0x08);
        // Below half a ULP of the smallest subnormal → flushes to zero.
        assert_eq!(f32_to_e4m3(2f32.powi(-11)), 0x00);
    }
}
