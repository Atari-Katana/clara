/// Supported tensor element data types.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DType {
    F32,
    F16,
    BF16,
    I64,
    I32,
    Bool,
}

impl DType {
    /// Returns the number of bytes per element.
    pub fn byte_size(self) -> usize {
        match self {
            DType::F32 => 4,
            DType::F16 | DType::BF16 => 2,
            DType::I64 => 8,
            DType::I32 => 4,
            DType::Bool => 1,
        }
    }

    /// Returns the canonical Safetensors dtype identifier.
    pub fn as_str(self) -> &'static str {
        match self {
            DType::F32 => "F32",
            DType::F16 => "F16",
            DType::BF16 => "BF16",
            DType::I64 => "I64",
            DType::I32 => "I32",
            DType::Bool => "BOOL",
        }
    }

    /// Parses a Safetensors dtype string (`"F32"`, `"F16"`, `"BF16"`, `"I64"`, `"I32"`, or `"BOOL"`).
    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "F32" => Ok(DType::F32),
            "F16" => Ok(DType::F16),
            "BF16" => Ok(DType::BF16),
            "I64" => Ok(DType::I64),
            "I32" => Ok(DType::I32),
            "BOOL" => Ok(DType::Bool),
            other => Err(format!("unsupported safetensors dtype '{other}'")),
        }
    }
}

/// Converts a bfloat16 (`bf16`) bit pattern into `f32`.
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Converts an `f32` value into a `bf16` bit pattern using round-to-nearest-even.
pub fn f32_to_bf16(val: f32) -> u16 {
    let bits = val.to_bits();
    let exp = (bits >> 23) & 0xFF;
    let mant = bits & 0x007F_FFFF;
    if exp == 255 {
        if mant != 0 {
            // Preserve quiet NaN payload
            return ((bits >> 16) as u16) | 0x0040;
        }
        return (bits >> 16) as u16;
    }
    // Round-to-nearest-even across lower 16 bits
    let lsb = (bits >> 16) & 1;
    let rounding_bias = 0x7FFF + lsb;
    (bits.wrapping_add(rounding_bias) >> 16) as u16
}

/// Encodes an `f32` slice as little-endian `BF16` bytes.
pub fn f32_slice_to_bf16_le_bytes(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 2);
    for &v in values {
        out.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
    }
    out
}

/// Converts an IEEE-754 binary16 (`f16`) bit pattern into `f32`.
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) as u32) << 31;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let mant = (bits & 0x03FF) as u32;

    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        // Subnormal f16 -> normal f32
        let mut m = mant;
        let mut f32_exp = 113u32; // 127 - 15 + 1
        while (m & 0x0400) == 0 {
            m <<= 1;
            f32_exp -= 1;
        }
        let f32_mant = (m & 0x03FF) << 13;
        return f32::from_bits(sign | (f32_exp << 23) | f32_mant);
    }

    if exp == 31 {
        if mant == 0 {
            return f32::from_bits(sign | 0x7F80_0000);
        }
        return f32::from_bits(sign | 0x7FC0_0000 | (mant << 13));
    }

    let f32_exp = (exp + 112) << 23;
    let f32_mant = mant << 13;
    f32::from_bits(sign | f32_exp | f32_mant)
}

/// Converts an `f32` value into an IEEE-754 binary16 (`f16`) bit pattern using round-to-nearest-even.
pub fn f32_to_f16(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 31) as u16) << 15;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    if exp == 255 {
        if mant == 0 {
            return sign | 0x7C00;
        }
        return sign | 0x7E00 | ((mant >> 13) as u16).max(1);
    }

    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7C00;
    }
    if unbiased < -25 {
        return sign;
    }

    if unbiased < -14 {
        // Subnormal f16 (or rounded up to smallest normal)
        let shift = (-1 - unbiased) as u32; // 14..=24
        let full_mant = 0x0080_0000 | mant;
        let half = 1u32 << (shift - 1);
        let rem_mask = (1u32 << shift) - 1;
        let rem = full_mant & rem_mask;
        let mut q = full_mant >> shift;
        if rem > half || (rem == half && (q & 1) == 1) {
            q += 1;
        }
        return sign | (q as u16);
    }

    let mut h_exp = (unbiased + 15) as u32;
    let rem = mant & 0x1FFF;
    let mut h_mant = mant >> 13;
    if rem > 0x1000 || (rem == 0x1000 && (h_mant & 1) == 1) {
        h_mant += 1;
        if h_mant == 0x0400 {
            h_mant = 0;
            h_exp += 1;
        }
    }

    if h_exp >= 31 {
        sign | 0x7C00
    } else {
        sign | ((h_exp as u16) << 10) | (h_mant as u16)
    }
}

/// Encodes an `f32` slice as little-endian bytes for Safetensors `F32` storage.
pub fn f32_slice_to_le_bytes(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 4);
    for &v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

/// Encodes an `f32` slice as little-endian IEEE-754 `F16` bytes.
pub fn f32_slice_to_f16_le_bytes(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 2);
    for &v in values {
        out.extend_from_slice(&f32_to_f16(v).to_le_bytes());
    }
    out
}
