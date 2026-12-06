use std::collections::BTreeMap;

use super::st_json::{JsonParser, JsonValue};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum DType {
    F32,
    F16,
    BF16,
    I64,
    I32,
    Bool,
}

impl DType {
    fn byte_size(self) -> usize {
        match self {
            DType::F32 => 4,
            DType::F16 | DType::BF16 => 2,
            DType::I64 => 8,
            DType::I32 => 4,
            DType::Bool => 1,
        }
    }

    fn parse(s: &str) -> Result<Self, String> {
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

pub(super) struct TensorView<'a> {
    pub(super) dtype: DType,
    pub(super) shape: Vec<usize>,
    pub(super) data: &'a [u8],
}

impl<'a> TensorView<'a> {
    pub(super) fn to_f32_vec(&self) -> Result<Vec<f32>, String> {
        let count = checked_numel(&self.shape)?;
        let expected = count
            .checked_mul(self.dtype.byte_size())
            .ok_or_else(|| "tensor byte size overflow".to_string())?;
        if self.data.len() != expected {
            return Err(format!(
                "tensor byte length mismatch: expected {expected}, got {}",
                self.data.len()
            ));
        }
        let mut out = Vec::with_capacity(count);
        match self.dtype {
            DType::F32 => {
                for chunk in self.data.chunks_exact(4) {
                    out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
                }
            }
            DType::F16 => {
                for chunk in self.data.chunks_exact(2) {
                    out.push(f16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]])));
                }
            }
            DType::BF16 => {
                for chunk in self.data.chunks_exact(2) {
                    out.push(bf16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]])));
                }
            }
            DType::I64 | DType::I32 | DType::Bool => {
                return Err("cannot decode integer/bool safetensors tensor as f32".to_string());
            }
        }
        Ok(out)
    }

    pub(super) fn to_i64_vec(&self) -> Result<Vec<i64>, String> {
        let count = checked_numel(&self.shape)?;
        let expected = count
            .checked_mul(self.dtype.byte_size())
            .ok_or_else(|| "tensor byte size overflow".to_string())?;
        if self.data.len() != expected {
            return Err(format!(
                "tensor byte length mismatch: expected {expected}, got {}",
                self.data.len()
            ));
        }
        let mut out = Vec::with_capacity(count);
        match self.dtype {
            DType::I64 => {
                for chunk in self.data.chunks_exact(8) {
                    out.push(i64::from_le_bytes(chunk.try_into().unwrap()));
                }
            }
            DType::I32 => {
                for chunk in self.data.chunks_exact(4) {
                    out.push(i32::from_le_bytes(chunk.try_into().unwrap()) as i64);
                }
            }
            _ => return Err("cannot decode non-integer tensor as i64".to_string()),
        }
        Ok(out)
    }

    pub(super) fn to_bool_vec(&self) -> Result<Vec<bool>, String> {
        let count = checked_numel(&self.shape)?;
        if self.dtype != DType::Bool || self.data.len() != count {
            return Err("expected BOOL tensor with matching element count".to_string());
        }
        Ok(self.data.iter().map(|&b| b != 0).collect())
    }
}

fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) as u32) << 31;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let mant = (bits & 0x03FF) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut m = mant;
        let mut f32_exp = 113u32;
        while (m & 0x0400) == 0 {
            m <<= 1;
            f32_exp -= 1;
        }
        return f32::from_bits(sign | (f32_exp << 23) | ((m & 0x03FF) << 13));
    }
    if exp == 31 {
        return if mant == 0 {
            f32::from_bits(sign | 0x7F80_0000)
        } else {
            f32::from_bits(sign | 0x7FC0_0000 | (mant << 13))
        };
    }
    f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
}

pub(super) fn serialize_f32(tensors: &[(&str, &[usize], &[f32])]) -> Result<Vec<u8>, String> {
    let mut ordered: BTreeMap<&str, (&[usize], &[f32])> = BTreeMap::new();
    for &(name, shape, values) in tensors {
        let numel = checked_numel(shape)?;
        if values.len() != numel {
            return Err(format!(
                "tensor '{name}' length mismatch: expected {numel}, got {}",
                values.len()
            ));
        }
        if ordered.insert(name, (shape, values)).is_some() {
            return Err(format!("duplicate tensor name '{name}'"));
        }
    }

    let mut header = String::from("{");
    let mut offset = 0usize;
    for (idx, (name, (shape, values))) in ordered.iter().enumerate() {
        if idx > 0 {
            header.push(',');
        }
        let byte_len = values.len() * 4;
        let end = offset
            .checked_add(byte_len)
            .ok_or_else(|| "safetensors payload overflow".to_string())?;
        push_json_string(&mut header, name);
        header.push_str(":{\"dtype\":\"F32\",\"shape\":[");
        for (s_idx, dim) in shape.iter().enumerate() {
            if s_idx > 0 {
                header.push(',');
            }
            header.push_str(&dim.to_string());
        }
        header.push_str("],\"data_offsets\":[");
        header.push_str(&offset.to_string());
        header.push(',');
        header.push_str(&end.to_string());
        header.push_str("]}");
        offset = end;
    }
    header.push('}');
    let pad = (8 - (header.len() % 8)) % 8;
    for _ in 0..pad {
        header.push(' ');
    }

    let header_bytes = header.as_bytes();
    let mut out = Vec::with_capacity(8 + header_bytes.len() + offset);
    out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(header_bytes);
    for (_, (_, values)) in ordered {
        for &v in values {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    Ok(out)
}

pub(super) fn deserialize(bytes: &[u8]) -> Result<BTreeMap<String, TensorView<'_>>, String> {
    if bytes.len() < 8 {
        return Err("safetensors buffer shorter than 8-byte header length".to_string());
    }
    let len_bytes: [u8; 8] = bytes[..8]
        .try_into()
        .map_err(|_| "failed to read safetensors header length".to_string())?;
    let header_len = usize::try_from(u64::from_le_bytes(len_bytes))
        .map_err(|_| "safetensors header length exceeds usize".to_string())?;
    let header_end = 8usize
        .checked_add(header_len)
        .ok_or_else(|| "safetensors header end overflow".to_string())?;
    if header_end > bytes.len() {
        return Err("safetensors header length exceeds file size".to_string());
    }
    let header_str = std::str::from_utf8(&bytes[8..header_end])
        .map_err(|e| format!("invalid UTF-8 in safetensors header: {e}"))?;
    let data = &bytes[header_end..];

    let mut parser = JsonParser::new(header_str);
    let root = parser.parse_value(0)?;
    parser.skip_ws();
    if !parser.is_eof() {
        return Err("trailing data after safetensors JSON header".to_string());
    }
    let entries = match root {
        JsonValue::Object(entries) => entries,
        _ => return Err("safetensors header root must be a JSON object".to_string()),
    };

    let mut out = BTreeMap::new();
    let mut intervals: Vec<(usize, usize)> = Vec::new();
    for (name, val) in entries {
        if name == "__metadata__" {
            continue;
        }
        if out.contains_key(&name) {
            return Err(format!("duplicate tensor key '{name}'"));
        }
        let obj = match val {
            JsonValue::Object(fields) => fields,
            _ => return Err(format!("tensor '{name}' metadata must be an object")),
        };
        let mut dtype_opt = None;
        let mut shape_opt = None;
        let mut offsets_opt = None;
        for (k, v) in obj {
            match k.as_str() {
                "dtype" => {
                    let s = v
                        .as_str()
                        .ok_or_else(|| format!("tensor '{name}' dtype must be a string"))?;
                    dtype_opt = Some(DType::parse(s)?);
                }
                "shape" => {
                    let arr = v
                        .as_array()
                        .ok_or_else(|| format!("tensor '{name}' shape must be an array"))?;
                    let mut shape = Vec::with_capacity(arr.len());
                    for item in arr {
                        shape.push(item.as_usize().ok_or_else(|| {
                            format!("tensor '{name}' shape dims must be non-negative integers")
                        })?);
                    }
                    shape_opt = Some(shape);
                }
                "data_offsets" => {
                    let arr = v.as_array().ok_or_else(|| {
                        format!("tensor '{name}' data_offsets must be an array")
                    })?;
                    if arr.len() != 2 {
                        return Err(format!(
                            "tensor '{name}' data_offsets must have 2 elements"
                        ));
                    }
                    let start = arr[0].as_usize().ok_or_else(|| {
                        format!("tensor '{name}' data_offsets[0] must be non-negative integer")
                    })?;
                    let end = arr[1].as_usize().ok_or_else(|| {
                        format!("tensor '{name}' data_offsets[1] must be non-negative integer")
                    })?;
                    offsets_opt = Some((start, end));
                }
                _ => {}
            }
        }
        let dtype = dtype_opt.ok_or_else(|| format!("tensor '{name}' missing dtype"))?;
        let shape = shape_opt.ok_or_else(|| format!("tensor '{name}' missing shape"))?;
        let (start, end) =
            offsets_opt.ok_or_else(|| format!("tensor '{name}' missing data_offsets"))?;
        if start > end || end > data.len() {
            return Err(format!("tensor '{name}' data_offsets [{start}, {end}] out of bounds"));
        }
        let expected = checked_numel(&shape)?
            .checked_mul(dtype.byte_size())
            .ok_or_else(|| format!("tensor '{name}' size overflow"))?;
        if end - start != expected {
            return Err(format!("tensor '{name}' byte span mismatch"));
        }
        intervals.push((start, end));
        out.insert(
            name,
            TensorView {
                dtype,
                shape,
                data: &data[start..end],
            },
        );
    }
    intervals.sort_unstable();
    for pair in intervals.windows(2) {
        if pair[0].1 > pair[1].0 {
            return Err("overlapping safetensors data offsets".to_string());
        }
    }
    Ok(out)
}

pub(super) fn take_f32(
    tensors: &BTreeMap<String, TensorView<'_>>,
    name: &str,
    expected_shape: &[usize],
) -> Result<Vec<f32>, String> {
    let view = tensors
        .get(name)
        .ok_or_else(|| format!("missing required tensor '{name}'"))?;
    if view.shape.as_slice() != expected_shape {
        return Err(format!(
            "tensor '{name}' shape mismatch: expected {expected_shape:?}, got {:?}",
            view.shape
        ));
    }
    view.to_f32_vec()
}

fn checked_numel(shape: &[usize]) -> Result<usize, String> {
    let mut prod = 1usize;
    for &d in shape {
        prod = prod
            .checked_mul(d)
            .ok_or_else(|| "tensor shape overflow".to_string())?;
    }
    Ok(prod)
}

fn push_json_string(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                use std::fmt::Write as _;
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}
