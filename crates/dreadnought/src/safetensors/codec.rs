use std::collections::BTreeMap;

use super::dtype::{bf16_to_f32, f16_to_f32, f32_slice_to_le_bytes, DType};
use super::json::{JsonParser, JsonValue};

/// Borrowed view over a tensor stored inside a Safetensors payload.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorView<'a> {
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub data: &'a [u8],
}

impl<'a> TensorView<'a> {
    /// Returns the total element count (`shape` product), checking for overflow.
    pub fn numel(&self) -> Result<usize, String> {
        checked_numel(&self.shape)
    }

    /// Decodes the tensor payload into a `Vec<f32>` (converting F16 / BF16 -> F32 when needed).
    pub fn to_f32_vec(&self) -> Result<Vec<f32>, String> {
        let count = self.numel()?;
        let elem_bytes = self.dtype.byte_size();
        let expected_bytes = count
            .checked_mul(elem_bytes)
            .ok_or_else(|| "tensor byte length overflow".to_string())?;
        if self.data.len() != expected_bytes {
            return Err(format!(
                "tensor byte length mismatch: expected {expected_bytes}, got {}",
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
                    let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
                    out.push(f16_to_f32(bits));
                }
            }
            DType::BF16 => {
                for chunk in self.data.chunks_exact(2) {
                    let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
                    out.push(bf16_to_f32(bits));
                }
            }
            DType::I64 | DType::I32 | DType::Bool => {
                return Err(format!(
                    "cannot decode {} tensor as f32",
                    self.dtype.as_str()
                ));
            }
        }
        Ok(out)
    }

    /// Decodes an integer (`I64` or `I32`) tensor payload into `Vec<i64>`.
    pub fn to_i64_vec(&self) -> Result<Vec<i64>, String> {
        let count = self.numel()?;
        let expected_bytes = count
            .checked_mul(self.dtype.byte_size())
            .ok_or_else(|| "tensor byte length overflow".to_string())?;
        if self.data.len() != expected_bytes {
            return Err(format!(
                "tensor byte length mismatch: expected {expected_bytes}, got {}",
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
            other => {
                return Err(format!(
                    "cannot decode {} tensor as i64",
                    other.as_str()
                ));
            }
        }
        Ok(out)
    }

    /// Decodes a `BOOL` tensor payload into `Vec<bool>`.
    pub fn to_bool_vec(&self) -> Result<Vec<bool>, String> {
        let count = self.numel()?;
        let expected_bytes = count
            .checked_mul(self.dtype.byte_size())
            .ok_or_else(|| "tensor byte length overflow".to_string())?;
        if self.data.len() != expected_bytes {
            return Err(format!(
                "tensor byte length mismatch: expected {expected_bytes}, got {}",
                self.data.len()
            ));
        }
        match self.dtype {
            DType::Bool => Ok(self.data.iter().map(|&b| b != 0).collect()),
            other => Err(format!(
                "cannot decode {} tensor as bool",
                other.as_str()
            )),
        }
    }
}

/// Serializes an iterator of `(name, TensorView)` entries into Safetensors format.
pub fn serialize_safetensors<'a, I>(tensors: I) -> Result<Vec<u8>, String>
where
    I: IntoIterator<Item = (&'a str, TensorView<'a>)>,
{
    let mut ordered: BTreeMap<&'a str, TensorView<'a>> = BTreeMap::new();
    for (name, view) in tensors {
        if name == "__metadata__" {
            return Err("tensor name '__metadata__' is reserved".to_string());
        }
        if ordered.contains_key(name) {
            return Err(format!("duplicate tensor name '{name}'"));
        }
        let numel = view.numel()?;
        let expected_bytes = numel
            .checked_mul(view.dtype.byte_size())
            .ok_or_else(|| format!("byte length overflow for tensor '{name}'"))?;
        if view.data.len() != expected_bytes {
            return Err(format!(
                "tensor '{name}' byte length mismatch: expected {expected_bytes}, got {}",
                view.data.len()
            ));
        }
        ordered.insert(name, view);
    }

    let mut header = String::from("{");
    let mut offset = 0usize;
    let mut total_data_bytes = 0usize;
    for (idx, (name, view)) in ordered.iter().enumerate() {
        if idx > 0 {
            header.push(',');
        }
        let end = offset
            .checked_add(view.data.len())
            .ok_or_else(|| "total safetensors payload size overflow".to_string())?;

        push_json_string(&mut header, name);
        header.push_str(":{\"dtype\":\"");
        header.push_str(view.dtype.as_str());
        header.push_str("\",\"shape\":[");
        for (s_idx, dim) in view.shape.iter().enumerate() {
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
        total_data_bytes = end;
    }
    header.push('}');

    // Pad JSON header with spaces to 8-byte alignment per Safetensors specification.
    let pad = (8 - (header.len() % 8)) % 8;
    for _ in 0..pad {
        header.push(' ');
    }

    let header_bytes = header.as_bytes();
    let header_len = header_bytes.len() as u64;
    let mut out = Vec::with_capacity(8 + header_bytes.len() + total_data_bytes);
    out.extend_from_slice(&header_len.to_le_bytes());
    out.extend_from_slice(header_bytes);
    for view in ordered.values() {
        out.extend_from_slice(view.data);
    }
    Ok(out)
}

/// Convenience helper that serializes named `f32` slices directly as `F32` Safetensors bytes.
pub fn serialize_f32_safetensors(tensors: &[(&str, &[usize], &[f32])]) -> Result<Vec<u8>, String> {
    let mut encoded: Vec<(&str, Vec<usize>, Vec<u8>)> = Vec::with_capacity(tensors.len());
    for &(name, shape, values) in tensors {
        let numel = checked_numel(shape)?;
        if values.len() != numel {
            return Err(format!(
                "tensor '{name}' element count mismatch: shape requires {numel}, got {}",
                values.len()
            ));
        }
        encoded.push((name, shape.to_vec(), f32_slice_to_le_bytes(values)));
    }
    let views = encoded.iter().map(|(name, shape, bytes)| {
        (
            *name,
            TensorView {
                dtype: DType::F32,
                shape: shape.clone(),
                data: bytes.as_slice(),
            },
        )
    });
    serialize_safetensors(views)
}

/// Parses and validates a Safetensors byte buffer without panicking on malformed input.
pub fn deserialize_safetensors(bytes: &[u8]) -> Result<BTreeMap<String, TensorView<'_>>, String> {
    if bytes.len() < 8 {
        return Err("safetensors buffer shorter than 8-byte header length".to_string());
    }
    let len_bytes: [u8; 8] = bytes[..8]
        .try_into()
        .map_err(|_| "failed to read 8-byte safetensors header length".to_string())?;
    let header_len_u64 = u64::from_le_bytes(len_bytes);
    let header_len = usize::try_from(header_len_u64)
        .map_err(|_| "safetensors header length exceeds platform usize".to_string())?;
    let header_end = 8usize
        .checked_add(header_len)
        .ok_or_else(|| "safetensors header end overflow".to_string())?;
    if header_end > bytes.len() {
        return Err(format!(
            "safetensors header length {header_len} exceeds file size {}",
            bytes.len() - 8
        ));
    }

    let header_str = std::str::from_utf8(&bytes[8..header_end])
        .map_err(|e| format!("safetensors header is not valid UTF-8: {e}"))?;
    let data = &bytes[header_end..];

    let mut parser = JsonParser::new(header_str);
    let root = parser.parse_value(0)?;
    parser.skip_ws();
    if !parser.is_eof() {
        return Err("trailing characters after safetensors JSON header".to_string());
    }

    let entries = match root {
        JsonValue::Object(entries) => entries,
        _ => return Err("safetensors JSON header root must be an object".to_string()),
    };

    let mut tensors = BTreeMap::new();
    let mut intervals: Vec<(usize, usize)> = Vec::new();

    for (name, val) in entries {
        if name == "__metadata__" {
            continue;
        }
        if tensors.contains_key(&name) {
            return Err(format!("duplicate tensor key '{name}' in safetensors header"));
        }
        let obj = match val {
            JsonValue::Object(fields) => fields,
            _ => return Err(format!("tensor '{name}' metadata must be a JSON object")),
        };

        let mut dtype_opt: Option<DType> = None;
        let mut shape_opt: Option<Vec<usize>> = None;
        let mut offsets_opt: Option<(usize, usize)> = None;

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
                            format!("tensor '{name}' shape dimensions must be non-negative integers")
                        })?);
                    }
                    shape_opt = Some(shape);
                }
                "data_offsets" => {
                    let arr = v
                        .as_array()
                        .ok_or_else(|| format!("tensor '{name}' data_offsets must be an array"))?;
                    if arr.len() != 2 {
                        return Err(format!(
                            "tensor '{name}' data_offsets must have exactly 2 elements"
                        ));
                    }
                    let start = arr[0].as_usize().ok_or_else(|| {
                        format!("tensor '{name}' data_offsets[0] must be a non-negative integer")
                    })?;
                    let end = arr[1].as_usize().ok_or_else(|| {
                        format!("tensor '{name}' data_offsets[1] must be a non-negative integer")
                    })?;
                    offsets_opt = Some((start, end));
                }
                _ => {}
            }
        }

        let dtype = dtype_opt.ok_or_else(|| format!("tensor '{name}' missing 'dtype'"))?;
        let shape = shape_opt.ok_or_else(|| format!("tensor '{name}' missing 'shape'"))?;
        let (start, end) =
            offsets_opt.ok_or_else(|| format!("tensor '{name}' missing 'data_offsets'"))?;

        if start > end {
            return Err(format!(
                "tensor '{name}' has invalid data_offsets [{start}, {end}]"
            ));
        }
        if end > data.len() {
            return Err(format!(
                "tensor '{name}' data_offsets [{start}, {end}] out of bounds for payload length {}",
                data.len()
            ));
        }
        let numel = checked_numel(&shape)?;
        let expected_bytes = numel
            .checked_mul(dtype.byte_size())
            .ok_or_else(|| format!("tensor '{name}' byte size overflow"))?;
        if end - start != expected_bytes {
            return Err(format!(
                "tensor '{name}' byte span {} does not match shape {:?} * {:?}",
                end - start,
                shape,
                dtype
            ));
        }

        intervals.push((start, end));
        tensors.insert(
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
            return Err(format!(
                "overlapping safetensors data offsets: [{}, {}] and [{}, {}]",
                pair[0].0, pair[0].1, pair[1].0, pair[1].1
            ));
        }
    }

    Ok(tensors)
}

fn checked_numel(shape: &[usize]) -> Result<usize, String> {
    let mut prod = 1usize;
    for &dim in shape {
        prod = prod
            .checked_mul(dim)
            .ok_or_else(|| format!("tensor shape product overflow in {shape:?}"))?;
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
