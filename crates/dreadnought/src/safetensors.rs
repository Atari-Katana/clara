//! Pure-Rust Safetensors F32/F16 parser and writer with zero external dependencies.

use std::collections::BTreeMap;

/// Supported tensor element data types.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DType {
    F32,
    F16,
}

impl DType {
    /// Returns the number of bytes per element.
    pub fn byte_size(self) -> usize {
        match self {
            DType::F32 => 4,
            DType::F16 => 2,
        }
    }

    /// Returns the canonical Safetensors dtype identifier.
    pub fn as_str(self) -> &'static str {
        match self {
            DType::F32 => "F32",
            DType::F16 => "F16",
        }
    }

    /// Parses a Safetensors dtype string (`"F32"` or `"F16"`).
    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "F32" => Ok(DType::F32),
            "F16" => Ok(DType::F16),
            other => Err(format!("unsupported safetensors dtype '{other}'")),
        }
    }
}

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

    /// Decodes the tensor payload into a `Vec<f32>` (converting F16 -> F32 when needed).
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
        }
        Ok(out)
    }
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

#[derive(Debug)]
enum JsonValue {
    Null,
    Bool,
    Uint(u64),
    OtherNumber,
    Str(String),
    Array(Vec<JsonValue>),
    Object(Vec<(String, JsonValue)>),
}

impl JsonValue {
    fn as_str(&self) -> Option<&str> {
        match self {
            JsonValue::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    fn as_array(&self) -> Option<&[JsonValue]> {
        match self {
            JsonValue::Array(a) => Some(a.as_slice()),
            _ => None,
        }
    }

    fn as_usize(&self) -> Option<usize> {
        match self {
            JsonValue::Uint(v) => usize::try_from(*v).ok(),
            _ => None,
        }
    }
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn new(s: &'a str) -> Self {
        Self {
            bytes: s.as_bytes(),
            pos: 0,
        }
    }

    fn is_eof(&self) -> bool {
        self.pos >= self.bytes.len()
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn skip_ws(&mut self) {
        while let Some(b) = self.peek() {
            if matches!(b, b' ' | b'\n' | b'\r' | b'\t') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn expect_byte(&mut self, expected: u8) -> Result<(), String> {
        match self.peek() {
            Some(b) if b == expected => {
                self.pos += 1;
                Ok(())
            }
            Some(b) => Err(format!(
                "JSON parse error at byte {}: expected '{}', found '{}'",
                self.pos, expected as char, b as char
            )),
            None => Err(format!(
                "JSON parse error at EOF: expected '{}'",
                expected as char
            )),
        }
    }

    fn parse_value(&mut self, depth: usize) -> Result<JsonValue, String> {
        if depth > 64 {
            return Err("JSON nesting depth exceeded".to_string());
        }
        self.skip_ws();
        let b = self
            .peek()
            .ok_or_else(|| "unexpected EOF while parsing JSON value".to_string())?;
        match b {
            b'{' => self.parse_object(depth + 1),
            b'[' => self.parse_array(depth + 1),
            b'"' => self.parse_string().map(JsonValue::Str),
            b't' => self.consume_literal(b"true", JsonValue::Bool),
            b'f' => self.consume_literal(b"false", JsonValue::Bool),
            b'n' => self.consume_literal(b"null", JsonValue::Null),
            b'-' | b'0'..=b'9' => self.parse_number(),
            other => Err(format!(
                "unexpected byte '{}' at position {} in JSON header",
                other as char, self.pos
            )),
        }
    }

    fn consume_literal(&mut self, lit: &[u8], val: JsonValue) -> Result<JsonValue, String> {
        if self.bytes.get(self.pos..self.pos + lit.len()) == Some(lit) {
            self.pos += lit.len();
            Ok(val)
        } else {
            Err(format!("invalid JSON literal at byte {}", self.pos))
        }
    }

    fn parse_object(&mut self, depth: usize) -> Result<JsonValue, String> {
        self.expect_byte(b'{')?;
        self.skip_ws();
        let mut entries = Vec::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonValue::Object(entries));
        }
        loop {
            self.skip_ws();
            let key = self.parse_string()?;
            self.skip_ws();
            self.expect_byte(b':')?;
            let val = self.parse_value(depth)?;
            entries.push((key, val));
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    break;
                }
                _ => return Err(format!("expected ',' or '}}' at byte {}", self.pos)),
            }
        }
        Ok(JsonValue::Object(entries))
    }

    fn parse_array(&mut self, depth: usize) -> Result<JsonValue, String> {
        self.expect_byte(b'[')?;
        self.skip_ws();
        let mut items = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonValue::Array(items));
        }
        loop {
            let val = self.parse_value(depth)?;
            items.push(val);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    break;
                }
                _ => return Err(format!("expected ',' or ']' at byte {}", self.pos)),
            }
        }
        Ok(JsonValue::Array(items))
    }

    fn parse_string(&mut self) -> Result<String, String> {
        self.expect_byte(b'"')?;
        let mut out = String::new();
        while let Some(b) = self.peek() {
            match b {
                b'"' => {
                    self.pos += 1;
                    return Ok(out);
                }
                b'\\' => {
                    self.pos += 1;
                    let esc = self
                        .peek()
                        .ok_or_else(|| "unterminated escape in JSON string".to_string())?;
                    self.pos += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{0008}'),
                        b'f' => out.push('\u{000C}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let code = self.parse_hex4()?;
                            if (0xD800..=0xDBFF).contains(&code) {
                                if self.bytes.get(self.pos..self.pos + 2) != Some(b"\\u") {
                                    return Err("unpaired high surrogate in JSON string".to_string());
                                }
                                self.pos += 2;
                                let low = self.parse_hex4()?;
                                if !(0xDC00..=0xDFFF).contains(&low) {
                                    return Err("invalid low surrogate in JSON string".to_string());
                                }
                                let combined = 0x10000
                                    + (((code as u32 - 0xD800) << 10) | (low as u32 - 0xDC00));
                                let ch = char::from_u32(combined)
                                    .ok_or_else(|| "invalid unicode codepoint".to_string())?;
                                out.push(ch);
                            } else {
                                let ch = char::from_u32(code as u32)
                                    .ok_or_else(|| "invalid unicode escape".to_string())?;
                                out.push(ch);
                            }
                        }
                        other => {
                            return Err(format!("invalid JSON escape '\\{}'", other as char));
                        }
                    }
                }
                0x00..=0x1F => {
                    return Err("unescaped control character in JSON string".to_string());
                }
                _ => {
                    let rest = std::str::from_utf8(&self.bytes[self.pos..])
                        .map_err(|_| "invalid UTF-8 in JSON string".to_string())?;
                    let ch = rest
                        .chars()
                        .next()
                        .ok_or_else(|| "unexpected EOF in JSON string".to_string())?;
                    out.push(ch);
                    self.pos += ch.len_utf8();
                }
            }
        }
        Err("unterminated JSON string".to_string())
    }

    fn parse_hex4(&mut self) -> Result<u16, String> {
        let slice = self
            .bytes
            .get(self.pos..self.pos + 4)
            .ok_or_else(|| "truncated \\uXXXX escape in JSON string".to_string())?;
        let hex = std::str::from_utf8(slice).map_err(|_| "invalid hex escape".to_string())?;
        let val = u16::from_str_radix(hex, 16)
            .map_err(|_| format!("invalid \\uXXXX hex digits '{hex}'"))?;
        self.pos += 4;
        Ok(val)
    }

    fn parse_number(&mut self) -> Result<JsonValue, String> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        let digit_start = self.pos;
        match self.peek() {
            Some(b'0') => self.pos += 1,
            Some(b'1'..=b'9') => {
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => return Err(format!("invalid JSON number at byte {start}")),
        }
        let mut is_uint = self.bytes[start] != b'-';
        if self.peek() == Some(b'.') {
            is_uint = false;
            self.pos += 1;
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(format!("invalid JSON fractional number at byte {start}"));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            is_uint = false;
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(format!("invalid JSON exponent at byte {start}"));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        if is_uint {
            let s = std::str::from_utf8(&self.bytes[digit_start..self.pos])
                .map_err(|_| "invalid UTF-8 in number".to_string())?;
            let val = s
                .parse::<u64>()
                .map_err(|_| format!("integer overflow parsing '{s}'"))?;
            Ok(JsonValue::Uint(val))
        } else {
            Ok(JsonValue::OtherNumber)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_f32_conversions_cover_normals_subnormals_and_specials() {
        // Exact powers of two & small integers
        for &(val, expected_bits) in &[
            (0.0f32, 0x0000u16),
            (-0.0f32, 0x8000u16),
            (1.0f32, 0x3C00u16),
            (-1.0f32, 0xBC00u16),
            (2.0f32, 0x4000u16),
            (0.5f32, 0x3800u16),
            (65504.0f32, 0x7BFFu16),
            (f32::INFINITY, 0x7C00u16),
            (f32::NEG_INFINITY, 0xFC00u16),
        ] {
            let bits = f32_to_f16(val);
            assert_eq!(bits, expected_bits, "f32_to_f16({val})");
            let back = f16_to_f32(bits);
            assert_eq!(back.to_bits(), val.to_bits(), "f16_to_f32(0x{bits:04x})");
        }

        // Smallest positive subnormal f16 = 2^-24
        let min_sub = f16_to_f32(0x0001);
        assert!((min_sub - 2.0f32.powi(-24)).abs() < 1e-12);
        assert_eq!(f32_to_f16(min_sub), 0x0001);

        // NaN preservation
        assert!(f16_to_f32(0x7E01).is_nan());
        assert!(f16_to_f32(f32_to_f16(f32::NAN)).is_nan());
    }

    #[test]
    fn safetensors_f32_and_f16_roundtrip_and_malformed_validation() {
        let w1 = vec![1.25f32, -0.5, 3.5, 0.0, -42.125, 0.00012207031];
        let w2_f16_bytes = f32_slice_to_f16_le_bytes(&[1.0, -2.0, 0.5, 0.25]);
        let w1_bytes = f32_slice_to_le_bytes(&w1);

        let bytes = serialize_safetensors([
            (
                "layer.0.weight",
                TensorView {
                    dtype: DType::F32,
                    shape: vec![2, 3],
                    data: &w1_bytes,
                },
            ),
            (
                "layer.0.half",
                TensorView {
                    dtype: DType::F16,
                    shape: vec![2, 2],
                    data: &w2_f16_bytes,
                },
            ),
        ])
        .unwrap();

        let parsed = deserialize_safetensors(&bytes).unwrap();
        assert_eq!(parsed.len(), 2);
        let t1 = parsed.get("layer.0.weight").unwrap();
        assert_eq!(t1.dtype, DType::F32);
        assert_eq!(t1.shape, vec![2, 3]);
        assert_eq!(t1.to_f32_vec().unwrap(), w1);

        let t2 = parsed.get("layer.0.half").unwrap();
        assert_eq!(t2.dtype, DType::F16);
        assert_eq!(t2.to_f32_vec().unwrap(), vec![1.0, -2.0, 0.5, 0.25]);

        // Test __metadata__ tolerance
        let meta_hdr = br#"{"__metadata__":{"format":"pt"},"x":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#;
        let mut with_meta = Vec::new();
        with_meta.extend_from_slice(&(meta_hdr.len() as u64).to_le_bytes());
        with_meta.extend_from_slice(meta_hdr);
        with_meta.extend_from_slice(&7.5f32.to_le_bytes());
        let parsed_meta = deserialize_safetensors(&with_meta).unwrap();
        assert_eq!(parsed_meta["x"].to_f32_vec().unwrap(), vec![7.5]);

        // Malformed inputs must return Err, never panic
        assert!(deserialize_safetensors(&[]).is_err());
        assert!(deserialize_safetensors(&[0u8; 7]).is_err());
        assert!(deserialize_safetensors(&u64::MAX.to_le_bytes()).is_err());

        // Truncated payload
        let truncated = &bytes[..bytes.len() - 1];
        assert!(deserialize_safetensors(truncated).is_err());

        // Unsupported dtype
        let bad_dtype = br#"{"x":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]}}  "#;
        let mut bad_buf = Vec::new();
        bad_buf.extend_from_slice(&(bad_dtype.len() as u64).to_le_bytes());
        bad_buf.extend_from_slice(bad_dtype);
        bad_buf.extend_from_slice(&[0u8; 2]);
        assert!(deserialize_safetensors(&bad_buf).is_err());

        // Out-of-bounds offset
        let oob_hdr = br#"{"x":{"dtype":"F32","shape":[1],"data_offsets":[0,999]}}"#;
        let mut oob_buf = Vec::new();
        oob_buf.extend_from_slice(&(oob_hdr.len() as u64).to_le_bytes());
        oob_buf.extend_from_slice(oob_hdr);
        oob_buf.extend_from_slice(&[0u8; 4]);
        assert!(deserialize_safetensors(&oob_buf).is_err());

        // Overlapping offsets
        let ov_hdr = br#"{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"b":{"dtype":"F32","shape":[1],"data_offsets":[2,6]}}"#;
        let mut ov_buf = Vec::new();
        ov_buf.extend_from_slice(&(ov_hdr.len() as u64).to_le_bytes());
        ov_buf.extend_from_slice(ov_hdr);
        ov_buf.extend_from_slice(&[0u8; 8]);
        assert!(deserialize_safetensors(&ov_buf).is_err());
    }
}
