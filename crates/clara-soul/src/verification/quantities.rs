use super::dates::extract_date_byte_spans;

/// Canonical physical/numeric dimension for parsed quantities.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum QuantityDimension {
    StorageBytes,
    TimeSeconds,
    FrequencyHz,
    Percent,
    Dimensionless,
    Custom(String),
}

/// Parsed quantity normalized into canonical base units for its [`QuantityDimension`].
#[derive(Debug, Clone, PartialEq)]
pub struct CanonicalQuantity {
    pub value: f64,
    pub dimension: QuantityDimension,
    pub raw: String,
}

/// Parses a single numeric quantity + optional unit into a [`CanonicalQuantity`].
///
/// Storage units (`B`, `KB`, `MB`, `GB`, `TB`, `KiB`, `MiB`, `GiB`, `TiB`) normalize to bytes
/// using binary powers of 1024 so `16384 MB == 16 GB`. Time units (`ns`, `us`, `ms`, `s`, `min`,
/// `h`) normalize to seconds; frequency units (`Hz`, `kHz`, `MHz`, `GHz`) normalize to Hz;
/// percentages preserve their percent value; bare numbers become [`QuantityDimension::Dimensionless`].
pub fn parse_quantity(input: &str) -> Option<CanonicalQuantity> {
    let trimmed = input.trim();
    if trimmed.is_empty() {
        return None;
    }
    let (num_val, consumed) = parse_leading_number(trimmed)?;
    let rest = trimmed[consumed..].trim();
    if rest.is_empty() {
        return Some(CanonicalQuantity {
            value: num_val,
            dimension: QuantityDimension::Dimensionless,
            raw: trimmed.to_string(),
        });
    }
    // Reject trailing unrelated prose if more than one unit word remains in a standalone parse.
    let unit_token = rest.trim_end_matches(['.', ',', ';', ':', ')', ']']);
    if unit_token.is_empty() || unit_token.contains(char::is_whitespace) {
        return None;
    }
    let (dim, scale) = normalize_unit(unit_token);
    let canonical = num_val * scale;
    if !canonical.is_finite() {
        return None;
    }
    Some(CanonicalQuantity {
        value: canonical,
        dimension: dim,
        raw: trimmed.to_string(),
    })
}

/// Compares two [`CanonicalQuantity`] values within floating-point tolerance.
pub fn quantities_match(a: &CanonicalQuantity, b: &CanonicalQuantity) -> bool {
    if a.dimension != b.dimension {
        return false;
    }
    let diff = (a.value - b.value).abs();
    let scale = a.value.abs().max(b.value.abs()).max(1.0);
    diff <= 1e-9 + 1e-5 * scale
}

/// Extracts all structured quantities from free-form evidence text, skipping date spans
/// and identifier-embedded digits (e.g. `v2`, `sha256`).
pub fn extract_quantities_from_text(text: &str) -> Vec<CanonicalQuantity> {
    let date_spans = extract_date_byte_spans(text);
    let mut out = Vec::new();
    let bytes = text.as_bytes();
    let mut i = 0usize;

    while i < bytes.len() {
        if date_spans.iter().any(|&(s, e)| i >= s && i < e) {
            i += 1;
            continue;
        }
        // Check valid start boundary before a number (or leading '-' / '+').
        let ch = bytes[i];
        let is_num_start = ch.is_ascii_digit()
            || ((ch == b'-' || ch == b'+')
                && i + 1 < bytes.len()
                && bytes[i + 1].is_ascii_digit());
        if !is_num_start {
            i += 1;
            continue;
        }
        if i > 0 {
            let prev = bytes[i - 1];
            let valid_boundary = prev >= 0x80
                || prev.is_ascii_whitespace()
                || matches!(
                    prev,
                    b'(' | b'[' | b'{' | b'=' | b':' | b',' | b'$' | b'>' | b'<' | b'"' | b'\'' | b'`' | b'~'
                );
            if !valid_boundary {
                i += 1;
                continue;
            }
        }

        if let Some((num_val, num_len)) = parse_leading_number(&text[i..]) {
            let after_num = i + num_len;
            // Skip dotted version triples like 1.2.3 or IP fragments.
            if after_num < bytes.len()
                && bytes[after_num] == b'.'
                && after_num + 1 < bytes.len()
                && bytes[after_num + 1].is_ascii_digit()
            {
                i = after_num + 1;
                continue;
            }
            // Skip numbers immediately attached to '-' followed by alphanumeric (e.g. 5060-Ti).
            if after_num < bytes.len()
                && bytes[after_num] == b'-'
                && after_num + 1 < bytes.len()
                && bytes[after_num + 1].is_ascii_alphanumeric()
            {
                i = after_num + 1;
                continue;
            }

            // Look for an optional unit token after optional horizontal whitespace.
            let mut ws_end = after_num;
            while ws_end < bytes.len() && (bytes[ws_end] == b' ' || bytes[ws_end] == b'\t') {
                ws_end += 1;
            }

            let mut unit_end = ws_end;
            for (rel_idx, c) in text[ws_end..].char_indices() {
                if c.is_ascii_alphanumeric() || matches!(c, '%' | 'µ' | 'μ') {
                    unit_end = ws_end + rel_idx + c.len_utf8();
                } else {
                    break;
                }
            }

            if unit_end > ws_end {
                let unit_str = &text[ws_end..unit_end];
                if is_known_unit(unit_str) {
                    let (dim, scale) = normalize_unit(unit_str);
                    let val = num_val * scale;
                    if val.is_finite() {
                        out.push(CanonicalQuantity {
                            value: val,
                            dimension: dim,
                            raw: text[i..unit_end].to_string(),
                        });
                    }
                    i = unit_end;
                    continue;
                }
                // Non-dimensional unit word (e.g. "16 cores"): emit both Custom("cores") and Dimensionless(16).
                out.push(CanonicalQuantity {
                    value: num_val,
                    dimension: QuantityDimension::Custom(unit_str.to_lowercase()),
                    raw: text[i..unit_end].to_string(),
                });
                out.push(CanonicalQuantity {
                    value: num_val,
                    dimension: QuantityDimension::Dimensionless,
                    raw: text[i..after_num].to_string(),
                });
                i = after_num;
                continue;
            }

            out.push(CanonicalQuantity {
                value: num_val,
                dimension: QuantityDimension::Dimensionless,
                raw: text[i..after_num].to_string(),
            });
            i = after_num;
        } else {
            i += 1;
        }
    }

    out
}

fn parse_leading_number(s: &str) -> Option<(f64, usize)> {
    let bytes = s.as_bytes();
    let mut idx = 0usize;
    if idx < bytes.len() && (bytes[idx] == b'+' || bytes[idx] == b'-') {
        idx += 1;
    }
    let int_start = idx;
    let mut saw_digit = false;
    let mut clean = String::new();
    if idx > 0 && bytes[0] == b'-' {
        clean.push('-');
    }

    while idx < bytes.len() {
        let b = bytes[idx];
        if b.is_ascii_digit() {
            saw_digit = true;
            clean.push(b as char);
            idx += 1;
        } else if b == b','
            && idx > int_start
            && idx + 3 < bytes.len()
            && bytes[idx + 1].is_ascii_digit()
            && bytes[idx + 2].is_ascii_digit()
            && bytes[idx + 3].is_ascii_digit()
            && (idx + 4 >= bytes.len() || !bytes[idx + 4].is_ascii_digit())
        {
            // Thousand-separator comma (e.g. 16,384)
            idx += 1;
        } else {
            break;
        }
    }

    if !saw_digit {
        return None;
    }

    if idx + 1 < bytes.len() && bytes[idx] == b'.' && bytes[idx + 1].is_ascii_digit() {
        clean.push('.');
        idx += 1;
        while idx < bytes.len() && bytes[idx].is_ascii_digit() {
            clean.push(bytes[idx] as char);
            idx += 1;
        }
    }

    let val: f64 = clean.parse().ok()?;
    if !val.is_finite() {
        return None;
    }
    Some((val, idx))
}

fn is_known_unit(unit: &str) -> bool {
    !matches!(normalize_unit(unit).0, QuantityDimension::Custom(_))
}

fn normalize_unit(unit: &str) -> (QuantityDimension, f64) {
    const KIB: f64 = 1024.0;
    const MIB: f64 = 1024.0 * 1024.0;
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    const TIB: f64 = 1024.0 * 1024.0 * 1024.0 * 1024.0;

    match unit.to_lowercase().as_str() {
        // Storage / Memory (binary powers so 16384 MB == 16 GB)
        "b" | "byte" | "bytes" => (QuantityDimension::StorageBytes, 1.0),
        "kb" | "kib" | "kilobyte" | "kilobytes" | "kibibyte" | "kibibytes" => {
            (QuantityDimension::StorageBytes, KIB)
        }
        "mb" | "mib" | "megabyte" | "megabytes" | "mebibyte" | "mebibytes" => {
            (QuantityDimension::StorageBytes, MIB)
        }
        "gb" | "gib" | "gigabyte" | "gigabytes" | "gibibyte" | "gibibytes" => {
            (QuantityDimension::StorageBytes, GIB)
        }
        "tb" | "tib" | "terabyte" | "terabytes" | "tebibyte" | "tebibytes" => {
            (QuantityDimension::StorageBytes, TIB)
        }

        // Time
        "ns" | "nanosecond" | "nanoseconds" => (QuantityDimension::TimeSeconds, 1e-9),
        "us" | "µs" | "μs" | "microsecond" | "microseconds" => {
            (QuantityDimension::TimeSeconds, 1e-6)
        }
        "ms" | "millisecond" | "milliseconds" => (QuantityDimension::TimeSeconds, 1e-3),
        "s" | "sec" | "secs" | "second" | "seconds" => (QuantityDimension::TimeSeconds, 1.0),
        "min" | "mins" | "minute" | "minutes" => (QuantityDimension::TimeSeconds, 60.0),
        "h" | "hr" | "hrs" | "hour" | "hours" => (QuantityDimension::TimeSeconds, 3600.0),

        // Frequency
        "hz" | "hertz" => (QuantityDimension::FrequencyHz, 1.0),
        "khz" | "kilohertz" => (QuantityDimension::FrequencyHz, 1e3),
        "mhz" | "megahertz" => (QuantityDimension::FrequencyHz, 1e6),
        "ghz" | "gigahertz" => (QuantityDimension::FrequencyHz, 1e9),

        // Percentages
        "%" | "percent" | "pct" => (QuantityDimension::Percent, 1.0),

        other => (QuantityDimension::Custom(other.to_string()), 1.0),
    }
}
