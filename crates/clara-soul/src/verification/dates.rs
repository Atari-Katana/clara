/// Validated calendar date in canonical `(year, month, day)` form.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CanonicalDate {
    pub year: i32,
    pub month: u8,
    pub day: u8,
}

/// Parsed date specification from a claim (exact date or year+month).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CanonicalDateSpec {
    Exact(CanonicalDate),
    YearMonth { year: i32, month: u8 },
}

/// Parses an ISO-8601 (`YYYY-MM-DD`, `YYYY/MM/DD`), `Month DD, YYYY`, `DD Mon YYYY`,
/// or `Month YYYY` date string into a [`CanonicalDateSpec`].
pub fn parse_canonical_date(input: &str) -> Option<CanonicalDateSpec> {
    let trimmed = input.trim().trim_end_matches(['.', ',', ';']);
    if trimmed.is_empty() {
        return None;
    }
    let extracted = extract_dates_with_spans(trimmed);
    if extracted.len() == 1 {
        let (s, e, date) = extracted[0];
        let remainder = trimmed[e..].trim();
        let prefix = trimmed[..s].trim();
        // Accept full-string date or ISO timestamp prefix like 2026-03-15T10:30:00Z
        if prefix.is_empty()
            && (remainder.is_empty()
                || remainder.starts_with('T')
                || remainder.starts_with('t'))
        {
            return Some(CanonicalDateSpec::Exact(date));
        }
    }

    // Support Month YYYY (e.g., "March 2026") or YYYY-MM (e.g., "2026-03")
    let tokens: Vec<&str> = trimmed.split_whitespace().collect();
    if tokens.len() == 2 {
        if let (Some(month), Some(year)) =
            (parse_month_name(tokens[0]), parse_4digit_year(tokens[1]))
        {
            return Some(CanonicalDateSpec::YearMonth { year, month });
        }
    }
    if trimmed.len() == 7 {
        let bytes = trimmed.as_bytes();
        if (bytes[4] == b'-' || bytes[4] == b'/')
            && bytes[..4].iter().all(|b| b.is_ascii_digit())
            && bytes[5..7].iter().all(|b| b.is_ascii_digit())
        {
            let year: i32 = trimmed[..4].parse().ok()?;
            let month: u8 = trimmed[5..7].parse().ok()?;
            if (1..=12).contains(&month) && (1000..=2999).contains(&year) {
                return Some(CanonicalDateSpec::YearMonth { year, month });
            }
        }
    }
    None
}

pub(super) fn extract_date_specs_from_text(text: &str) -> Vec<CanonicalDateSpec> {
    let mut specs: Vec<CanonicalDateSpec> = extract_dates_with_spans(text)
        .into_iter()
        .map(|(_, _, d)| CanonicalDateSpec::Exact(d))
        .collect();
    let spans = tokenize_with_spans(text);
    for idx in 0..spans.len() {
        let (_, _, tok0) = spans[idx];
        // Month YYYY (e.g., "March 2026")
        if idx + 1 < spans.len() {
            if let (Some(month), Some(year)) =
                (parse_month_name(tok0), parse_4digit_year(spans[idx + 1].2))
            {
                specs.push(CanonicalDateSpec::YearMonth { year, month });
            }
        }
        // YYYY-MM or YYYY/MM
        let cleaned =
            tok0.trim_matches(|c: char| !c.is_ascii_alphanumeric() && c != '-' && c != '/');
        if cleaned.len() == 7 {
            let b = cleaned.as_bytes();
            if (b[4] == b'-' || b[4] == b'/')
                && b[..4].iter().all(|c| c.is_ascii_digit())
                && b[5..7].iter().all(|c| c.is_ascii_digit())
            {
                if let (Ok(year), Ok(month)) =
                    (cleaned[..4].parse::<i32>(), cleaned[5..7].parse::<u8>())
                {
                    if (1..=12).contains(&month) && (1000..=2999).contains(&year) {
                        specs.push(CanonicalDateSpec::YearMonth { year, month });
                    }
                }
            }
        }
    }
    specs
}

pub(super) fn date_specs_match(spec: &CanonicalDateSpec, candidate: &CanonicalDateSpec) -> bool {
    match (*spec, *candidate) {
        (CanonicalDateSpec::Exact(d), CanonicalDateSpec::Exact(c)) => d == c,
        (CanonicalDateSpec::YearMonth { year, month }, CanonicalDateSpec::Exact(c)) => {
            c.year == year && c.month == month
        }
        (
            CanonicalDateSpec::YearMonth { year, month },
            CanonicalDateSpec::YearMonth {
                year: cy,
                month: cm,
            },
        ) => year == cy && month == cm,
        (CanonicalDateSpec::Exact(_), CanonicalDateSpec::YearMonth { .. }) => false,
    }
}

/// Checks whether a candidate [`CanonicalDate`] from retrieved evidence matches `spec`.
pub fn dates_match(spec: &CanonicalDateSpec, candidate: &CanonicalDate) -> bool {
    date_specs_match(spec, &CanonicalDateSpec::Exact(*candidate))
}

/// Extracts all valid calendar dates from free-form text in canonical [`CanonicalDate`] form.
pub fn extract_dates_from_text(text: &str) -> Vec<CanonicalDate> {
    extract_dates_with_spans(text)
        .into_iter()
        .map(|(_, _, d)| d)
        .collect()
}

pub(super) fn extract_date_byte_spans(text: &str) -> Vec<(usize, usize)> {
    extract_dates_with_spans(text)
        .into_iter()
        .map(|(s, e, _)| (s, e))
        .collect()
}

fn extract_dates_with_spans(text: &str) -> Vec<(usize, usize, CanonicalDate)> {
    let mut results: Vec<(usize, usize, CanonicalDate)> = Vec::new();
    let bytes = text.as_bytes();

    // Pass 1: Numeric ISO-8601 YYYY-MM-DD or YYYY/MM/DD
    let mut i = 0usize;
    while i + 8 <= bytes.len() {
        if i > 0 && bytes[i - 1].is_ascii_alphanumeric() {
            i += 1;
            continue;
        }
        if bytes[i..i + 4].iter().all(|b| b.is_ascii_digit())
            && i + 4 < bytes.len()
            && (bytes[i + 4] == b'-' || bytes[i + 4] == b'/')
        {
            let sep = bytes[i + 4];
            let year: i32 = text[i..i + 4].parse().unwrap_or(0);
            if (1000..=2999).contains(&year) {
                if let Some((month, m_end)) = parse_1_or_2_digits(bytes, i + 5) {
                    if m_end < bytes.len() && bytes[m_end] == sep {
                        if let Some((day, d_end)) = parse_1_or_2_digits(bytes, m_end + 1) {
                            let valid_end = d_end >= bytes.len()
                                || (!bytes[d_end].is_ascii_digit()
                                    && bytes[d_end] != b'-'
                                    && bytes[d_end] != b'/');
                            if valid_end && is_valid_calendar_date(year, month as u8, day as u8) {
                                results.push((
                                    i,
                                    d_end,
                                    CanonicalDate {
                                        year,
                                        month: month as u8,
                                        day: day as u8,
                                    },
                                ));
                                i = d_end;
                                continue;
                            }
                        }
                    }
                }
            }
        }
        i += 1;
    }

    // Tokenize words with exact byte spans for calendar formats:
    // - Month DD, YYYY / Month DDth YYYY
    // - DD Month YYYY / DD-Mon-YYYY / DDth of Month, YYYY
    let spans = tokenize_with_spans(text);
    let mut idx = 0usize;
    while idx < spans.len() {
        let (s0, e0, tok0) = spans[idx];

        // Case A: Month DD[,] YYYY
        if let Some(month) = parse_month_name(tok0) {
            if idx + 2 < spans.len() {
                let (_, _, tok1) = spans[idx + 1];
                let (_, e2, tok2) = spans[idx + 2];
                if let (Some(day), Some(year)) = (parse_day_token(tok1), parse_4digit_year(tok2)) {
                    if is_valid_calendar_date(year, month, day)
                        && !overlaps_span(&results, s0, e2)
                    {
                        results.push((s0, e2, CanonicalDate { year, month, day }));
                        idx += 3;
                        continue;
                    }
                }
            }
        }

        // Case B: DD [of] Month[,] YYYY
        if let Some(day) = parse_day_token(tok0) {
            if idx + 2 < spans.len() {
                let (_, _, tok1) = spans[idx + 1];
                if tok1.eq_ignore_ascii_case("of") && idx + 3 < spans.len() {
                    let (_, _, tok2) = spans[idx + 2];
                    let (_, e3, tok3) = spans[idx + 3];
                    if let (Some(month), Some(year)) =
                        (parse_month_name(tok2), parse_4digit_year(tok3))
                    {
                        if is_valid_calendar_date(year, month, day)
                            && !overlaps_span(&results, s0, e3)
                        {
                            results.push((s0, e3, CanonicalDate { year, month, day }));
                            idx += 4;
                            continue;
                        }
                    }
                } else {
                    let (_, e2, tok2) = spans[idx + 2];
                    if let (Some(month), Some(year)) =
                        (parse_month_name(tok1), parse_4digit_year(tok2))
                    {
                        if is_valid_calendar_date(year, month, day)
                            && !overlaps_span(&results, s0, e2)
                        {
                            results.push((s0, e2, CanonicalDate { year, month, day }));
                            idx += 3;
                            continue;
                        }
                    }
                }
            }
        }

        // Case C: Hyphenated DD-Mon-YYYY (e.g., 15-Mar-2026)
        if tok0.contains('-') {
            let parts: Vec<&str> = tok0.split('-').collect();
            if parts.len() == 3 {
                if let (Some(day), Some(month), Some(year)) = (
                    parse_day_token(parts[0]),
                    parse_month_name(parts[1]),
                    parse_4digit_year(parts[2]),
                ) {
                    if is_valid_calendar_date(year, month, day)
                        && !overlaps_span(&results, s0, e0)
                    {
                        results.push((s0, e0, CanonicalDate { year, month, day }));
                        idx += 1;
                        continue;
                    }
                }
            }
        }

        idx += 1;
    }

    results.sort_by_key(|&(s, _, _)| s);
    results
}

fn overlaps_span(existing: &[(usize, usize, CanonicalDate)], s: usize, e: usize) -> bool {
    existing.iter().any(|&(es, ee, _)| s < ee && e > es)
}

fn tokenize_with_spans(text: &str) -> Vec<(usize, usize, &str)> {
    let mut spans = Vec::new();
    let mut start: Option<usize> = None;
    for (idx, c) in text.char_indices() {
        let is_sep = c.is_whitespace() || matches!(c, '(' | ')' | '[' | ']' | '{' | '}' | ';');
        if is_sep {
            if let Some(s) = start.take() {
                let tok = trim_date_punct(&text[s..idx]);
                if !tok.is_empty() {
                    spans.push((s, idx, tok));
                }
            }
        } else if start.is_none() {
            start = Some(idx);
        }
    }
    if let Some(s) = start {
        let tok = trim_date_punct(&text[s..]);
        if !tok.is_empty() {
            spans.push((s, text.len(), tok));
        }
    }
    spans
}

fn trim_date_punct(s: &str) -> &str {
    s.trim_matches(|c: char| matches!(c, ',' | '.' | ':' | ';' | '!' | '?' | '"' | '\''))
}

fn parse_1_or_2_digits(bytes: &[u8], start: usize) -> Option<(u32, usize)> {
    if start >= bytes.len() || !bytes[start].is_ascii_digit() {
        return None;
    }
    let mut end = start + 1;
    if end < bytes.len() && bytes[end].is_ascii_digit() {
        end += 1;
    }
    let val = std::str::from_utf8(&bytes[start..end])
        .ok()?
        .parse::<u32>()
        .ok()?;
    Some((val, end))
}

fn parse_month_name(tok: &str) -> Option<u8> {
    let clean = tok.trim_end_matches('.').to_ascii_lowercase();
    match clean.as_str() {
        "january" | "jan" => Some(1),
        "february" | "feb" => Some(2),
        "march" | "mar" => Some(3),
        "april" | "apr" => Some(4),
        "may" => Some(5),
        "june" | "jun" => Some(6),
        "july" | "jul" => Some(7),
        "august" | "aug" => Some(8),
        "september" | "sep" | "sept" => Some(9),
        "october" | "oct" => Some(10),
        "november" | "nov" => Some(11),
        "december" | "dec" => Some(12),
        _ => None,
    }
}

fn parse_day_token(tok: &str) -> Option<u8> {
    let clean = tok.trim_end_matches(',').to_ascii_lowercase();
    let digits = clean
        .strip_suffix("st")
        .or_else(|| clean.strip_suffix("nd"))
        .or_else(|| clean.strip_suffix("rd"))
        .or_else(|| clean.strip_suffix("th"))
        .unwrap_or(&clean);
    if digits.is_empty() || digits.len() > 2 || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let day: u8 = digits.parse().ok()?;
    if (1..=31).contains(&day) {
        Some(day)
    } else {
        None
    }
}

fn parse_4digit_year(tok: &str) -> Option<i32> {
    let clean = trim_date_punct(tok);
    if clean.len() != 4 || !clean.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let year: i32 = clean.parse().ok()?;
    if (1000..=2999).contains(&year) {
        Some(year)
    } else {
        None
    }
}

fn is_valid_calendar_date(year: i32, month: u8, day: u8) -> bool {
    if !(1..=12).contains(&month) || day == 0 {
        return false;
    }
    let is_leap = (year % 4 == 0 && year % 100 != 0) || (year % 400 == 0);
    let max_day = match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            if is_leap {
                29
            } else {
                28
            }
        }
        _ => return false,
    };
    day <= max_day
}
