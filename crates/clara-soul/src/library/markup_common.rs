pub(super) fn normalize_ws(input: &str) -> String {
    input.split_whitespace().collect::<Vec<_>>().join(" ")
}

pub(super) fn local_xml_name(name: &[u8]) -> &[u8] {
    match name.iter().rposition(|b| *b == b':') {
        Some(idx) => &name[idx + 1..],
        None => name,
    }
}

pub(super) fn decode_xml_or_html_ref(raw_ref: &str, html_entities: bool) -> String {
    if let Some(num_spec) = raw_ref.strip_prefix('#') {
        let parsed =
            if let Some(hex) = num_spec.strip_prefix('x').or_else(|| num_spec.strip_prefix('X')) {
                u32::from_str_radix(hex, 16).ok()
            } else {
                num_spec.parse::<u32>().ok()
            };
        if let Some(code) = parsed {
            let mapped = if html_entities {
                match code {
                    0x80 => Some('\u{20AC}'),
                    0x82 => Some('\u{201A}'),
                    0x83 => Some('\u{0192}'),
                    0x84 => Some('\u{201E}'),
                    0x85 => Some('\u{2026}'),
                    0x86 => Some('\u{2020}'),
                    0x87 => Some('\u{2021}'),
                    0x88 => Some('\u{02C6}'),
                    0x89 => Some('\u{2030}'),
                    0x8A => Some('\u{0160}'),
                    0x8B => Some('\u{2039}'),
                    0x8C => Some('\u{0152}'),
                    0x8E => Some('\u{017D}'),
                    0x91 => Some('\u{2018}'),
                    0x92 => Some('\u{2019}'),
                    0x93 => Some('\u{201C}'),
                    0x94 => Some('\u{201D}'),
                    0x95 => Some('\u{2022}'),
                    0x96 => Some('\u{2013}'),
                    0x97 => Some('\u{2014}'),
                    0x98 => Some('\u{02DC}'),
                    0x99 => Some('\u{2122}'),
                    0x9A => Some('\u{0161}'),
                    0x9B => Some('\u{203A}'),
                    0x9C => Some('\u{0153}'),
                    0x9E => Some('\u{017E}'),
                    0x9F => Some('\u{0178}'),
                    _ => char::from_u32(code),
                }
            } else {
                char::from_u32(code)
            };
            if let Some(ch) = mapped.filter(|c| *c != '\0') {
                return ch.to_string();
            }
        }
        return format!("&{raw_ref};");
    }

    match raw_ref {
        "lt" => return "<".to_string(),
        "gt" => return ">".to_string(),
        "amp" => return "&".to_string(),
        "apos" => return "'".to_string(),
        "quot" => return "\"".to_string(),
        _ => {}
    }

    if html_entities {
        let resolved = match raw_ref {
            "nbsp" | "ensp" | "emsp" | "thinsp" => Some(" "),
            "zwj" | "zwnj" | "shy" => Some(""),
            "ndash" => Some("\u{2013}"),
            "mdash" => Some("\u{2014}"),
            "hellip" => Some("\u{2026}"),
            "lsquo" => Some("\u{2018}"),
            "rsquo" => Some("\u{2019}"),
            "sbquo" => Some("\u{201A}"),
            "ldquo" => Some("\u{201C}"),
            "rdquo" => Some("\u{201D}"),
            "bdquo" => Some("\u{201E}"),
            "laquo" => Some("\u{00AB}"),
            "raquo" => Some("\u{00BB}"),
            "lsaquo" => Some("\u{2039}"),
            "rsaquo" => Some("\u{203A}"),
            "copy" => Some("\u{00A9}"),
            "reg" => Some("\u{00AE}"),
            "trade" => Some("\u{2122}"),
            "sect" => Some("\u{00A7}"),
            "para" => Some("\u{00B6}"),
            "bull" => Some("\u{2022}"),
            "middot" => Some("\u{00B7}"),
            "dagger" => Some("\u{2020}"),
            "Dagger" => Some("\u{2021}"),
            "deg" => Some("\u{00B0}"),
            "plusmn" => Some("\u{00B1}"),
            "times" => Some("\u{00D7}"),
            "divide" => Some("\u{00F7}"),
            "minus" => Some("\u{2212}"),
            "le" => Some("\u{2264}"),
            "ge" => Some("\u{2265}"),
            "ne" => Some("\u{2260}"),
            "approx" => Some("\u{2248}"),
            "equiv" => Some("\u{2261}"),
            "infin" => Some("\u{221E}"),
            "permil" => Some("\u{2030}"),
            "larr" => Some("\u{2190}"),
            "uarr" => Some("\u{2191}"),
            "rarr" => Some("\u{2192}"),
            "darr" => Some("\u{2193}"),
            "harr" => Some("\u{2194}"),
            "frac14" => Some("\u{00BC}"),
            "frac12" => Some("\u{00BD}"),
            "frac34" => Some("\u{00BE}"),
            "euro" => Some("\u{20AC}"),
            "pound" => Some("\u{00A3}"),
            "yen" => Some("\u{00A5}"),
            "cent" => Some("\u{00A2}"),
            "curren" => Some("\u{00A4}"),
            "iexcl" => Some("\u{00A1}"),
            "iquest" => Some("\u{00BF}"),
            "agrave" => Some("\u{00E0}"),
            "aacute" => Some("\u{00E1}"),
            "acirc" => Some("\u{00E2}"),
            "atilde" => Some("\u{00E3}"),
            "auml" => Some("\u{00E4}"),
            "aring" => Some("\u{00E5}"),
            "aelig" => Some("\u{00E6}"),
            "ccedil" => Some("\u{00E7}"),
            "egrave" => Some("\u{00E8}"),
            "eacute" => Some("\u{00E9}"),
            "ecirc" => Some("\u{00EA}"),
            "euml" => Some("\u{00EB}"),
            "igrave" => Some("\u{00EC}"),
            "iacute" => Some("\u{00ED}"),
            "icirc" => Some("\u{00EE}"),
            "iuml" => Some("\u{00EF}"),
            "ntilde" => Some("\u{00F1}"),
            "ograve" => Some("\u{00F2}"),
            "oacute" => Some("\u{00F3}"),
            "ocirc" => Some("\u{00F4}"),
            "otilde" => Some("\u{00F5}"),
            "ouml" => Some("\u{00F6}"),
            "ugrave" => Some("\u{00F9}"),
            "uacute" => Some("\u{00FA}"),
            "ucirc" => Some("\u{00FB}"),
            "uuml" => Some("\u{00FC}"),
            "yacute" => Some("\u{00FD}"),
            "yuml" => Some("\u{00FF}"),
            "Agrave" => Some("\u{00C0}"),
            "Aacute" => Some("\u{00C1}"),
            "Auml" => Some("\u{00C4}"),
            "Ccedil" => Some("\u{00C7}"),
            "Egrave" => Some("\u{00C8}"),
            "Eacute" => Some("\u{00C9}"),
            "Ntilde" => Some("\u{00D1}"),
            "Ouml" => Some("\u{00D6}"),
            "Uuml" => Some("\u{00DC}"),
            _ => None,
        };
        if let Some(val) = resolved {
            return val.to_string();
        }
    }

    format!("&{raw_ref};")
}
