pub(super) fn extract_operational_target(
    raw_tokens: &[&str],
    clean_lower: &[String],
    verb_idx: usize,
    action: &str,
) -> Option<String> {
    let strip_wrapper = |s: &str| -> String {
        s.trim_matches(|c: char| {
            matches!(c, ',' | '.' | ';' | ':' | '!' | '?' | '"' | '\'' | '`' | '(' | ')')
        })
        .to_string()
    };

    let is_rich_identifier = |raw: &str, clean: &str| -> bool {
        raw.starts_with('`')
            || raw.starts_with('"')
            || raw.starts_with('\'')
            || clean.contains('/')
            || clean.contains('\\')
            || clean.contains('@')
            || clean.contains("://")
            || (clean.contains('.')
                && !clean.ends_with('.')
                && clean.split('.').next_back().is_some_and(|ext| {
                    !ext.is_empty()
                        && ext.len() <= 6
                        && ext.chars().all(|c| c.is_ascii_alphanumeric())
                }))
            || clean.contains('_')
            || clean.contains('-')
    };

    // 1. Prefer rich target identifier after the verb (e.g. "wrote the report to out.md").
    for &raw_tok in raw_tokens.iter().skip(verb_idx + 1) {
        let stripped = strip_wrapper(raw_tok);
        if stripped.is_empty() {
            continue;
        }
        if is_rich_identifier(raw_tok, &stripped.to_ascii_lowercase()) {
            return Some(stripped);
        }
    }

    // 2. Check rich identifier before the verb for passive voice ("config.toml has been saved").
    for &raw_tok in raw_tokens.iter().take(verb_idx) {
        let stripped = strip_wrapper(raw_tok);
        if stripped.is_empty() {
            continue;
        }
        if is_rich_identifier(raw_tok, &stripped.to_ascii_lowercase()) {
            return Some(stripped);
        }
    }

    // 3. Fallback to first meaningful noun token after the verb, then before the verb.
    let is_skip_word = |w: &str| -> bool {
        matches!(
            w,
            "the"
                | "a"
                | "an"
                | "this"
                | "that"
                | "these"
                | "those"
                | "my"
                | "our"
                | "your"
                | "all"
                | "some"
                | "to"
                | "into"
                | "for"
                | "on"
                | "at"
                | "from"
                | "in"
                | "with"
                | "by"
                | "of"
                | "successfully"
                | "already"
                | "just"
                | "now"
                | "completely"
                | "has"
                | "have"
                | "had"
                | "been"
                | "was"
                | "were"
                | "is"
                | "are"
                | "not"
                | "never"
                | "will"
                | "would"
                | "could"
                | "should"
                | "can"
                | "i"
                | "we"
                | "you"
                | "me"
                | "it"
                | "they"
                | "them"
                | "yet"
                | "next"
        )
    };

    for idx in (verb_idx + 1)..raw_tokens.len() {
        let w = clean_lower[idx].as_str();
        if !w.is_empty() && !is_skip_word(w) {
            return Some(strip_wrapper(raw_tokens[idx]));
        }
    }

    for idx in (0..verb_idx).rev() {
        let w = clean_lower[idx].as_str();
        if !w.is_empty() && !is_skip_word(w) {
            return Some(strip_wrapper(raw_tokens[idx]));
        }
    }

    if action == "test" {
        return Some("tests".to_string());
    }
    None
}
