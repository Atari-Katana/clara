use quick_xml::events::Event;
use quick_xml::Reader as XmlReader;

use super::extract_pdf_docx::format_table_row_with_headers;
use super::markup_common::{decode_xml_or_html_ref, normalize_ws};
use super::{DocumentLocator, ExtractedBlock, IngestionStatus};

/// Strips HTML comments and `<script>` / `<style>` / `<noscript>` blocks locally without executing or fetching anything.
fn strip_html_ignored_blocks(html: &str) -> String {
    let bytes = html.as_bytes();
    let mut out = String::with_capacity(html.len());
    let mut i = 0usize;

    while i < bytes.len() {
        if bytes[i] == b'<' {
            let rest = &html[i..];
            if let Some(after_comment) = rest.strip_prefix("<!--") {
                if let Some(end_rel) = after_comment.find("-->") {
                    i += 4 + end_rel + 3;
                } else {
                    break;
                }
                continue;
            }

            let ignored_tag = ["script", "style", "noscript"].iter().copied().find(|tag| {
                let len = tag.len();
                rest.len() > len
                    && rest.as_bytes()[1..]
                        .get(..len)
                        .is_some_and(|s| s.eq_ignore_ascii_case(tag.as_bytes()))
                    && matches!(
                        rest.as_bytes().get(1 + len),
                        Some(b'>' | b'/' | b' ' | b'\t' | b'\n' | b'\r')
                    )
            });

            if let Some(tag) = ignored_tag {
                let mut j = i + 1 + tag.len();
                let mut quote: Option<u8> = None;
                let mut self_closing = false;
                while j < bytes.len() {
                    let b = bytes[j];
                    if let Some(q) = quote {
                        if b == q {
                            quote = None;
                        }
                    } else if b == b'"' || b == b'\'' {
                        quote = Some(b);
                    } else if b == b'>' {
                        if j > i && bytes[j - 1] == b'/' {
                            self_closing = true;
                        }
                        j += 1;
                        break;
                    }
                    j += 1;
                }
                if self_closing {
                    i = j;
                    continue;
                }
                let close_prefix_len = 2 + tag.len();
                let mut k = j;
                let mut found_end = None;
                while k + close_prefix_len <= bytes.len() {
                    if bytes[k] == b'<'
                        && bytes[k + 1] == b'/'
                        && bytes[k + 2..k + close_prefix_len].eq_ignore_ascii_case(tag.as_bytes())
                        && matches!(
                            bytes.get(k + close_prefix_len),
                            Some(b'>' | b' ' | b'\t' | b'\n' | b'\r')
                        )
                    {
                        if let Some(gt_rel) = html[k + close_prefix_len..].find('>') {
                            found_end = Some(k + close_prefix_len + gt_rel + 1);
                            break;
                        }
                    }
                    k += 1;
                }
                if let Some(end_pos) = found_end {
                    i = end_pos;
                    continue;
                } else {
                    break;
                }
            }
        }

        let ch = html[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }

    out
}

struct HtmlParserState {
    max_extracted_bytes: usize,
    blocks: Vec<ExtractedBlock>,
    current_heading: Option<String>,
    section_index: usize,
    total_bytes: usize,
    active_heading_tag: Option<String>,
    active_block_tag: Option<String>,
    active_buf: String,
    loose_buf: String,
    table_depth: usize,
    table_headers: Vec<String>,
    table_row_idx: usize,
    in_row: bool,
    row_cells: Vec<String>,
    in_cell: bool,
    cell_buf: String,
}

impl HtmlParserState {
    fn new(max_extracted_bytes: usize) -> Self {
        Self {
            max_extracted_bytes,
            blocks: Vec::new(),
            current_heading: None,
            section_index: 0,
            total_bytes: 0,
            active_heading_tag: None,
            active_block_tag: None,
            active_buf: String::new(),
            loose_buf: String::new(),
            table_depth: 0,
            table_headers: Vec::new(),
            table_row_idx: 0,
            in_row: false,
            row_cells: Vec::new(),
            in_cell: false,
            cell_buf: String::new(),
        }
    }

    fn push_block(
        &mut self,
        heading: Option<String>,
        element: String,
        raw_text: &str,
        preserve_pre: bool,
    ) -> Result<(), (IngestionStatus, String)> {
        let normalized = if preserve_pre {
            raw_text.trim().to_string()
        } else {
            normalize_ws(raw_text)
        };
        if normalized.is_empty() {
            return Ok(());
        }
        self.total_bytes += normalized.len();
        if self.total_bytes > self.max_extracted_bytes {
            return Err((
                IngestionStatus::Oversized,
                "HTML extracted text exceeds limit".into(),
            ));
        }
        self.blocks.push(ExtractedBlock {
            text: normalized,
            locator: DocumentLocator::HtmlSection {
                heading,
                section_index: self.section_index,
                element,
            },
        });
        self.section_index += 1;
        Ok(())
    }

    fn flush_open_text(&mut self) -> Result<(), (IngestionStatus, String)> {
        let loose = std::mem::take(&mut self.loose_buf);
        let heading = self.current_heading.clone();
        self.push_block(heading, "section".into(), &loose, false)?;
        if let Some(h_tag) = self.active_heading_tag.take() {
            let h_text = normalize_ws(&self.active_buf);
            self.active_buf.clear();
            if !h_text.is_empty() {
                if h_tag != "title" || self.current_heading.is_none() {
                    self.current_heading = Some(h_text.clone());
                }
                let heading = self.current_heading.clone();
                self.push_block(heading, h_tag, &h_text, false)?;
            }
        }
        if let Some(b_tag) = self.active_block_tag.take() {
            let preserve_pre = b_tag == "pre";
            let buf = std::mem::take(&mut self.active_buf);
            let heading = self.current_heading.clone();
            self.push_block(heading, b_tag, &buf, preserve_pre)?;
        }
        Ok(())
    }

    fn flush_open_table_row(&mut self) -> Result<(), (IngestionStatus, String)> {
        if !self.in_row {
            return Ok(());
        }
        if self.in_cell {
            self.row_cells.push(normalize_ws(&self.cell_buf));
            self.cell_buf.clear();
            self.in_cell = false;
        }
        if !self.row_cells.is_empty() {
            if self.table_row_idx == 0 {
                self.table_headers = self.row_cells.clone();
            }
            let formatted = format_table_row_with_headers(
                self.table_row_idx,
                &self.table_headers,
                &self.row_cells,
            );
            if !formatted.is_empty() {
                let heading = self.current_heading.clone();
                let elem = format!("table:row_{}", self.table_row_idx);
                self.push_block(heading, elem, &formatted, false)?;
            }
        }
        self.table_row_idx += 1;
        self.row_cells.clear();
        self.in_row = false;
        Ok(())
    }

    fn target_buf(&mut self) -> &mut String {
        if self.in_cell {
            &mut self.cell_buf
        } else if self.active_heading_tag.is_some() || self.active_block_tag.is_some() {
            &mut self.active_buf
        } else {
            &mut self.loose_buf
        }
    }

    fn push_break(&mut self) {
        if self.in_cell {
            self.cell_buf.push(' ');
        } else if self.active_heading_tag.is_some() || self.active_block_tag.is_some() {
            let ch = if self.active_block_tag.as_deref() == Some("pre") {
                '\n'
            } else {
                ' '
            };
            self.active_buf.push(ch);
        } else {
            self.loose_buf.push(' ');
        }
    }

    fn on_start(&mut self, tag: String) -> Result<(), (IngestionStatus, String)> {
        match tag.as_str() {
            "h1" | "h2" | "h3" | "h4" | "h5" | "h6" | "title" => {
                self.flush_open_text()?;
                self.active_heading_tag = Some(tag);
            }
            "p" | "li" | "blockquote" | "pre" | "dt" | "dd" | "figcaption" => {
                if self.table_depth == 0 || !self.in_cell {
                    self.flush_open_text()?;
                    self.active_block_tag = Some(tag);
                }
            }
            "table" => {
                if !self.in_cell {
                    self.flush_open_text()?;
                }
                self.table_depth += 1;
                if self.table_depth == 1 {
                    self.table_headers.clear();
                    self.table_row_idx = 0;
                    self.in_row = false;
                    self.in_cell = false;
                    self.row_cells.clear();
                    self.cell_buf.clear();
                }
            }
            "tr" if self.table_depth == 1 => {
                self.flush_open_table_row()?;
                self.in_row = true;
                self.row_cells.clear();
                self.in_cell = false;
                self.cell_buf.clear();
            }
            "th" | "td" if self.table_depth == 1 && self.in_row => {
                if self.in_cell {
                    self.row_cells.push(normalize_ws(&self.cell_buf));
                    self.cell_buf.clear();
                }
                self.in_cell = true;
                self.cell_buf.clear();
            }
            "br" => self.push_break(),
            "div" | "section" | "article" | "main" | "header" | "footer" | "aside" | "nav" => {
                if self.active_block_tag.is_none()
                    && self.active_heading_tag.is_none()
                    && !self.in_cell
                {
                    let loose = std::mem::take(&mut self.loose_buf);
                    let heading = self.current_heading.clone();
                    self.push_block(heading, "section".into(), &loose, false)?;
                }
            }
            _ => {}
        }
        Ok(())
    }

    fn on_empty(&mut self, tag: &str) -> Result<(), (IngestionStatus, String)> {
        if tag == "br" || tag == "hr" {
            if self.in_cell
                || self.active_heading_tag.is_some()
                || self.active_block_tag.is_some()
                || tag == "br"
            {
                self.push_break();
            } else {
                let loose = std::mem::take(&mut self.loose_buf);
                let heading = self.current_heading.clone();
                self.push_block(heading, "section".into(), &loose, false)?;
            }
        }
        Ok(())
    }

    fn on_end(&mut self, tag: &str) -> Result<(), (IngestionStatus, String)> {
        match tag {
            "h1" | "h2" | "h3" | "h4" | "h5" | "h6" | "title" => {
                if self.active_heading_tag.as_deref() == Some(tag) {
                    let h_text = normalize_ws(&self.active_buf);
                    self.active_buf.clear();
                    let h_tag = self.active_heading_tag.take().unwrap();
                    if !h_text.is_empty() {
                        if h_tag != "title" || self.current_heading.is_none() {
                            self.current_heading = Some(h_text.clone());
                        }
                        let heading = self.current_heading.clone();
                        self.push_block(heading, h_tag, &h_text, false)?;
                    }
                }
            }
            "p" | "li" | "blockquote" | "pre" | "dt" | "dd" | "figcaption" => {
                if self.active_block_tag.as_deref() == Some(tag) {
                    let b_tag = self.active_block_tag.take().unwrap();
                    let preserve_pre = b_tag == "pre";
                    let buf = std::mem::take(&mut self.active_buf);
                    let heading = self.current_heading.clone();
                    self.push_block(heading, b_tag, &buf, preserve_pre)?;
                } else if self.in_cell {
                    self.cell_buf.push(' ');
                }
            }
            "th" | "td" if self.table_depth == 1 && self.in_row && self.in_cell => {
                self.row_cells.push(normalize_ws(&self.cell_buf));
                self.cell_buf.clear();
                self.in_cell = false;
            }
            "tr" if self.table_depth == 1 && self.in_row => {
                self.flush_open_table_row()?;
            }
            "table" if self.table_depth > 0 => {
                if self.table_depth == 1 && self.in_row {
                    self.flush_open_table_row()?;
                }
                self.table_depth -= 1;
            }
            "div" | "section" | "article" | "main" | "body" => {
                if self.active_block_tag.is_none()
                    && self.active_heading_tag.is_none()
                    && !self.in_cell
                {
                    let loose = std::mem::take(&mut self.loose_buf);
                    let heading = self.current_heading.clone();
                    self.push_block(heading, "section".into(), &loose, false)?;
                }
            }
            _ => {}
        }
        Ok(())
    }
}

/// Local-only HTML extractor: zero remote fetches, strips `<script>`/`<style>`/`<noscript>`,
/// decodes standard & numeric entities, and emits structured `HtmlSection` blocks.
pub(super) fn extract_html(
    bytes: &[u8],
    max_extracted_bytes: usize,
) -> Result<Vec<ExtractedBlock>, (IngestionStatus, String)> {
    if bytes.starts_with(b"%PDF-") || bytes.starts_with(b"PK\x03\x04") || bytes.contains(&0) {
        return Err((
            IngestionStatus::EncryptedOrCorrupt,
            "binary/archive bytes supplied with HTML extension".into(),
        ));
    }
    let raw_html = std::str::from_utf8(bytes).map_err(|e| {
        (
            IngestionStatus::EncryptedOrCorrupt,
            format!("invalid UTF-8 HTML: {e}"),
        )
    })?;
    let cleaned = strip_html_ignored_blocks(raw_html);

    let mut reader = XmlReader::from_str(&cleaned);
    {
        let cfg = reader.config_mut();
        cfg.check_end_names = false;
        cfg.allow_unmatched_ends = true;
        cfg.allow_dangling_amp = true;
    }

    let mut state = HtmlParserState::new(max_extracted_bytes);
    loop {
        match reader.read_event() {
            Ok(Event::Start(e)) => {
                let tag = String::from_utf8_lossy(e.name().as_ref()).to_ascii_lowercase();
                state.on_start(tag)?;
            }
            Ok(Event::Empty(e)) => {
                let tag = String::from_utf8_lossy(e.name().as_ref()).to_ascii_lowercase();
                state.on_empty(&tag)?;
            }
            Ok(Event::End(e)) => {
                let tag = String::from_utf8_lossy(e.name().as_ref()).to_ascii_lowercase();
                state.on_end(&tag)?;
            }
            Ok(Event::Text(t)) => {
                let s = t.decode().map_err(|e| {
                    (
                        IngestionStatus::EncryptedOrCorrupt,
                        format!("HTML text decode failed: {e}"),
                    )
                })?;
                let cap = state.max_extracted_bytes.saturating_mul(2).max(4096);
                let target = state.target_buf();
                target.push_str(&s);
                if target.len() > cap {
                    return Err((
                        IngestionStatus::Oversized,
                        "HTML extracted text exceeds limit".into(),
                    ));
                }
            }
            Ok(Event::CData(c)) => {
                let s = c.decode().map_err(|e| {
                    (
                        IngestionStatus::EncryptedOrCorrupt,
                        format!("HTML CDATA decode failed: {e}"),
                    )
                })?;
                state.target_buf().push_str(&s);
            }
            Ok(Event::GeneralRef(r)) => {
                let raw_ref = r.decode().map_err(|e| {
                    (
                        IngestionStatus::EncryptedOrCorrupt,
                        format!("HTML entity decode failed: {e}"),
                    )
                })?;
                let decoded = decode_xml_or_html_ref(&raw_ref, true);
                state.target_buf().push_str(&decoded);
            }
            Ok(Event::Eof) => break,
            Ok(_) => {}
            Err(e) => {
                return Err((
                    IngestionStatus::EncryptedOrCorrupt,
                    format!("HTML parse failed: {e}"),
                ));
            }
        }
    }

    state.flush_open_text()?;

    if state.blocks.is_empty() {
        return Err((
            IngestionStatus::NeedsOcr,
            "HTML contained no extractable text".into(),
        ));
    }
    Ok(state.blocks)
}
