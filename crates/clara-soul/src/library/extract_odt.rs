use std::io::{Cursor, Read};

use quick_xml::events::Event;
use quick_xml::Reader as XmlReader;
use zip::ZipArchive;

use super::extract_pdf_docx::format_table_row_with_headers;
use super::markup_common::{decode_xml_or_html_ref, local_xml_name};
use super::{DocumentLocator, ExtractedBlock, IngestionStatus};

fn read_odt_content_xml(
    bytes: &[u8],
    max_extracted_bytes: usize,
) -> Result<String, (IngestionStatus, String)> {
    const MAX_ODT_ZIP_ENTRIES: usize = 10_000;
    const MAX_ODT_DECOMPRESSION_RATIO: u64 = 100;
    const ODT_RATIO_GUARD_MIN_BYTES: u64 = 32 * 1024;

    let mut archive = ZipArchive::new(Cursor::new(bytes)).map_err(|e| {
        (
            IngestionStatus::EncryptedOrCorrupt,
            format!("ODT zip parse failed: {e}"),
        )
    })?;
    if archive.len() > MAX_ODT_ZIP_ENTRIES {
        return Err((
            IngestionStatus::Oversized,
            format!(
                "ODT archive entry count {} exceeds limit {MAX_ODT_ZIP_ENTRIES}",
                archive.len()
            ),
        ));
    }

    let mut entry = archive.by_name("content.xml").map_err(|e| {
        (
            IngestionStatus::EncryptedOrCorrupt,
            format!("ODT missing or unreadable content.xml: {e}"),
        )
    })?;

    let compressed_size = entry.compressed_size();
    let declared_size = entry.size();
    let xml_read_limit = (max_extracted_bytes as u64)
        .saturating_mul(8)
        .max(512 * 1024);

    if declared_size > xml_read_limit {
        return Err((
            IngestionStatus::Oversized,
            format!(
                "ODT content.xml declared size {declared_size} exceeds limit {xml_read_limit}"
            ),
        ));
    }
    if declared_size > ODT_RATIO_GUARD_MIN_BYTES
        && (compressed_size == 0 || declared_size / compressed_size > MAX_ODT_DECOMPRESSION_RATIO)
    {
        return Err((
            IngestionStatus::Oversized,
            format!(
                "ODT zip-bomb guard rejected content.xml (declared {declared_size} bytes from {compressed_size} compressed bytes)"
            ),
        ));
    }

    let mut xml_bytes = Vec::with_capacity((declared_size as usize).min(1024 * 1024));
    entry
        .by_ref()
        .take(xml_read_limit.saturating_add(1))
        .read_to_end(&mut xml_bytes)
        .map_err(|e| {
            (
                IngestionStatus::EncryptedOrCorrupt,
                format!("ODT content.xml decompress failed: {e}"),
            )
        })?;

    let actual_size = xml_bytes.len() as u64;
    if actual_size > xml_read_limit {
        return Err((
            IngestionStatus::Oversized,
            format!("ODT content.xml decompressed size exceeds limit {xml_read_limit}"),
        ));
    }
    if actual_size > ODT_RATIO_GUARD_MIN_BYTES
        && (compressed_size == 0 || actual_size / compressed_size > MAX_ODT_DECOMPRESSION_RATIO)
    {
        return Err((
            IngestionStatus::Oversized,
            format!(
                "ODT zip-bomb guard rejected content.xml (decompressed {actual_size} bytes from {compressed_size} compressed bytes)"
            ),
        ));
    }

    String::from_utf8(xml_bytes).map_err(|e| {
        (
            IngestionStatus::EncryptedOrCorrupt,
            format!("ODT content.xml invalid UTF-8: {e}"),
        )
    })
}

/// Extracts ODT `content.xml` headings, paragraphs, and tables using `zip` + `quick-xml`
/// with zip-bomb, decompression ratio, and `max_extracted_bytes` guards.
pub(super) fn extract_odt(
    bytes: &[u8],
    max_extracted_bytes: usize,
) -> Result<Vec<ExtractedBlock>, (IngestionStatus, String)> {
    let xml_str = read_odt_content_xml(bytes, max_extracted_bytes)?;
    let mut reader = XmlReader::from_str(&xml_str);
    let mut blocks = Vec::new();
    let mut current_heading: Option<String> = None;
    let mut para_idx = 0usize;
    let mut total_bytes = 0usize;
    let mut para_stack: Vec<(bool, String)> = Vec::new();

    let mut table_depth = 0usize;
    let mut table_headers: Vec<String> = Vec::new();
    let mut table_row_idx = 0usize;
    let mut in_row = false;
    let mut row_cells: Vec<String> = Vec::new();
    let mut in_cell = false;
    let mut cell_paragraphs: Vec<String> = Vec::new();

    loop {
        match reader.read_event() {
            Ok(Event::Start(e)) => {
                let qname = e.name();
                match local_xml_name(qname.as_ref()) {
                    b"table" => {
                        table_depth += 1;
                        if table_depth == 1 {
                            table_headers.clear();
                            table_row_idx = 0;
                            in_row = false;
                            in_cell = false;
                            row_cells.clear();
                            cell_paragraphs.clear();
                        }
                    }
                    b"table-row" if table_depth == 1 => {
                        in_row = true;
                        row_cells.clear();
                    }
                    b"table-cell" | b"covered-table-cell" if table_depth == 1 && in_row => {
                        in_cell = true;
                        cell_paragraphs.clear();
                    }
                    b"h" => para_stack.push((true, String::new())),
                    b"p" => para_stack.push((false, String::new())),
                    _ => {}
                }
            }
            Ok(Event::Empty(e)) => {
                let qname = e.name();
                match local_xml_name(qname.as_ref()) {
                    b"s" => {
                        if let Some((_, buf)) = para_stack.last_mut() {
                            let mut count = 1usize;
                            for attr in e.attributes().flatten() {
                                if local_xml_name(attr.key.as_ref()) == b"c" {
                                    if let Ok(val) = std::str::from_utf8(&attr.value) {
                                        if let Ok(n) = val.trim().parse::<usize>() {
                                            count = n.min(64);
                                        }
                                    }
                                }
                            }
                            for _ in 0..count {
                                buf.push(' ');
                            }
                        }
                    }
                    b"tab" => {
                        if let Some((_, buf)) = para_stack.last_mut() {
                            buf.push('\t');
                        }
                    }
                    b"line-break" => {
                        if let Some((_, buf)) = para_stack.last_mut() {
                            buf.push('\n');
                        }
                    }
                    b"p" if !in_cell && para_stack.is_empty() => para_idx += 1,
                    b"table-cell" | b"covered-table-cell" if table_depth == 1 && in_row => {
                        row_cells.push(String::new());
                    }
                    _ => {}
                }
            }
            Ok(Event::End(e)) => {
                let qname = e.name();
                match local_xml_name(qname.as_ref()) {
                    b"h" | b"p" => {
                        if let Some((was_heading, buf)) = para_stack.pop() {
                            let trimmed = buf.trim().to_string();
                            if in_cell {
                                if !trimmed.is_empty() {
                                    cell_paragraphs.push(trimmed);
                                }
                            } else {
                                if !trimmed.is_empty() {
                                    if was_heading {
                                        current_heading = Some(trimmed.clone());
                                    }
                                    total_bytes += trimmed.len();
                                    if total_bytes > max_extracted_bytes {
                                        return Err((
                                            IngestionStatus::Oversized,
                                            "ODT extracted text exceeds limit".into(),
                                        ));
                                    }
                                    blocks.push(ExtractedBlock {
                                        text: trimmed,
                                        locator: DocumentLocator::OdtParagraph {
                                            heading: current_heading.clone(),
                                            paragraph_index: para_idx,
                                            table_cell: None,
                                        },
                                    });
                                }
                                if para_stack.is_empty() {
                                    para_idx += 1;
                                }
                            }
                        }
                    }
                    b"table-cell" | b"covered-table-cell" if table_depth == 1 && in_row => {
                        row_cells.push(cell_paragraphs.join(" "));
                        cell_paragraphs.clear();
                        in_cell = false;
                    }
                    b"table-row" if table_depth == 1 && in_row => {
                        if table_row_idx == 0 {
                            table_headers = row_cells.clone();
                        }
                        let formatted = format_table_row_with_headers(
                            table_row_idx,
                            &table_headers,
                            &row_cells,
                        );
                        if !formatted.trim().is_empty() {
                            total_bytes += formatted.len();
                            if total_bytes > max_extracted_bytes {
                                return Err((
                                    IngestionStatus::Oversized,
                                    "ODT table text exceeds limit".into(),
                                ));
                            }
                            blocks.push(ExtractedBlock {
                                text: formatted,
                                locator: DocumentLocator::OdtParagraph {
                                    heading: current_heading.clone(),
                                    paragraph_index: para_idx,
                                    table_cell: Some(format!("row_{table_row_idx}")),
                                },
                            });
                        }
                        table_row_idx += 1;
                        row_cells.clear();
                        in_row = false;
                    }
                    b"table" if table_depth > 0 => {
                        table_depth -= 1;
                    }
                    _ => {}
                }
            }
            Ok(Event::Text(t)) if !para_stack.is_empty() => {
                let s = t.decode().map_err(|e| {
                    (
                        IngestionStatus::EncryptedOrCorrupt,
                        format!("ODT XML text decode failed: {e}"),
                    )
                })?;
                if let Some((_, buf)) = para_stack.last_mut() {
                    buf.push_str(&s);
                    if buf.len() > max_extracted_bytes.saturating_mul(2).max(4096) {
                        return Err((
                            IngestionStatus::Oversized,
                            "ODT extracted text exceeds limit".into(),
                        ));
                    }
                }
            }
            Ok(Event::CData(c)) if !para_stack.is_empty() => {
                let s = c.decode().map_err(|e| {
                    (
                        IngestionStatus::EncryptedOrCorrupt,
                        format!("ODT XML CDATA decode failed: {e}"),
                    )
                })?;
                if let Some((_, buf)) = para_stack.last_mut() {
                    buf.push_str(&s);
                }
            }
            Ok(Event::GeneralRef(r)) if !para_stack.is_empty() => {
                let raw_ref = r.decode().map_err(|e| {
                    (
                        IngestionStatus::EncryptedOrCorrupt,
                        format!("ODT XML entity decode failed: {e}"),
                    )
                })?;
                if let Some((_, buf)) = para_stack.last_mut() {
                    buf.push_str(&decode_xml_or_html_ref(&raw_ref, false));
                }
            }
            Ok(Event::Eof) => break,
            Ok(_) => {}
            Err(e) => {
                return Err((
                    IngestionStatus::EncryptedOrCorrupt,
                    format!("ODT content.xml parse failed: {e}"),
                ));
            }
        }
    }

    if blocks.is_empty() {
        return Err((
            IngestionStatus::NeedsOcr,
            "ODT contained no extractable text".into(),
        ));
    }
    Ok(blocks)
}
