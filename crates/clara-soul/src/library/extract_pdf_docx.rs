use std::io::{Cursor, Read};

use docx_rs::{DocumentChild, ParagraphChild, RunChild, TableCellContent, TableChild, TableRowChild};
use zip::ZipArchive;

use super::extract_html::extract_html;
use super::extract_odt::extract_odt;
use super::extract_tables_chunk::extract_spreadsheet;
use super::{DocumentLocator, ExtractedBlock, IngestionStatus, SupportedFormat};

pub(super) fn extract_blocks(
    format: SupportedFormat,
    bytes: &[u8],
    max_extracted_bytes: usize,
) -> Result<Vec<ExtractedBlock>, (IngestionStatus, String)> {
    match format {
        SupportedFormat::Txt | SupportedFormat::Markdown => {
            if bytes.starts_with(b"%PDF-") || bytes.starts_with(b"PK\x03\x04") || bytes.contains(&0)
            {
                return Err((
                    IngestionStatus::EncryptedOrCorrupt,
                    "binary/archive bytes supplied with text extension".into(),
                ));
            }
            let text = std::str::from_utf8(bytes).map_err(|e| {
                (
                    IngestionStatus::EncryptedOrCorrupt,
                    format!("invalid UTF-8 text: {e}"),
                )
            })?;
            if text.trim().is_empty() {
                return Err((IngestionStatus::NeedsOcr, "empty text document".into()));
            }
            let line_end = text.lines().count().max(1);
            Ok(vec![ExtractedBlock {
                text: text.to_string(),
                locator: DocumentLocator::TextRange {
                    line_start: 1,
                    line_end,
                    byte_start: 0,
                    byte_end: bytes.len(),
                },
            }])
        }
        SupportedFormat::Pdf => extract_pdf(bytes, max_extracted_bytes),
        SupportedFormat::Docx => extract_docx(bytes, max_extracted_bytes),
        SupportedFormat::Xlsx | SupportedFormat::Ods => {
            extract_spreadsheet(bytes, max_extracted_bytes)
        }
        SupportedFormat::Html => extract_html(bytes, max_extracted_bytes),
        SupportedFormat::Odt => extract_odt(bytes, max_extracted_bytes),
    }
}

fn extract_pdf(
    bytes: &[u8],
    max_extracted_bytes: usize,
) -> Result<Vec<ExtractedBlock>, (IngestionStatus, String)> {
    let doc = lopdf::Document::load_mem(bytes).map_err(|e| {
        (
            IngestionStatus::EncryptedOrCorrupt,
            format!("PDF parse failed: {e}"),
        )
    })?;
    if doc.is_encrypted() {
        return Err((
            IngestionStatus::EncryptedOrCorrupt,
            "PDF is encrypted; cannot extract without credentials".into(),
        ));
    }
    let pages = doc.get_pages();
    if pages.len() > 2000 {
        return Err((
            IngestionStatus::Oversized,
            format!("PDF page count {} exceeds limit 2000", pages.len()),
        ));
    }
    let mut blocks = Vec::new();
    let mut total_chars = 0usize;
    let mut running_bytes = 0usize;

    for &page_num in pages.keys() {
        let text = doc
            .extract_text_with_limit(&[page_num], max_extracted_bytes)
            .map_err(|e| {
                (
                    IngestionStatus::EncryptedOrCorrupt,
                    format!("PDF page {page_num} decode error: {e}"),
                )
            })?;
        let cleaned = text.trim().to_string();
        if !cleaned.is_empty() {
            running_bytes += cleaned.len();
            if running_bytes > max_extracted_bytes {
                return Err((
                    IngestionStatus::Oversized,
                    "PDF decompressed text exceeds extraction limit".into(),
                ));
            }
            let char_count = cleaned.chars().count();
            total_chars += char_count;
            blocks.push(ExtractedBlock {
                text: cleaned,
                locator: DocumentLocator::PdfPage {
                    page: page_num,
                    char_start: 0,
                    char_end: char_count,
                },
            });
        }
    }

    if total_chars < 4 {
        return Err((
            IngestionStatus::NeedsOcr,
            "PDF contains no extractable text layer (scanned/image PDF)".into(),
        ));
    }
    Ok(blocks)
}

pub(super) fn validate_zip_archive_limits(
    label: &str,
    bytes: &[u8],
    max_extracted_bytes: usize,
) -> Result<(), (IngestionStatus, String)> {
    const MAX_ZIP_ENTRIES: usize = 10_000;
    const MAX_DECOMPRESSION_RATIO: u64 = 100;
    const RATIO_GUARD_MIN_BYTES: u64 = 32 * 1024;

    let mut archive = ZipArchive::new(Cursor::new(bytes)).map_err(|e| {
        (
            IngestionStatus::EncryptedOrCorrupt,
            format!("{label} zip parse failed: {e}"),
        )
    })?;
    if archive.len() > MAX_ZIP_ENTRIES {
        return Err((
            IngestionStatus::Oversized,
            format!(
                "{label} archive entry count {} exceeds limit {MAX_ZIP_ENTRIES}",
                archive.len()
            ),
        ));
    }

    let total_limit = (max_extracted_bytes as u64)
        .saturating_mul(16)
        .max(1024 * 1024);
    let mut total_uncompressed = 0u64;

    for idx in 0..archive.len() {
        let entry = archive.by_index(idx).map_err(|e| {
            (
                IngestionStatus::EncryptedOrCorrupt,
                format!("{label} zip entry read failed: {e}"),
            )
        })?;
        let declared = entry.size();
        let compressed = entry.compressed_size();
        let entry_name = entry.name().to_string();
        if declared > RATIO_GUARD_MIN_BYTES
            && declared > compressed.max(1).saturating_mul(MAX_DECOMPRESSION_RATIO)
        {
            return Err((
                IngestionStatus::Oversized,
                format!(
                    "{label} archive entry '{entry_name}' decompression ratio {} exceeds limit {MAX_DECOMPRESSION_RATIO}x",
                    declared / compressed.max(1)
                ),
            ));
        }
        let remaining = total_limit.saturating_sub(total_uncompressed);
        if declared > remaining {
            return Err((
                IngestionStatus::Oversized,
                format!(
                    "{label} archive total uncompressed size exceeds limit {total_limit} bytes"
                ),
            ));
        }
        let ratio_cap = compressed
            .max(1)
            .saturating_mul(MAX_DECOMPRESSION_RATIO)
            .max(RATIO_GUARD_MIN_BYTES);
        let read_cap = remaining.min(ratio_cap);
        let actual = std::io::copy(&mut entry.take(read_cap.saturating_add(1)), &mut std::io::sink())
            .map_err(|e| {
                (
                    IngestionStatus::EncryptedOrCorrupt,
                    format!("{label} zip entry '{entry_name}' read failed: {e}"),
                )
            })?;
        if actual > read_cap {
            return Err((
                IngestionStatus::Oversized,
                format!(
                    "{label} archive entry '{entry_name}' actual uncompressed size exceeds limit"
                ),
            ));
        }
        total_uncompressed = total_uncompressed.saturating_add(actual);
    }
    Ok(())
}

pub(super) fn extract_docx(
    bytes: &[u8],
    max_extracted_bytes: usize,
) -> Result<Vec<ExtractedBlock>, (IngestionStatus, String)> {
    validate_zip_archive_limits("DOCX", bytes, max_extracted_bytes)?;
    let docx = docx_rs::read_docx(bytes).map_err(|e| {
        (
            IngestionStatus::EncryptedOrCorrupt,
            format!("DOCX parse failed: {e}"),
        )
    })?;
    let mut blocks = Vec::new();
    let mut current_heading: Option<String> = None;
    let mut para_idx = 0usize;
    let mut total_bytes = 0usize;

    for child in &docx.document.children {
        match child {
            DocumentChild::Paragraph(p) => {
                let text = collect_paragraph_text(p);
                let trimmed = text.trim();
                if trimmed.is_empty() {
                    para_idx += 1;
                    continue;
                }
                let is_heading = p
                    .property
                    .style
                    .as_ref()
                    .map(|s| s.val.to_ascii_lowercase().contains("heading"))
                    .unwrap_or(false);
                if is_heading {
                    current_heading = Some(trimmed.to_string());
                }
                total_bytes += trimmed.len();
                if total_bytes > max_extracted_bytes {
                    return Err((
                        IngestionStatus::Oversized,
                        "DOCX extracted text exceeds limit".into(),
                    ));
                }
                blocks.push(ExtractedBlock {
                    text: trimmed.to_string(),
                    locator: DocumentLocator::DocxLocation {
                        heading: current_heading.clone(),
                        paragraph_index: para_idx,
                        table_cell: None,
                    },
                });
                para_idx += 1;
            }
            DocumentChild::Table(tbl) => {
                let mut headers: Vec<String> = Vec::new();
                for (row_idx, row_child) in tbl.rows.iter().enumerate() {
                    let TableChild::TableRow(row) = row_child;
                    let mut row_cells = Vec::new();
                    for cell_child in &row.cells {
                        let TableRowChild::TableCell(cell) = cell_child;
                        let mut cell_txt = Vec::new();
                        for content in &cell.children {
                            if let TableCellContent::Paragraph(p) = content {
                                let t = collect_paragraph_text(p);
                                if !t.trim().is_empty() {
                                    cell_txt.push(t.trim().to_string());
                                }
                            }
                        }
                        row_cells.push(cell_txt.join(" "));
                    }
                    if row_idx == 0 {
                        headers = row_cells.clone();
                    }
                    let formatted = format_table_row_with_headers(row_idx, &headers, &row_cells);
                    if !formatted.trim().is_empty() {
                        total_bytes += formatted.len();
                        if total_bytes > max_extracted_bytes {
                            return Err((
                                IngestionStatus::Oversized,
                                "DOCX table text exceeds limit".into(),
                            ));
                        }
                        blocks.push(ExtractedBlock {
                            text: formatted,
                            locator: DocumentLocator::DocxLocation {
                                heading: current_heading.clone(),
                                paragraph_index: para_idx,
                                table_cell: Some(format!("row_{row_idx}")),
                            },
                        });
                    }
                }
            }
            _ => {}
        }
    }

    if blocks.is_empty() {
        return Err((
            IngestionStatus::NeedsOcr,
            "DOCX contained no extractable text".into(),
        ));
    }
    Ok(blocks)
}

pub(super) fn format_table_row_with_headers(
    row_idx: usize,
    headers: &[String],
    row_cells: &[String],
) -> String {
    if row_idx > 0 && !headers.is_empty() {
        row_cells
            .iter()
            .enumerate()
            .filter(|(_, v)| !v.is_empty())
            .map(|(c, v)| {
                let h = headers.get(c).map(|s| s.as_str()).unwrap_or("");
                if h.is_empty() {
                    v.clone()
                } else {
                    format!("{h}: {v}")
                }
            })
            .collect::<Vec<_>>()
            .join(" | ")
    } else {
        row_cells
            .iter()
            .filter(|v| !v.is_empty())
            .cloned()
            .collect::<Vec<_>>()
            .join(" | ")
    }
}

fn collect_paragraph_text(p: &docx_rs::Paragraph) -> String {
    let mut buf = String::new();
    for child in &p.children {
        if let ParagraphChild::Run(run) = child {
            for rc in &run.children {
                match rc {
                    RunChild::Text(t) => buf.push_str(&t.text),
                    RunChild::Tab(_) => buf.push('\t'),
                    RunChild::Break(_) | RunChild::CarriageReturn(_) => buf.push('\n'),
                    _ => {}
                }
            }
        }
    }
    buf
}
