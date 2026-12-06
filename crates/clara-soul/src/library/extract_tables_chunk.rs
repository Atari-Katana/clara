use std::io::Cursor;

use calamine::{open_workbook_auto_from_rs, Data, Reader};
use text_splitter::{ChunkConfig, MarkdownSplitter, TextSplitter};

use super::extract_pdf_docx::validate_zip_archive_limits;
use super::{DocumentLocator, ExtractedBlock, IngestionStatus, SupportedFormat};

pub(super) fn extract_spreadsheet(
    bytes: &[u8],
    max_extracted_bytes: usize,
) -> Result<Vec<ExtractedBlock>, (IngestionStatus, String)> {
    if bytes.starts_with(b"PK\x03\x04") {
        validate_zip_archive_limits("Spreadsheet", bytes, max_extracted_bytes)?;
    }
    let mut wb = open_workbook_auto_from_rs(Cursor::new(bytes)).map_err(|e| {
        (
            IngestionStatus::EncryptedOrCorrupt,
            format!("spreadsheet parse failed: {e}"),
        )
    })?;
    let sheet_names = wb.sheet_names().to_vec();
    let mut blocks = Vec::new();
    let mut total_bytes = 0usize;

    for sheet in sheet_names {
        let Ok(range) = wb.worksheet_range(&sheet) else {
            continue;
        };
        let mut headers: Vec<String> = Vec::new();
        for (r_idx, row) in range.rows().enumerate() {
            let cells: Vec<String> = row.iter().map(format_cell_data).collect();
            if r_idx == 0 {
                headers = cells.clone();
                continue;
            }
            let pairs: Vec<String> = cells
                .iter()
                .enumerate()
                .filter(|(_, v)| !v.is_empty())
                .map(|(c_idx, v)| {
                    let h = headers.get(c_idx).map(|s| s.as_str()).unwrap_or("");
                    if h.is_empty() {
                        v.clone()
                    } else {
                        format!("{h}={v}")
                    }
                })
                .collect();
            if pairs.is_empty() {
                continue;
            }
            let line = pairs.join(", ");
            total_bytes += line.len();
            if total_bytes > max_extracted_bytes {
                return Err((
                    IngestionStatus::Oversized,
                    "spreadsheet extracted text exceeds limit".into(),
                ));
            }
            blocks.push(ExtractedBlock {
                text: line,
                locator: DocumentLocator::SpreadsheetRange {
                    sheet: sheet.clone(),
                    cell_range: format!("R{}", r_idx + 1),
                },
            });
        }
    }
    if blocks.is_empty() {
        return Err((
            IngestionStatus::EncryptedOrCorrupt,
            "spreadsheet contained no populated rows".into(),
        ));
    }
    Ok(blocks)
}

fn format_cell_data(d: &Data) -> String {
    match d {
        Data::Empty => String::new(),
        Data::String(s) => s.trim().to_string(),
        Data::Float(f) => format!("{f}"),
        Data::Int(i) => format!("{i}"),
        Data::Bool(b) => format!("{b}"),
        Data::DateTime(dt) => format!("{dt}"),
        Data::DateTimeIso(s) | Data::DurationIso(s) => s.clone(),
        Data::Error(e) => format!("ERR:{e:?}"),
    }
}

pub(super) fn chunk_extracted_blocks(
    format: SupportedFormat,
    blocks: &[ExtractedBlock],
    max_chars: usize,
) -> Vec<(String, DocumentLocator, usize, usize)> {
    let make_cfg = || {
        ChunkConfig::new(max_chars)
            .with_overlap(max_chars / 6)
            .unwrap_or_else(|_| ChunkConfig::new(max_chars))
    };
    let mut out = Vec::new();
    for block in blocks {
        let pieces: Vec<(usize, &str)> = if format == SupportedFormat::Markdown {
            MarkdownSplitter::new(make_cfg())
                .chunk_indices(&block.text)
                .collect()
        } else {
            TextSplitter::new(make_cfg())
                .chunk_indices(&block.text)
                .collect()
        };
        if pieces.is_empty() && !block.text.trim().is_empty() {
            out.push((block.text.clone(), block.locator.clone(), 0, block.text.len()));
        } else {
            for (start, chunk) in pieces {
                let trimmed = chunk.trim();
                if !trimmed.is_empty() {
                    let lead_ws = chunk.len() - chunk.trim_start().len();
                    let abs_start = start + lead_ws;
                    let abs_end = abs_start + trimmed.len();
                    let locator = match &block.locator {
                        DocumentLocator::TextRange {
                            line_start,
                            byte_start,
                            ..
                        } => {
                            let line_offset = block.text[..abs_start]
                                .bytes()
                                .filter(|b| *b == b'\n')
                                .count();
                            let chunk_lines = trimmed.bytes().filter(|b| *b == b'\n').count();
                            let rel_line_start = line_start + line_offset;
                            DocumentLocator::TextRange {
                                line_start: rel_line_start,
                                line_end: rel_line_start + chunk_lines,
                                byte_start: byte_start + abs_start,
                                byte_end: byte_start + abs_end,
                            }
                        }
                        DocumentLocator::PdfPage { page, char_start, .. } => {
                            let char_offset = block.text[..abs_start].chars().count();
                            let chunk_chars = trimmed.chars().count();
                            let rel_char_start = char_start + char_offset;
                            DocumentLocator::PdfPage {
                                page: *page,
                                char_start: rel_char_start,
                                char_end: rel_char_start + chunk_chars,
                            }
                        }
                        other => other.clone(),
                    };
                    out.push((trimmed.to_string(), locator, abs_start, abs_end));
                }
            }
        }
    }
    out
}
