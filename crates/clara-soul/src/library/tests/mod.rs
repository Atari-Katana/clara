mod daemon_tests;
mod markup_tests;

use std::fs;
use std::io::{Cursor, Write};
use std::path::PathBuf;

use zip::write::SimpleFileOptions;
use zip::{CompressionMethod, ZipWriter};

use crate::storage::SoulStore;

use super::*;

pub(super) fn make_temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "clara_lib_unit_{tag}_{}_{}",
        std::process::id(),
        SoulStore::now_secs()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

pub(super) fn build_odt_bytes(content_xml: &str, compression: CompressionMethod) -> Vec<u8> {
    let mut cursor = Cursor::new(Vec::new());
    {
        let mut zw = ZipWriter::new(&mut cursor);
        let opts = SimpleFileOptions::default().compression_method(compression);
        zw.start_file(
            "mimetype",
            SimpleFileOptions::default().compression_method(CompressionMethod::Stored),
        )
        .unwrap();
        zw.write_all(b"application/vnd.oasis.opendocument.text")
            .unwrap();
        zw.start_file("content.xml", opts).unwrap();
        zw.write_all(content_xml.as_bytes()).unwrap();
        zw.finish().unwrap();
    }
    cursor.into_inner()
}

#[test]
fn capability_matrix_is_honest_about_ocr_and_html_odt() {
    let matrix = format_capability_matrix();
    let ocr = matrix.iter().find(|f| f.format.contains("OCR")).unwrap();
    assert!(!ocr.supported);
    let docx = matrix.iter().find(|f| f.format == "docx").unwrap();
    assert!(docx.supported);
    let html = matrix.iter().find(|f| f.format == "html").unwrap();
    assert!(html.supported);
    assert!(html.extractor.contains("quick-xml"));
    let odt = matrix.iter().find(|f| f.format == "odt").unwrap();
    assert!(odt.supported);
    assert!(odt.extractor.contains("zip") && odt.extractor.contains("quick-xml"));
}
