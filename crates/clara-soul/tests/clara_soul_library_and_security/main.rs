mod daemon_security_tests;
mod formats_tests;

use std::fs;
use std::io::{Cursor, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use docx_rs::{Docx, Paragraph, Run, Table, TableCell, TableRow};
use lopdf::content::{Content, Operation};
use lopdf::{dictionary, Document, Object, Stream};
use zip::write::SimpleFileOptions;
use zip::{CompressionMethod, ZipWriter};

static TEST_TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

pub(crate) fn temp_dir(tag: &str) -> PathBuf {
    let seq = TEST_TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let p = std::env::temp_dir().join(format!("clara_lib_{tag}_{}_{seq}", std::process::id()));
    let _ = fs::remove_dir_all(&p);
    fs::create_dir_all(&p).unwrap();
    p
}

pub(crate) fn build_real_pdf_bytes(text: Option<&str>) -> Vec<u8> {
    let mut doc = Document::with_version("1.5");
    let pages_id = doc.new_object_id();
    let font_id = doc.add_object(dictionary! {
        "Type" => "Font",
        "Subtype" => "Type1",
        "BaseFont" => "Helvetica",
    });
    let resources_id = doc.add_object(dictionary! {
        "Font" => dictionary! { "F1" => font_id },
    });
    let ops = if let Some(txt) = text {
        vec![
            Operation::new("BT", vec![]),
            Operation::new("Tf", vec!["F1".into(), 12.into()]),
            Operation::new("Td", vec![50.into(), 700.into()]),
            Operation::new("Tj", vec![Object::string_literal(txt)]),
            Operation::new("ET", vec![]),
        ]
    } else {
        vec![] // scanned/image-only PDF with zero text operators
    };
    let content = Content { operations: ops };
    let content_id = doc.add_object(Stream::new(dictionary! {}, content.encode().unwrap()));
    let page_id = doc.add_object(dictionary! {
        "Type" => "Page",
        "Parent" => pages_id,
        "Contents" => content_id,
    });
    let pages = dictionary! {
        "Type" => "Pages",
        "Kids" => vec![page_id.into()],
        "Count" => 1,
        "Resources" => resources_id,
        "MediaBox" => vec![0.into(), 0.into(), 612.into(), 792.into()],
    };
    doc.objects.insert(pages_id, Object::Dictionary(pages));
    let catalog_id = doc.add_object(dictionary! {
        "Type" => "Catalog",
        "Pages" => pages_id,
    });
    doc.trailer.set("Root", catalog_id);
    let mut buf = Vec::new();
    doc.save_to(&mut buf).unwrap();
    buf
}

pub(crate) fn build_real_docx_bytes() -> Vec<u8> {
    let mut buf = Cursor::new(Vec::new());
    let table = Table::new(vec![
        TableRow::new(vec![
            TableCell::new()
                .add_paragraph(Paragraph::new().add_run(Run::new().add_text("Metric"))),
            TableCell::new()
                .add_paragraph(Paragraph::new().add_run(Run::new().add_text("Budget"))),
        ]),
        TableRow::new(vec![
            TableCell::new().add_paragraph(Paragraph::new().add_run(Run::new().add_text("VRAM"))),
            TableCell::new()
                .add_paragraph(Paragraph::new().add_run(Run::new().add_text("16 GB"))),
        ]),
    ]);
    Docx::new()
        .add_paragraph(
            Paragraph::new()
                .style("Heading1")
                .add_run(Run::new().add_text("Hardware Specification")),
        )
        .add_paragraph(
            Paragraph::new().add_run(Run::new().add_text("Clara runs locally on Ryzen 9 5900X.")),
        )
        .add_table(table)
        .build()
        .pack(&mut buf)
        .unwrap();
    buf.into_inner()
}

pub(crate) fn build_real_odt_bytes(xml: &str, method: CompressionMethod) -> Vec<u8> {
    let mut buf = Cursor::new(Vec::new());
    {
        let mut zw = ZipWriter::new(&mut buf);
        zw.start_file(
            "mimetype",
            SimpleFileOptions::default().compression_method(CompressionMethod::Stored),
        )
        .unwrap();
        zw.write_all(b"application/vnd.oasis.opendocument.text")
            .unwrap();
        zw.start_file(
            "content.xml",
            SimpleFileOptions::default().compression_method(method),
        )
        .unwrap();
        zw.write_all(xml.as_bytes()).unwrap();
        zw.finish().unwrap();
    }
    buf.into_inner()
}
