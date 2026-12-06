mod durability_tests;
mod scheduler_store_tests;
mod streaming_tests;

use std::fs;
use std::path::PathBuf;

pub(crate) fn temp_dir(tag: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!("clara_io_{tag}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&p);
    fs::create_dir_all(&p).unwrap();
    p
}
