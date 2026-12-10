pub mod application;
pub mod audio;
pub mod configuration;
pub mod core;
pub mod diagnostics;
pub mod inference;
pub mod memory;
pub mod persistence;
pub mod personality;
pub mod ui;

pub fn crate_banner() -> &'static str {
    "clara-companion"
}
