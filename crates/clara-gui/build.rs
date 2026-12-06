use std::env;
use std::path::{Path, PathBuf};

fn main() {
    #[cfg(target_os = "linux")]
    ensure_xkbcommon_x11_soname_link();
}

#[cfg(target_os = "linux")]
fn ensure_xkbcommon_x11_soname_link() {
    let search_dirs = ["/usr/lib64", "/usr/lib/x86_64-linux-gnu", "/usr/lib"];
    let unversioned_exists = search_dirs
        .iter()
        .any(|d| Path::new(d).join("libxkbcommon-x11.so").exists());
    if unversioned_exists {
        return;
    }

    let Some(so0_path) = search_dirs
        .iter()
        .map(|d| Path::new(d).join("libxkbcommon-x11.so.0"))
        .find(|p| p.exists())
    else {
        return;
    };

    let Ok(out_dir) = env::var("OUT_DIR") else {
        return;
    };
    let out_path = PathBuf::from(&out_dir);
    let dst = out_path.join("libxkbcommon-x11.so");
    if dst.exists() || std::fs::symlink_metadata(&dst).is_ok() {
        let _ = std::fs::remove_file(&dst);
    }
    if std::os::unix::fs::symlink(&so0_path, &dst).is_ok() {
        println!("cargo:rustc-link-search=native={}", out_path.display());
    }
}
