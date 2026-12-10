use crate::persistence::repository::PersistenceError;
use rusqlite::{backup::Backup, Connection};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

/// Creates an atomic online SQLite backup of the main state database plus copies
/// per-persona Palace database directories into `backup_dir`.
pub fn create_backup(
    conn: &Arc<Mutex<Connection>>,
    palace_data_dir: &Path,
    backup_dir: &Path,
) -> Result<PathBuf, PersistenceError> {
    std::fs::create_dir_all(backup_dir)?;
    let state_dest = backup_dir.join("clara_state.db");
    {
        let src = conn.lock().map_err(|_| PersistenceError::LockPoisoned)?;
        let mut dst = Connection::open(&state_dest)?;
        let backup = Backup::new(&src, &mut dst)?;
        backup.run_to_completion(32, Duration::from_millis(5), None)?;
    }
    let palace_backup = backup_dir.join("palace");
    if palace_data_dir.exists() {
        copy_dir_recursive(palace_data_dir, &palace_backup)?;
    }
    Ok(backup_dir.to_path_buf())
}

/// Restores `clara_state.db` and per-persona Palace databases from `backup_dir`.
pub fn restore_backup(
    backup_dir: &Path,
    conn: &Arc<Mutex<Connection>>,
    palace_data_dir: &Path,
) -> Result<(), PersistenceError> {
    let state_src = backup_dir.join("clara_state.db");
    if !state_src.exists() {
        return Err(PersistenceError::Io(std::io::Error::new(
            std::io::ErrorKind::NotFound,
            format!("missing backup database {}", state_src.display()),
        )));
    }
    {
        let src = Connection::open(&state_src)?;
        let mut dst = conn.lock().map_err(|_| PersistenceError::LockPoisoned)?;
        let backup = Backup::new(&src, &mut dst)?;
        backup.run_to_completion(32, Duration::from_millis(5), None)?;
    }
    let palace_src = backup_dir.join("palace");
    if palace_src.exists() {
        copy_dir_recursive(&palace_src, palace_data_dir)?;
    }
    Ok(())
}

fn copy_dir_recursive(src: &Path, dst: &Path) -> Result<(), std::io::Error> {
    std::fs::create_dir_all(dst)?;
    for entry in std::fs::read_dir(src)? {
        let entry = entry?;
        let file_type = entry.file_type()?;
        let dst_path = dst.join(entry.file_name());
        if file_type.is_dir() {
            copy_dir_recursive(&entry.path(), &dst_path)?;
        } else if file_type.is_file() {
            // Skip SQLite WAL/SHM sidecars if copying offline; main .db is copied cleanly.
            let name = entry.file_name();
            let name_s = name.to_string_lossy();
            if name_s.ends_with("-wal") || name_s.ends_with("-shm") {
                continue;
            }
            std::fs::copy(entry.path(), dst_path)?;
        }
    }
    Ok(())
}
