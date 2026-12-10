//! Opt-in v1 workspace journal. Atomic replacement, owner-only files, single writer.
use super::{now, Journal, VERSION};
use anyhow::{bail, Context, Result};
#[cfg(unix)]
use std::os::unix::{
    fs::{MetadataExt, OpenOptionsExt, PermissionsExt},
    io::AsRawFd,
};
use std::{
    fs::{self, File, OpenOptions},
    io::Write,
    path::{Path, PathBuf},
};
pub struct Store {
    path: PathBuf,
    _lock: File,
    pub retention_ms: u64,
    saved_seq: std::sync::Mutex<Option<u64>>,
}
impl Store {
    pub fn open(root: &Path, workspace: &str, retention_days: u64) -> Result<Self> {
        if workspace.is_empty()
            || workspace.len() > 128
            || !workspace
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
        {
            bail!("invalid notebook workspace identity");
        }
        if !(1..=3650).contains(&retention_days) {
            bail!("notebook retention must be 1..3650 days");
        }
        if !root.is_absolute() {
            bail!("DK_IDE_NOTEBOOK_DIR must be absolute");
        }
        if !root.exists() {
            #[cfg(unix)]
            {
                use std::os::unix::fs::DirBuilderExt;
                fs::DirBuilder::new()
                    .recursive(true)
                    .mode(0o700)
                    .create(root)?;
            }
            #[cfg(not(unix))]
            fs::create_dir_all(root)?;
        }
        private(root, true)?;
        let path = root.join(format!("{workspace}.json"));
        let lock_path = root.join(format!("{workspace}.lock"));
        let mut options = OpenOptions::new();
        options.read(true).write(true).create(true);
        #[cfg(unix)]
        options.mode(0o600).custom_flags(libc::O_NOFOLLOW);
        let lock = options.open(&lock_path)?;
        private(&lock_path, false)?;
        #[cfg(unix)]
        if unsafe { libc::flock(lock.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } != 0 {
            bail!("notebook journal already open by another daemon");
        }
        Ok(Self {
            path,
            _lock: lock,
            saved_seq: std::sync::Mutex::new(None),
            retention_ms: retention_days * 86_400_000,
        })
    }
    pub fn load(&self, workspace: &str) -> Result<Journal> {
        match fs::symlink_metadata(&self.path) {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                return Ok(Journal::new(workspace.into()))
            }
            Err(e) => return Err(e.into()),
            Ok(_) => (),
        }
        private(&self.path, false)?;
        if fs::metadata(&self.path)?.len() > 32 * 1024 * 1024 {
            bail!("notebook journal exceeds storage limit");
        }
        let mut journal: Journal = serde_json::from_reader(File::open(&self.path)?)
            .context("invalid notebook journal; preserve the file for recovery")?;
        if journal.document.version != VERSION || journal.document.workspace_id != workspace {
            bail!("unsupported notebook storage version or mismatched workspace identity");
        }
        // The journal is local data, not a command recovery queue.
        let cutoff = now().saturating_sub(self.retention_ms);
        let expired: Vec<_> = journal
            .document
            .cells
            .iter()
            .filter(|c| c.submitted_at < cutoff)
            .map(|c| c.id.clone())
            .collect();
        for id in expired {
            journal.emit(Some(id), super::Change::Evicted);
        }
        // Old event payloads can contain evicted text. Retention clears replay too.
        journal.events.clear();
        journal.event_bytes = 0;
        journal.retain(None);
        journal.restart();
        Ok(journal)
    }
    pub fn save(&self, journal: &Journal) -> Result<()> {
        let mut saved = self.saved_seq.lock().unwrap();
        if saved.is_some_and(|seq| seq > journal.document.seq) {
            return Ok(());
        }
        let root = self.path.parent().unwrap();
        let mut temp = tempfile::NamedTempFile::new_in(root)?;
        #[cfg(unix)]
        temp.as_file()
            .set_permissions(fs::Permissions::from_mode(0o600))?;
        serde_json::to_writer(&mut temp, journal)?;
        temp.flush()?;
        temp.as_file().sync_all()?;
        temp.persist(&self.path).map_err(|e| e.error)?;
        File::open(root)?.sync_all()?;
        *saved = Some(journal.document.seq);
        Ok(())
    }
}
fn private(path: &Path, directory: bool) -> Result<()> {
    let meta = fs::symlink_metadata(path)?;
    if meta.file_type().is_symlink()
        || (directory && !meta.is_dir())
        || (!directory && !meta.is_file())
    {
        bail!("notebook storage must be a regular owner-only file/directory");
    }
    #[cfg(unix)]
    if meta.uid() != unsafe { libc::geteuid() } || meta.mode() & 0o077 != 0 {
        bail!("notebook storage requires owner-only permissions (directory 0700, file 0600)");
    }
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn atomic_roundtrip_version_and_writer_fencing() {
        let dir = tempfile::tempdir().unwrap();
        #[cfg(unix)]
        fs::set_permissions(dir.path(), fs::Permissions::from_mode(0o700)).unwrap();
        let store = Store::open(dir.path(), "workspace", 30).unwrap();
        assert!(Store::open(dir.path(), "workspace", 30).is_err());
        let journal = Journal::new("workspace".into());
        store.save(&journal).unwrap();
        let loaded = store.load("workspace").unwrap();
        assert_ne!(loaded.document.session_id, journal.document.session_id);
        assert!(store.load("another-workspace").is_err());
        let mut invalid = journal;
        invalid.document.version = 99;
        store.save(&invalid).unwrap();
        assert!(store.load("workspace").is_err());
    }
    #[test]
    fn an_older_background_flush_cannot_overwrite_final_state() {
        let dir = tempfile::tempdir().unwrap();
        #[cfg(unix)]
        fs::set_permissions(dir.path(), fs::Permissions::from_mode(0o700)).unwrap();
        let store = Store::open(dir.path(), "ordered", 30).unwrap();
        let mut journal = Journal::new("ordered".into());
        journal.document.seq = 2;
        store.save(&journal).unwrap();
        journal.document.seq = 1;
        store.save(&journal).unwrap();
        let saved: Journal = serde_json::from_reader(File::open(&store.path).unwrap()).unwrap();
        assert_eq!(saved.document.seq, 2);
        assert!(Store::open(dir.path(), "../escape", 30).is_err());
        assert!(Store::open(dir.path(), "bad-age", 0).is_err());
    }
    #[cfg(unix)]
    #[test]
    fn rejects_public_storage_and_symlinks() {
        let dir = tempfile::tempdir().unwrap();
        fs::set_permissions(dir.path(), fs::Permissions::from_mode(0o755)).unwrap();
        assert!(Store::open(dir.path(), "x", 1).is_err());
        fs::set_permissions(dir.path(), fs::Permissions::from_mode(0o700)).unwrap();
        std::os::unix::fs::symlink("/etc/passwd", dir.path().join("x.json")).unwrap();
        let store = Store::open(dir.path(), "x", 1).unwrap();
        assert!(store.load("x").is_err());
    }
}
