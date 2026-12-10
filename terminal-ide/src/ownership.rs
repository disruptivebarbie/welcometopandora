//! Kernel-held shell ownership, shared by native and bind-mounted containers.
//! The inode is never unlinked: unlinking a flock file would permit two owners.
use anyhow::{ensure, Context, Result};
use std::{fs::File, path::Path};

#[cfg(unix)]
pub fn acquire(root: &Path) -> Result<File> {
    use std::os::fd::AsRawFd;
    use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
    let path = root.join(".pandora-shell.lock");
    let file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .mode(0o600)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
        .open(path)
        .context("open workspace shell ownership lock")?;
    let meta = file.metadata()?;
    ensure!(
        meta.is_file() && meta.uid() == unsafe { libc::geteuid() } && meta.mode() & 0o077 == 0,
        "workspace shell lock must be a private regular file owned by this user"
    );
    ensure!(
        unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } == 0,
        "workspace already has a shell owner; attach to the existing daemon or stop its owning service. For Singularity: python3 iac/containers/pod.py release. Do not delete .pandora-shell.lock"
    );
    Ok(file)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exclusive_until_owner_drops() {
        let root = tempfile::tempdir().unwrap();
        let first = acquire(root.path()).unwrap();
        assert!(acquire(root.path()).is_err());
        drop(first);
        assert!(acquire(root.path()).is_ok());
    }
    #[test]
    fn symlink_and_public_lock_rejected() {
        use std::os::unix::fs::{symlink, PermissionsExt};
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join(".pandora-shell.lock");
        symlink("/dev/null", &path).unwrap();
        assert!(acquire(root.path()).is_err());
        std::fs::remove_file(&path).unwrap();
        std::fs::write(&path, "").unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o644)).unwrap();
        assert!(acquire(root.path()).is_err());
    }
}
