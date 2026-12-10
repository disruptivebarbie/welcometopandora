//! Opt-in private attachment publication. A frontend never starts a daemon.
use crate::App;
use anyhow::{ensure, Result};
use serde_json::json;
use std::{fs, io::Write, path::PathBuf};
pub struct Published {
    path: PathBuf,
    generation: String,
}
impl Drop for Published {
    fn drop(&mut self) {
        let current = fs::read(&self.path)
            .ok()
            .and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok());
        if current.is_some_and(|v| v["generation"] == self.generation) {
            let _ = fs::remove_file(&self.path);
        }
        let _ = fs::remove_file(
            self.path
                .with_file_name(format!("{}.token", self.generation)),
        );
    }
}
pub fn publish(app: &App) -> Result<Option<Published>> {
    let Some(dir) = std::env::var_os("DK_IDE_ATTACH_DIR") else {
        return Ok(None);
    };
    let dir = PathBuf::from(dir);
    ensure!(dir.is_absolute(), "attachment directory must be absolute");
    if !dir.exists() {
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            fs::DirBuilder::new().mode(0o700).create(&dir)?;
        }
    }
    let meta = fs::symlink_metadata(&dir)?;
    ensure!(
        meta.is_dir() && !meta.file_type().is_symlink(),
        "attachment directory must be a real directory"
    );
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        ensure!(
            meta.uid() == unsafe { libc::geteuid() } && meta.mode() & 0o077 == 0,
            "attachment directory must be owner-only (0700)"
        );
    }
    let token_path = dir.join(format!("{}.token", app.generation));
    let mut token = tempfile::NamedTempFile::new_in(&dir)?;
    token.write_all(app.token.as_bytes())?;
    token.as_file().sync_all()?;
    token.persist(&token_path)?;
    let path = dir.join("attachment.json");
    let published = Published {
        path: path.clone(),
        generation: app.generation.clone(),
    };
    let mut file = tempfile::NamedTempFile::new_in(&dir)?;
    serde_json::to_writer(
        &mut file,
        &json!({"version":1,"protocol":1,"generation":app.generation,
        "workspace_id":app.workspace.notebook_identity(),"workspace":app.workspace.root,
        "endpoint":app.origin,"credential_file":token_path,"capabilities":app.capabilities()}),
    )?;
    file.as_file().sync_all()?;
    file.persist(&path)?;
    fs::File::open(&dir)?.sync_all()?;
    Ok(Some(published))
}
