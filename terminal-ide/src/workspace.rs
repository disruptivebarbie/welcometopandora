use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::{Read, Write},
    path::{Component, Path, PathBuf},
};

pub const MAX_FILE: u64 = 1024 * 1024;
pub struct Workspace {
    pub root: PathBuf,
    remote: Option<crate::transport::Remote>,
}
#[derive(Debug, Serialize, Deserialize)]
pub struct Document {
    pub path: String,
    pub text: String,
    pub hash: String,
}
#[derive(Serialize, Deserialize)]
pub struct FileList {
    pub files: Vec<String>,
    pub truncated: bool,
    pub skipped_errors: usize,
}
fn hash(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}
impl Workspace {
    pub fn new(root: &Path) -> Result<Self> {
        let root = root.canonicalize()?;
        if !root.is_dir() {
            bail!("workspace must be a directory");
        }
        Ok(Self { root, remote: None })
    }
    pub fn remote(config: crate::transport::Remote) -> Result<Self> {
        config.validate()?;
        let ws = Self {
            root: config.root.clone(),
            remote: Some(config),
        };
        ws.remote
            .as_ref()
            .unwrap()
            .call::<serde_json::Value>(serde_json::json!({"op":"check"}))?;
        Ok(ws)
    }
    pub fn supports_sync(&self) -> bool {
        self.remote
            .as_ref()
            .is_some_and(|remote| remote.supports_sync())
    }
    pub fn sync_command(&self, source: &Path, preview: bool) -> Result<std::process::Command> {
        self.remote
            .as_ref()
            .context("rsync requires an SSH workspace")?
            .sync_command(source, preview)
    }
    pub fn notebook_identity(&self) -> String {
        // Include connection identity: identical paths on distinct hosts are distinct workspaces.
        hash(&serde_json::to_vec(&(self.root.clone(), &self.remote)).unwrap())
    }
    pub fn kind(&self) -> &str {
        if self.remote.is_some() {
            "remote"
        } else {
            "local"
        }
    }
    pub fn command(&self, shell: &str) -> Result<portable_pty::CommandBuilder> {
        let script = crate::shell::launch(shell);
        if let Some(remote) = &self.remote {
            return remote.terminal(&script);
        }
        let mut command = portable_pty::CommandBuilder::new("/bin/sh");
        command.args(["-c", &script]);
        command.cwd(&self.root);
        Ok(command)
    }
    fn resolve(&self, path: &str) -> Result<PathBuf> {
        if path.is_empty()
            || !Path::new(path)
                .components()
                .all(|c| matches!(c, Component::Normal(_)))
        {
            bail!("only workspace-relative file paths are accepted");
        }
        let mut resolved = self.root.clone();
        for component in Path::new(path).components() {
            resolved.push(component);
            if fs::symlink_metadata(&resolved)?.file_type().is_symlink() {
                bail!("symlinks are excluded");
            }
        }
        let resolved = resolved.canonicalize()?;
        if !resolved.starts_with(&self.root) || !resolved.is_file() {
            bail!("file outside workspace or not regular");
        }
        Ok(resolved)
    }
    pub fn read(&self, path: &str) -> Result<Document> {
        if let Some(remote) = &self.remote {
            return remote.call(serde_json::json!({"op":"read", "path":path}));
        }
        let resolved = self.resolve(path)?;
        let mut bytes = Vec::new();
        fs::File::open(resolved)?
            .take(MAX_FILE + 1)
            .read_to_end(&mut bytes)?;
        if bytes.len() as u64 > MAX_FILE {
            bail!("file exceeds 1 MiB editor limit");
        }
        let digest = hash(&bytes);
        let text = String::from_utf8(bytes).context("editor supports UTF-8 files only")?;
        if text.contains('\0') {
            bail!("binary file");
        }
        Ok(Document {
            path: path.into(),
            text,
            hash: digest,
        })
    }
    pub fn save(&self, doc: Document) -> Result<Document> {
        if let Some(remote) = &self.remote {
            return remote.call(serde_json::json!({"op":"save", "document":doc}));
        }
        if doc.text.len() as u64 > MAX_FILE {
            bail!("file exceeds 1 MiB editor limit");
        }
        let old = self.read(&doc.path)?;
        if old.hash != doc.hash {
            bail!("conflict: file changed on disk; buffer retained, reopen to compare");
        }
        let resolved = self.resolve(&doc.path)?;
        let mut temp = tempfile::NamedTempFile::new_in(resolved.parent().unwrap())?;
        temp.as_file()
            .set_permissions(fs::metadata(&resolved)?.permissions())?;
        temp.write_all(doc.text.as_bytes())?;
        temp.as_file().sync_all()?;
        // Detect ordinary external edits while writing the temporary file.
        if self.read(&doc.path)?.hash != doc.hash {
            bail!("conflict: file changed during save");
        }
        temp.persist(&resolved)?;
        fs::File::open(resolved.parent().unwrap())?.sync_all()?;
        self.read(&doc.path)
    }
    pub fn files(&self) -> Result<FileList> {
        if let Some(remote) = &self.remote {
            return remote.call(serde_json::json!({"op":"files"}));
        }
        let mut files = Vec::new();
        let mut truncated = false;
        let mut skipped_errors = 0;
        let walker = ignore::WalkBuilder::new(&self.root)
            .hidden(false)
            .require_git(false)
            .max_depth(Some(32))
            .filter_entry(|e| {
                !matches!(
                    e.file_name().to_str(),
                    Some(".git" | "target" | "node_modules" | ".env")
                )
            })
            .build();
        for (count, item) in walker.enumerate() {
            if count >= 20000 || files.len() >= 2000 {
                truncated = true;
                break;
            }
            match item {
                Ok(e) if e.file_type().is_some_and(|f| f.is_file()) => {
                    if let Ok(p) = e.path().strip_prefix(&self.root) {
                        files.push(p.to_string_lossy().into_owned());
                    }
                }
                Err(_) => skipped_errors += 1,
                _ => (),
            }
        }
        files.sort();
        Ok(FileList {
            files,
            truncated,
            skipped_errors,
        })
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn save_preserves_bytes_and_rejects_conflicts() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("a.rs");
        fs::write(&p, "α\r\n").unwrap();
        let ws = Workspace::new(dir.path()).unwrap();
        let mut doc = ws.read("a.rs").unwrap();
        assert_eq!(doc.text, "α\r\n");
        doc.text = "β\r\n".into();
        let mut doc = ws.save(doc).unwrap();
        assert_eq!(fs::read(&p).unwrap(), "β\r\n".as_bytes());
        fs::write(&p, "external").unwrap();
        doc.text = "overwrite".into();
        assert!(ws.save(doc).unwrap_err().to_string().contains("conflict"));
        assert_eq!(fs::read_to_string(p).unwrap(), "external");
    }
    #[test]
    fn rejects_escape_and_large_files() {
        let dir = tempfile::tempdir().unwrap();
        let ws = Workspace::new(dir.path()).unwrap();
        assert!(ws.read("../outside").is_err());
        assert!(ws.read("/etc/passwd").is_err());
        std::os::unix::fs::symlink("/etc/passwd", dir.path().join("link")).unwrap();
        assert!(ws.read("link").is_err());
        fs::write(dir.path().join("large"), vec![b'x'; MAX_FILE as usize + 1]).unwrap();
        assert!(ws.read("large").is_err());
    }
}

/// Exact source context. Line numbers are one-based and inclusive; text keeps
/// original line endings. The hash identifies the entire file, not the excerpt.
#[derive(Serialize)]
pub struct RangeDocument {
    pub path: String,
    pub hash: String,
    pub start: usize,
    pub end: usize,
    pub text: String,
}
#[derive(Deserialize)]
pub struct Replacement {
    pub start_byte: usize,
    pub end_byte: usize,
    pub text: String,
}
#[derive(Deserialize)]
pub struct Patch {
    pub path: String,
    pub hash: String,
    pub replacements: Vec<Replacement>,
}
impl Workspace {
    pub fn range(
        &self,
        path: &str,
        start: usize,
        end: usize,
        version: &str,
    ) -> Result<RangeDocument> {
        let doc = self.read(path)?;
        if doc.hash != version {
            bail!("conflict: requested source version has changed");
        }
        let lines: Vec<&str> = doc.text.split_inclusive('\n').collect();
        if start == 0 || end < start || end > lines.len() || end - start >= 2000 {
            bail!("invalid range: use 1-based inclusive lines, at most 2000");
        }
        Ok(RangeDocument {
            text: lines[start - 1..end].concat(),
            path: doc.path,
            hash: doc.hash,
            start,
            end,
        })
    }
    /// Validate a complete single-file patch before changing anything. Byte
    /// offsets always refer to the reviewed base version, never evolving text.
    pub fn preview(&self, patch: Patch) -> Result<Document> {
        let mut doc = self.read(&patch.path)?;
        if doc.hash != patch.hash {
            bail!("conflict: patch base changed; regenerate against current source");
        }
        if patch.replacements.is_empty() || patch.replacements.len() > 1000 {
            bail!("patch must contain 1..1000 replacements");
        }
        let mut previous_end = 0;
        let mut previous_start = None;
        let mut size = doc.text.len();
        for edit in &patch.replacements {
            if edit.start_byte < previous_end
                || previous_start == Some(edit.start_byte)
                || edit.end_byte < edit.start_byte
                || edit.end_byte > doc.text.len()
                || !doc.text.is_char_boundary(edit.start_byte)
                || !doc.text.is_char_boundary(edit.end_byte)
                || edit.text.contains('\0')
            {
                bail!("patch offsets must be sorted, nonoverlapping UTF-8 boundaries");
            }
            size = size
                .checked_sub(edit.end_byte - edit.start_byte)
                .and_then(|n| n.checked_add(edit.text.len()))
                .ok_or_else(|| anyhow::anyhow!("patch size overflow"))?;
            previous_end = edit.end_byte;
            previous_start = Some(edit.start_byte);
        }
        if size as u64 > MAX_FILE {
            bail!("patched file exceeds 1 MiB editor limit");
        }
        for edit in patch.replacements.into_iter().rev() {
            doc.text
                .replace_range(edit.start_byte..edit.end_byte, &edit.text);
        }
        // Retain the base hash: save performs the compare-and-swap check again.
        Ok(doc)
    }
    pub fn apply_patch(&self, patch: Patch) -> Result<Document> {
        self.save(self.preview(patch)?)
    }
}

#[cfg(test)]
mod context_tests {
    use super::*;
    #[test]
    fn exact_context_and_reviewed_patch_reject_concurrent_edits() {
        let dir = tempfile::tempdir().unwrap();
        fs::write(dir.path().join("main.rs"), "α\r\nsecond\nlast").unwrap();
        let ws = Workspace::new(dir.path()).unwrap();
        let base = ws.read("main.rs").unwrap();
        assert_eq!(
            ws.range("main.rs", 1, 2, &base.hash).unwrap().text,
            "α\r\nsecond\n"
        );
        assert!(ws.range("main.rs", 0, 1, &base.hash).is_err());
        let patch = || Patch {
            path: "main.rs".into(),
            hash: base.hash.clone(),
            replacements: vec![Replacement {
                start_byte: 4,
                end_byte: 10,
                text: "changed".into(),
            }],
        };
        assert_eq!(ws.preview(patch()).unwrap().text, "α\r\nchanged\nlast");
        assert_eq!(ws.read("main.rs").unwrap().hash, base.hash);
        fs::write(dir.path().join("main.rs"), "human edit").unwrap();
        assert!(ws.apply_patch(patch()).is_err());
        assert!(ws.range("main.rs", 1, 1, &base.hash).is_err());
        assert_eq!(ws.read("main.rs").unwrap().text, "human edit");
    }
    #[test]
    fn patch_rejects_split_unicode_and_overlapping_edits() {
        let dir = tempfile::tempdir().unwrap();
        fs::write(dir.path().join("a"), "αbc").unwrap();
        let ws = Workspace::new(dir.path()).unwrap();
        let doc = ws.read("a").unwrap();
        assert!(ws
            .preview(Patch {
                path: "a".into(),
                hash: doc.hash.clone(),
                replacements: vec![Replacement {
                    start_byte: 1,
                    end_byte: 2,
                    text: "".into()
                }]
            })
            .is_err());
        assert!(ws
            .preview(Patch {
                path: "a".into(),
                hash: doc.hash,
                replacements: vec![
                    Replacement {
                        start_byte: 0,
                        end_byte: 3,
                        text: "".into()
                    },
                    Replacement {
                        start_byte: 2,
                        end_byte: 4,
                        text: "".into()
                    }
                ]
            })
            .is_err());
    }
}
