//! Execute the same workspace helper remotely, keeping paths and conflict checks
//! on the machine that owns the files. No local directory mirror is involved.
use anyhow::{bail, Context, Result};
use serde::{de::DeserializeOwned, Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    io::{Read, Write},
    path::PathBuf,
    process::{Command, Stdio},
};

#[derive(Deserialize, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Connection {
    Docker {
        container: String,
        #[serde(default = "socket")]
        socket: String,
        #[serde(default = "docker_user")]
        user: String,
    },
    Ssh {
        host: String,
        user: String,
        #[serde(default = "port")]
        port: u16,
        identity_file: Option<PathBuf>,
        known_hosts_file: Option<PathBuf>,
    },
}
fn docker_user() -> String {
    "dev".into()
}
fn socket() -> String {
    "unix:///var/run/docker.sock".into()
}
fn port() -> u16 {
    22
}
#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Remote {
    pub root: PathBuf,
    #[serde(default = "helper")]
    helper: String,
    pub shell: Option<String>,
    connection: Connection,
    // Client presentation/storage settings must not change remote history identity.
    #[serde(default, skip_serializing)]
    pub notebook: crate::notebook_config::NotebookConfig,
    #[serde(default, skip_serializing)]
    pub display: Option<DisplayConfig>,
}
/// Local Compose presentation; deliberately excluded from remote identity.
#[derive(Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum DisplayConfig {
    Tui { port: std::num::NonZeroU16 },
}

impl DisplayConfig {
    pub fn port(&self) -> u16 {
        match self {
            Self::Tui { port } => port.get(),
        }
    }
}

fn helper() -> String {
    "/usr/local/bin/dk-terminal-ide".into()
}
pub fn quote(s: &str) -> String {
    format!("'{}'", s.replace('\'', "'\\''"))
}
impl Remote {
    pub fn validate(&self) -> Result<()> {
        if !self.root.is_absolute() || !self.helper.starts_with('/') {
            bail!("remote root and helper must be absolute paths");
        }
        match &self.connection {
            Connection::Docker {
                container,
                socket,
                user,
            } => {
                if user.is_empty()
                    || !user
                        .chars()
                        .all(|c| c.is_ascii_alphanumeric() || "_-:".contains(c))
                {
                    bail!("invalid Docker user");
                }
                if container.is_empty()
                    || container.starts_with('-')
                    || !container
                        .chars()
                        .all(|c| c.is_ascii_alphanumeric() || "_.-".contains(c))
                {
                    bail!("invalid container name");
                }
                if !socket.starts_with("unix:///") {
                    bail!("Docker connection requires an absolute Unix socket");
                }
            }
            Connection::Ssh {
                host, user, port, ..
            } => {
                if *port == 0
                    || host.is_empty()
                    || user.is_empty()
                    || !host
                        .chars()
                        .all(|c| c.is_ascii_alphanumeric() || ".-:".contains(c))
                    || host.starts_with('-')
                    || !user
                        .chars()
                        .all(|c| c.is_ascii_alphanumeric() || "_-".contains(c))
                    || user.starts_with('-')
                {
                    bail!("invalid SSH host, user or port");
                }
            }
        }
        Ok(())
    }
    fn argv(&self, tty: bool, script: &str) -> Vec<String> {
        match &self.connection {
            Connection::Docker {
                container,
                socket,
                user,
            } => vec![
                "docker".into(),
                "--host".into(),
                socket.clone(),
                "exec".into(),
                if tty { "-it" } else { "-i" }.into(),
                "--user".into(),
                user.clone(),
                "--workdir".into(),
                self.root.to_string_lossy().into_owned(),
                container.clone(),
                "/bin/sh".into(),
                "-c".into(),
                script.into(),
            ],
            Connection::Ssh {
                host,
                user,
                port,
                identity_file,
                known_hosts_file,
            } => {
                let mut args = vec![
                    "ssh".into(),
                    if tty { "-tt" } else { "-T" }.into(),
                    "-oBatchMode=yes".into(),
                    "-oStrictHostKeyChecking=yes".into(),
                    "-oConnectTimeout=10".into(),
                    "-oServerAliveInterval=15".into(),
                    "-oServerAliveCountMax=2".into(),
                    "-p".into(),
                    port.to_string(),
                    "-l".into(),
                    user.clone(),
                ];
                if let Some(key) = identity_file {
                    args.extend([
                        "-oIdentitiesOnly=yes".into(),
                        "-i".into(),
                        key.to_string_lossy().into_owned(),
                    ]);
                }
                if let Some(hosts) = known_hosts_file {
                    args.extend([
                        "-o".into(),
                        format!(
                            "UserKnownHostsFile=\"{}\"",
                            hosts
                                .to_string_lossy()
                                .replace('\\', "\\\\")
                                .replace('"', "\\\"")
                        ),
                    ]);
                }
                args.extend([
                    host.clone(),
                    format!("cd {} && {}", quote(&self.root.to_string_lossy()), script),
                ]);
                args
            }
        }
    }
    pub fn supports_sync(&self) -> bool {
        matches!(self.connection, Connection::Ssh { .. })
    }
    pub fn sync_command(&self, source: &std::path::Path, preview: bool) -> Result<Command> {
        self.validate()?;
        let Connection::Ssh { host, .. } = &self.connection else {
            bail!("rsync requires an SSH workspace");
        };
        if !source.is_absolute() {
            bail!("local source must be an absolute directory path");
        }
        let source = source
            .canonicalize()
            .context("open local source directory")?;
        if !source.is_dir() {
            bail!("local source must be a directory");
        }
        // Reuse all SSH security/authentication options. rsync supplies host and command.
        let mut ssh = self.argv(false, "");
        ssh.truncate(ssh.len() - 2);
        // rsync's -e parser escapes quotes by doubling them (not shell backslashes).
        let shell = ssh
            .iter()
            .map(|arg| format!("'{}'", arg.replace('\'', "''")))
            .collect::<Vec<_>>()
            .join(" ");
        let host = if host.contains(':') {
            format!("[{host}]")
        } else {
            host.clone()
        };
        let mut cmd = Command::new("rsync");
        cmd.args([
            "-rlptz",
            "--safe-links",
            "--itemize-changes",
            "--stats",
            "--timeout=60",
            "--exclude=.git/",
            "--exclude=node_modules/",
            "--exclude=target/",
            "--exclude=.env",
            "-e",
            &shell,
        ]);
        // macOS ships rsync implementations without --protect-args/--outbuf.
        // Keep the workspace path out of rsync's remote argument serialization:
        // SSH runs this quoted command, then rsync receives only a fixed "./".
        cmd.arg("--rsync-path").arg(format!(
            "cd {} && rsync",
            quote(&self.root.to_string_lossy())
        ));
        if preview {
            cmd.arg("--dry-run");
        }
        cmd.arg("--")
            .arg(format!("{}/", source.display()))
            .arg(format!("{}:./", host));
        Ok(cmd)
    }
    pub fn terminal(&self, script: &str) -> Result<portable_pty::CommandBuilder> {
        self.validate()?;
        let args = self.argv(true, script);
        let mut cmd = portable_pty::CommandBuilder::new(&args[0]);
        cmd.args(&args[1..]);
        Ok(cmd)
    }
    pub fn call<T: DeserializeOwned>(&self, request: Value) -> Result<T> {
        let script = format!(
            "exec {} --workspace-rpc {}",
            quote(&self.helper),
            quote(&self.root.to_string_lossy())
        );
        let args = self.argv(false, &script);
        let mut child = Command::new(&args[0])
            .args(&args[1..])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .context("start workspace transport")?;
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
        let mut stdin = child.stdin.take().unwrap();
        let stdout = child.stdout.take().unwrap();
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let result = (|| -> Result<Value> {
                serde_json::to_writer(&mut stdin, &request)?;
                stdin.flush()?;
                drop(stdin);
                let mut bytes = Vec::new();
                stdout.take(16 * 1024 * 1024 + 1).read_to_end(&mut bytes)?;
                if bytes.len() > 16 * 1024 * 1024 {
                    bail!("workspace response exceeds limit");
                }
                let reply: Value =
                    serde_json::from_slice(&bytes).context("invalid workspace helper response")?;
                if let Some(error) = reply.get("error").and_then(Value::as_str) {
                    bail!("{}", error);
                }
                Ok(reply["result"].clone())
            })();
            let _ = tx.send(result);
        });
        let result = rx.recv_timeout(std::time::Duration::from_secs(30))
            .context("workspace transport timed out; save delivery may be uncertain, reread before retrying")
            .and_then(|result| result);
        if result.is_err() {
            let _ = child.kill();
        }
        let status = loop {
            if let Some(status) = child.try_wait()? {
                break status;
            }
            if std::time::Instant::now() >= deadline {
                let _ = child.kill();
                let _ = child.wait();
                bail!("workspace transport timed out; reread before retrying a save");
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        };
        let value = result?;
        if !status.success() {
            bail!("workspace transport exited: {}", status);
        }
        Ok(serde_json::from_value(value)?)
    }
}

pub fn serve(root: &std::path::Path) -> Result<()> {
    let result = (|| -> Result<Value> {
        let ws = crate::workspace::Workspace::new(root)?;
        let request: Value = serde_json::from_reader(std::io::stdin().take(8 * 1024 * 1024))?;
        match request["op"].as_str() {
            Some("check") => Ok(json!({"root":ws.root})),
            Some("files") => Ok(json!(ws.files()?)),
            Some("read") => Ok(json!(
                ws.read(request["path"].as_str().context("missing path")?)?
            )),
            Some("save") => Ok(json!(
                ws.save(serde_json::from_value(request["document"].clone())?)?
            )),
            _ => bail!("unknown workspace operation"),
        }
    })();
    let response = match result {
        Ok(value) => json!({"result":value}),
        Err(e) => json!({"error":e.to_string()}),
    };
    serde_json::to_writer(std::io::stdout(), &response)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn display_settings_validate_without_changing_identity() {
        let mut value =
            json!({"root":"/work", "connection":{"kind":"ssh","host":"host.test","user":"dev"}});
        let legacy: Remote = serde_json::from_value(value.clone()).unwrap();
        value["display"] = json!({"kind":"tui", "port":9876});
        let configured: Remote = serde_json::from_value(value.clone()).unwrap();
        assert_eq!(configured.display.as_ref().unwrap().port(), 9876);
        assert_eq!(
            serde_json::to_value(&legacy).unwrap(),
            serde_json::to_value(&configured).unwrap()
        );
        for invalid in [
            json!({"kind":"tui", "port":0}),
            json!({"kind":"tui", "port":65536}),
            json!({"kind":"web", "port":8787}),
            json!({"kind":"tui", "port":8787, "typo":true}),
        ] {
            value["display"] = invalid;
            assert!(serde_json::from_value::<Remote>(value.clone()).is_err());
        }
    }

    #[test]
    fn sync_rejects_docker_and_encodes_ipv6() {
        let source = tempfile::tempdir().unwrap();
        let docker: Remote = serde_json::from_value(
            json!({"root":"/work", "connection":{"kind":"docker","container":"dev"}}),
        )
        .unwrap();
        assert!(!docker.supports_sync());
        assert!(docker.sync_command(source.path(), false).is_err());
        let ssh: Remote = serde_json::from_value(
            json!({"root":"/work ' space", "connection":{"kind":"ssh","host":"::1","user":"dev"}}),
        )
        .unwrap();
        let command = ssh.sync_command(source.path(), true).unwrap();
        let args: Vec<_> = command.get_args().collect();
        assert_eq!(args.last().unwrap().to_str().unwrap(), "[::1]:./");
        let remote_command = args.iter().position(|arg| *arg == "--rsync-path").unwrap();
        assert_eq!(
            args[remote_command + 1].to_str().unwrap(),
            format!("cd {} && rsync", quote("/work ' space"))
        );
        assert!(!args.contains(&std::ffi::OsStr::new("--protect-args")));
        assert!(!args.contains(&std::ffi::OsStr::new("--outbuf=L")));
        assert!(args.contains(&std::ffi::OsStr::new("--dry-run")));
        assert!(!args.contains(&std::ffi::OsStr::new("--delete")));
        assert!(ssh
            .sync_command(std::path::Path::new("relative"), false)
            .is_err());
    }
    #[test]
    fn config_and_quoting() {
        let config: Remote = serde_json::from_value(json!({"root":"/work a'b", "connection":{"kind":"ssh","host":"dev.tail123.ts.net","user":"dev","identity_file":"/keys/dev"}})).unwrap();
        config.validate().unwrap();
        let args = config.argv(false, "exec helper");
        assert!(args.contains(&"-oStrictHostKeyChecking=yes".into()));
        assert_eq!(args.last().unwrap(), "cd '/work a'\\''b' && exec helper");
        let bad: Remote = serde_json::from_value(
            json!({"root":"/work", "connection":{"kind":"docker","container":"--privileged"}}),
        )
        .unwrap();
        assert!(bad.validate().is_err());
    }
}
