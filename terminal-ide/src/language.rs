//! One supervised stdio language server per daemon. No executable comes from the client.
use crate::workspace::Workspace;
use anyhow::{bail, ensure, Context, Result};
use serde_json::{json, Value};
use std::{
    collections::HashMap,
    io::{BufRead, BufReader, Read, Write},
    process::{Child, ChildStdin, Command, Stdio},
    sync::{mpsc, Arc, Mutex},
    time::Duration,
};
#[derive(Default)]
pub struct Service(Mutex<Option<Server>>);
struct Server {
    child: Child,
    input: ChildStdin,
    replies: mpsc::Receiver<Value>,
    diagnostics: Arc<Mutex<HashMap<String, Value>>>,
    versions: HashMap<String, i64>,
    next: u64,
}
impl Drop for Server {
    fn drop(&mut self) {
        #[cfg(unix)]
        unsafe {
            libc::kill(-(self.child.id() as i32), libc::SIGKILL);
        }
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}
fn uri(path: &std::path::Path) -> String {
    let mut out = String::from("file://");
    for b in path.to_string_lossy().bytes() {
        if b.is_ascii_alphanumeric() || b"/-_.~:".contains(&b) {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}
impl Server {
    fn send(&mut self, value: Value) -> Result<()> {
        let bytes = serde_json::to_vec(&value)?;
        write!(self.input, "Content-Length: {}\r\n\r\n", bytes.len())?;
        self.input.write_all(&bytes)?;
        self.input.flush()?;
        Ok(())
    }
    fn notify(&mut self, method: &str, params: Value) -> Result<()> {
        self.send(json!({"jsonrpc":"2.0","method":method,"params":params}))
    }
    fn request(&mut self, method: &str, params: Value) -> Result<Value> {
        self.next += 1;
        let id = self.next;
        self.send(json!({"jsonrpc":"2.0","id":id,"method":method,"params":params}))?;
        let deadline = std::time::Instant::now() + Duration::from_secs(8);
        loop {
            let remaining = deadline.saturating_duration_since(std::time::Instant::now());
            match self.replies.recv_timeout(remaining) {
                Ok(v) if v.get("method").is_some() => {
                    self.send(json!({"jsonrpc":"2.0","id":v["id"],"error":{"code":-32601,"message":"client method unsupported"}}))?;
                }
                Ok(v) if v["id"] == id => {
                    if let Some(e) = v.get("error") {
                        bail!("language server: {e}");
                    }
                    return Ok(v["result"].clone());
                }
                Ok(_) => (),
                Err(_) => {
                    let _ = self.notify("$/cancelRequest", json!({"id":id}));
                    bail!("language server timed out or exited; restart with LSP restart");
                }
            }
        }
    }
    fn start(ws: &Workspace) -> Result<Self> {
        ensure!(
            ws.kind() == "local",
            "LSP requires a local daemon workspace"
        );
        let executable =
            std::env::var("DK_IDE_LANGUAGE_SERVER").unwrap_or_else(|_| "rust-analyzer".into());
        let mut command = Command::new(executable);
        command
            .current_dir(&ws.root)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());
        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt;
            command.process_group(0);
        }
        let mut child = command
            .spawn()
            .context("cannot start rust-analyzer; install it on the daemon host")?;
        let input = child.stdin.take().unwrap();
        let output = child.stdout.take().unwrap();
        let diagnostics = Arc::new(Mutex::new(HashMap::new()));
        let d = diagnostics.clone();
        let (tx, replies) = mpsc::sync_channel(64);
        std::thread::spawn(move || {
            let mut reader = BufReader::new(output);
            loop {
                let mut length = None;
                loop {
                    let mut line = String::new();
                    if reader.by_ref().take(8192).read_line(&mut line).unwrap_or(0) == 0 {
                        return;
                    }
                    if line == "\r\n" {
                        break;
                    }
                    if let Some(n) = line.strip_prefix("Content-Length:") {
                        length = n.trim().parse::<usize>().ok();
                    }
                    if line.len() >= 8192 {
                        return;
                    }
                }
                let Some(n) = length.filter(|n| *n <= 4 * 1024 * 1024) else {
                    return;
                };
                let mut bytes = vec![0; n];
                if reader.read_exact(&mut bytes).is_err() {
                    return;
                }
                let Ok(v) = serde_json::from_slice::<Value>(&bytes) else {
                    return;
                };
                if v["method"] == "textDocument/publishDiagnostics" {
                    if let Some(uri) = v["params"]["uri"].as_str() {
                        let mut d = d.lock().unwrap();
                        if d.len() < 256 || d.contains_key(uri) {
                            d.insert(uri.into(), v["params"].clone());
                        }
                    }
                } else if v.get("id").is_some() && tx.try_send(v).is_err() {
                    return;
                }
            }
        });
        let mut server = Self {
            child,
            input,
            replies,
            diagnostics,
            versions: HashMap::new(),
            next: 0,
        };
        server.request("initialize", json!({"processId":std::process::id(),"rootUri":uri(&ws.root),"capabilities":{"general":{"positionEncodings":["utf-16"]},"textDocument":{"publishDiagnostics":{"versionSupport":true}}}}))?;
        server.notify("initialized", json!({}))?;
        Ok(server)
    }
}
impl Service {
    pub fn stop(&self) {
        self.0.lock().unwrap().take();
    }
    pub fn call(&self, ws: &Workspace, request: Value) -> Result<Value> {
        let mut guard = self.0.lock().unwrap();
        let op = request["op"].as_str().context("missing LSP operation")?;
        if op == "stop" || op == "restart" {
            guard.take();
            if op == "stop" {
                return Ok(json!({"status":"stopped"}));
            }
        }
        if guard
            .as_mut()
            .is_some_and(|s| s.child.try_wait().ok().flatten().is_some())
        {
            guard.take();
        }
        if guard.is_none() {
            *guard = Some(Server::start(ws)?);
        }
        let s = guard.as_mut().unwrap();
        if op == "restart" {
            return Ok(json!({"status":"started"}));
        }
        let path = request["path"].as_str().context("missing source path")?;
        ws.read(path)?; // enforce the same path, symlink, binary and size boundary as the editor
        let uri = uri(&ws.root.join(path));
        let version = request["version"]
            .as_i64()
            .context("missing document version")?;
        if let Some(old) = s.versions.get(&uri) {
            ensure!(version >= *old, "stale document version");
        }
        if op == "change" {
            let text = request["text"].as_str().context("missing text")?;
            ensure!(text.len() <= 1024 * 1024, "document too large");
            if s.versions.contains_key(&uri) {
                s.notify("textDocument/didChange", json!({"textDocument":{"uri":uri,"version":version},"contentChanges":[{"text":text}]}))?;
            } else {
                s.notify("textDocument/didOpen", json!({"textDocument":{"uri":uri,"version":version,"languageId":"rust","text":text}}))?;
            }
            s.versions.insert(uri, version);
            return Ok(json!({"version":version,"status":"synchronized"}));
        }
        ensure!(
            s.versions.get(&uri) == Some(&version),
            "synchronize document before requesting language features"
        );
        if op == "diagnostics" {
            let d = s.diagnostics.lock().unwrap();
            let result = d
                .get(&uri)
                .filter(|v| v["version"].as_i64() == Some(version));
            return Ok(
                json!({"version":version,"result":result,"status":if result.is_some(){"current"}else{"waiting for versioned diagnostics"}}),
            );
        }
        let method = match op {
            "completion" => "textDocument/completion",
            "definition" => "textDocument/definition",
            "hover" => "textDocument/hover",
            _ => bail!("unsupported language operation"),
        };
        let result = s.request(
            method,
            json!({"textDocument":{"uri":uri},"position":request["position"]}),
        )?;
        Ok(json!({"version":version,"result":result}))
    }
}
