mod notebook;
mod notebook_config;
mod shell;
mod stream;
mod sync;
mod terminal;
mod transport;
// The standalone compute crate uses workers/mod.rs; the daemon owns workers.rs.
#[path = "workers.rs"]
mod workers;
mod workspace;
use axum::{
    extract::Path as UrlPath,
    extract::{DefaultBodyLimit, Query, Request, State},
    http::{HeaderMap, StatusCode},
    middleware::{self, Next},
    response::{Html, IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use serde::Deserialize;
use serde_json::{json, Value};
use std::{
    path::Path,
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};
use terminal::Terminal;
use workspace::{Document, Patch, RangeDocument, Workspace};

fn load_agents() -> anyhow::Result<terminal_agent_core::macros::Config> {
    let Some(path) = std::env::var_os("DK_IDE_AGENTS_CONFIG") else {
        return Ok(Default::default());
    };
    let bytes = std::fs::read(path)?;
    anyhow::ensure!(bytes.len() <= 65536, "agent config too large");
    let config: terminal_agent_core::macros::Config = serde_json::from_slice(&bytes)?;
    config.validate()?;
    Ok(config)
}

type Error = (StatusCode, String);
fn bad(e: impl std::fmt::Display) -> Error {
    (StatusCode::BAD_REQUEST, e.to_string())
}
struct Lease {
    client: String,
    until: Instant,
}
struct App {
    terminal: Terminal,
    workspace: Workspace,
    token: String,
    generation: String,
    origin: String,
    lease: Mutex<Option<Lease>>,
    files: Mutex<()>,
    sync: sync::SyncJob,
    agents: terminal_agent_core::macros::Config,
    secrets: terminal_agent_core::macros::Vault,
    workers: workers::Workers,
}
#[derive(Deserialize)]
struct Envelope {
    generation: String,
    client: String,
    #[serde(flatten)]
    action: Action,
}
#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum Action {
    Claim {
        #[serde(default)]
        takeover: bool,
    },
    Input {
        bytes: Vec<u8>,
    },
    Resize {
        rows: u16,
        cols: u16,
    },
    Execute {
        text: String,
        command_id: u64,
        #[serde(default)]
        source_cell_id: Option<String>,
    },
    NotebookTags {
        cell_id: String,
        tags: Vec<String>,
    },
    Secret {
        name: String,
        value: String,
    },
    Terminate,
    Sync {
        source: String,
        preview: bool,
    },
    CancelSync,
    SubmitWorker {
        job: workers::Job,
    },
    ApplyPatch {
        patch: Patch,
    },
    Save {
        document: Document,
    },
}
impl App {
    fn action(&self, request: Envelope) -> Result<Value, Error> {
        if request.generation != self.generation {
            return Err((
                StatusCode::CONFLICT,
                "session lost; reload to attach to the new generation; input was not replayed"
                    .into(),
            ));
        }
        if request.client.is_empty() || request.client.len() > 128 {
            return Err(bad("invalid client ID"));
        }
        let mut lease = self.lease.lock().unwrap();
        let active = lease.as_ref().filter(|l| l.until > Instant::now());
        if let Action::Claim { takeover } = request.action {
            if active.is_some_and(|l| l.client != request.client) && !takeover {
                return Err((
                    StatusCode::CONFLICT,
                    "another tab controls this terminal; use Take control".into(),
                ));
            }
            *lease = Some(Lease {
                client: request.client,
                until: Instant::now() + Duration::from_secs(15),
            });
            return Ok(json!({"status":"controller"}));
        }
        if active.is_none_or(|l| l.client != request.client) {
            return Err((
                StatusCode::CONFLICT,
                "controller lease expired or belongs to another tab".into(),
            ));
        }
        // Keep authorization and submission ordered against takeover.
        match request.action {
            Action::Input { bytes } => self.terminal.input(bytes).map_err(bad)?,
            Action::Resize { rows, cols } => self.terminal.resize(rows, cols).map_err(bad)?,
            Action::Execute {
                text,
                command_id,
                source_cell_id,
            } => {
                if let Some(builtin) = terminal_agent_core::macros::parse(&text).map_err(bad)? {
                    match builtin {
                        terminal_agent_core::macros::Macro::Secret { name } => {
                            return Ok(json!({"status":"secret_required", "name":name}));
                        }
                        terminal_agent_core::macros::Macro::Agent { provider, prompt } => {
                            if self.workspace.kind() != "local" || !self.terminal.notebook_enabled()
                            {
                                return Err(bad("agent macros require a local notebook session"));
                            }
                            self.terminal
                                .validate_agent(command_id, source_cell_id.as_deref())
                                .map_err(bad)?;
                            // Authorization is complete; provider I/O must not block PTY
                            // input, controller renewal or takeover while it runs.
                            drop(lease);
                            let runtime = tokio::runtime::Builder::new_current_thread()
                                .enable_all()
                                .build()
                                .map_err(bad)?;
                            let output = runtime
                                .block_on(self.agents.run(
                                    &self.secrets,
                                    &provider,
                                    &prompt,
                                    &self.workspace.root,
                                ))
                                .map_err(bad)?;
                            let id = self
                                .terminal
                                .agent_annotation(output, source_cell_id)
                                .map_err(bad)?;
                            return Ok(json!({"status":"annotated", "cell_id":id}));
                        }
                    }
                }
                let cell_id = self
                    .terminal
                    .execute_cell(text, command_id, source_cell_id)
                    .map_err(bad)?;
                return Ok(
                    json!({"status":"accepted", "cell_id":cell_id, "delivery":"queued; never automatically retry input"}),
                );
            }
            Action::Secret { name, value } => {
                self.secrets.put(&name, value).map_err(bad)?;
                return Ok(json!({"status":"secret_stored", "storage":"session_memory"}));
            }
            Action::NotebookTags { cell_id, tags } => {
                self.terminal.notebook_tags(&cell_id, tags).map_err(bad)?;
                return Ok(json!({"status":"updated"}));
            }
            Action::Sync { source, preview } => {
                let command = self
                    .workspace
                    .sync_command(Path::new(&source), preview)
                    .map_err(bad)?;
                self.sync.start(command, source, preview).map_err(bad)?;
                return Ok(json!({"status":"started"}));
            }
            Action::CancelSync => self.sync.cancel(),
            Action::SubmitWorker { job } => {
                self.workers.submit(job).map_err(bad)?;
                return Ok(json!({"status":"accepted"}));
            }
            Action::Terminate => self.terminal.terminate().map_err(bad)?,
            Action::ApplyPatch { patch } => {
                if self.sync.running() {
                    return Err(bad("wait for sync to finish before editing remote files"));
                }
                let _guard = self.files.lock().unwrap();
                return self
                    .workspace
                    .apply_patch(patch)
                    .map(|d| json!(d))
                    .map_err(source_error);
            }
            Action::Save { document } => {
                if self.sync.running() {
                    return Err(bad("wait for sync to finish before editing remote files"));
                }
                let _guard = self.files.lock().unwrap();
                return self
                    .workspace
                    .save(document)
                    .map(|d| json!(d))
                    .map_err(|e| {
                        let status = if e.to_string().starts_with("conflict:") {
                            StatusCode::CONFLICT
                        } else {
                            StatusCode::BAD_REQUEST
                        };
                        (status, e.to_string())
                    });
            }
            Action::Claim { .. } => unreachable!(),
        }
        Ok(json!({"status":"accepted", "delivery":"queued; never automatically retry input"}))
    }
}
async fn auth(State(app): State<Arc<App>>, request: Request, next: Next) -> Response {
    let headers = request.headers();
    let expected_host = app.origin.trim_start_matches("http://");
    let valid_host = headers.get("host").and_then(|h| h.to_str().ok()) == Some(expected_host);
    let valid_origin = headers
        .get("origin")
        .map(|h| h.to_str().ok() == Some(app.origin.as_str()))
        .unwrap_or(true);
    let valid_token = headers
        .get("authorization")
        .and_then(|h| h.to_str().ok())
        .is_some_and(|h| h.strip_prefix("Bearer ") == Some(app.token.as_str()));
    if !valid_host || !valid_origin || !valid_token {
        return (
            StatusCode::UNAUTHORIZED,
            "local session authorization required",
        )
            .into_response();
    }
    let mut response = next.run(request).await;
    response
        .headers_mut()
        .insert("cache-control", "no-store".parse().unwrap());
    response
}
async fn index() -> impl IntoResponse {
    let mut headers = HeaderMap::new();
    headers.insert("content-security-policy", "default-src 'self'; script-src 'self'; style-src 'self'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'".parse().unwrap());
    headers.insert("referrer-policy", "no-referrer".parse().unwrap());
    headers.insert("cache-control", "no-store".parse().unwrap());
    (headers, Html(include_str!("../web/index.html")))
}
async fn snapshot(State(app): State<Arc<App>>) -> Result<Json<Value>, Error> {
    tokio::task::spawn_blocking(move || Json(json!({"protocol":1, "generation":app.generation, "workspace":app.workspace.root, "workspace_kind":app.workspace.kind(), "sync_available":app.workspace.supports_sync(), "sync":app.sync.snapshot(), "workers":app.workers.snapshot(), "notebook_enabled":app.terminal.notebook_enabled(), "terminal":app.terminal.snapshot()}))).await.map_err(bad)
}
#[derive(Deserialize)]
struct NotebookQuery {
    #[serde(default)]
    after: u64,
    session: Option<String>,
}
async fn notebook_events(
    State(app): State<Arc<App>>,
    Query(q): Query<NotebookQuery>,
) -> Result<Json<notebook::Replay>, Error> {
    tokio::task::spawn_blocking(move || {
        app.terminal
            .notebook_replay(q.after, q.session.as_deref())
            .map(Json)
            .ok_or((
                StatusCode::NOT_FOUND,
                "notebook disabled; enable DK_IDE_NOTEBOOK=1".into(),
            ))
    })
    .await
    .map_err(bad)?
}
#[derive(Deserialize)]
struct SearchQuery {
    #[serde(default)]
    q: String,
    tag: Option<String>,
}
async fn notebook_search(
    State(app): State<Arc<App>>,
    Query(q): Query<SearchQuery>,
) -> Result<Json<Value>, Error> {
    if q.q.len() > 256 || q.tag.as_ref().is_some_and(|t| t.len() > 64) {
        return Err(bad("search query too long"));
    }
    tokio::task::spawn_blocking(move || {
        let replay = app.terminal.notebook_replay(0, None).ok_or((StatusCode::NOT_FOUND, "notebook disabled".into()))?;
        let query = q.q.to_lowercase();
        let cells: Vec<_> = replay.document.unwrap().cells.into_iter().filter(|c| {
            q.tag.as_ref().is_none_or(|tag| c.tags.contains(tag)) &&
            (c.id.to_lowercase().contains(&query) || c.cwd.to_lowercase().contains(&query) || c.source.as_ref().is_some_and(|s| s.to_lowercase().contains(&query)) || c.output.iter().any(|n| n.text.to_lowercase().contains(&query)) || c.tags.iter().any(|t| t.to_lowercase().contains(&query)))
        }).map(|c| json!({"id":c.id,"session_id":c.session_id,"source":c.source,"status":c.status,"tags":c.tags,"truncated":c.truncated})).collect();
        Ok(Json(json!({"version":notebook::VERSION,"cells":cells,"scope":"retained cells only"})))
    }).await.map_err(bad)?
}
async fn notebook_download(
    State(app): State<Arc<App>>,
    UrlPath(id): UrlPath<String>,
) -> Result<Response, Error> {
    let cell = app
        .terminal
        .notebook_cell(&id)
        .ok_or((StatusCode::NOT_FOUND, "cell not retained".into()))?;
    let mut text = String::new();
    if cell.truncated {
        text.push_str("[Output truncated by retention limits]\n");
    }
    for node in cell.output {
        text.push_str(&node.text);
    }
    Ok((
        [
            ("content-type", "text/plain; charset=utf-8"),
            (
                "content-disposition",
                "attachment; filename=notebook-output.txt",
            ),
            ("x-content-type-options", "nosniff"),
        ],
        text,
    )
        .into_response())
}
async fn files(State(app): State<Arc<App>>) -> Result<Json<Value>, Error> {
    tokio::task::spawn_blocking(move || app.workspace.files().map(|f| Json(json!(f))).map_err(bad))
        .await
        .map_err(bad)?
}
#[derive(Deserialize)]
struct FileQuery {
    path: String,
}
async fn file(
    State(app): State<Arc<App>>,
    Query(q): Query<FileQuery>,
) -> Result<Json<Document>, Error> {
    tokio::task::spawn_blocking(move || app.workspace.read(&q.path).map(Json).map_err(bad))
        .await
        .map_err(bad)?
}
fn source_error(e: anyhow::Error) -> Error {
    (
        if e.to_string().starts_with("conflict:") {
            StatusCode::CONFLICT
        } else {
            StatusCode::BAD_REQUEST
        },
        e.to_string(),
    )
}
#[derive(Deserialize)]
struct RangeQuery {
    path: String,
    start: usize,
    end: usize,
    hash: String,
}
async fn range(
    State(app): State<Arc<App>>,
    Query(q): Query<RangeQuery>,
) -> Result<Json<RangeDocument>, Error> {
    tokio::task::spawn_blocking(move || {
        app.workspace
            .range(&q.path, q.start, q.end, &q.hash)
            .map(Json)
            .map_err(source_error)
    })
    .await
    .map_err(bad)?
}
async fn preview(
    State(app): State<Arc<App>>,
    Json(patch): Json<Patch>,
) -> Result<Json<Document>, Error> {
    tokio::task::spawn_blocking(move || {
        app.workspace.preview(patch).map(Json).map_err(source_error)
    })
    .await
    .map_err(bad)?
}
async fn action(
    State(app): State<Arc<App>>,
    Json(request): Json<Envelope>,
) -> Result<Json<Value>, Error> {
    tokio::task::spawn_blocking(move || app.action(request).map(Json))
        .await
        .map_err(bad)?
}
async fn desktop_asset(UrlPath(path): UrlPath<String>) -> Response {
    if !std::path::Path::new(&path)
        .components()
        .all(|c| matches!(c, std::path::Component::Normal(_)))
    {
        return StatusCode::NOT_FOUND.into_response();
    }
    let root = std::env::var_os("DK_IDE_ASSETS")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("desktop/dist"));
    let mime = match Path::new(&path).extension().and_then(|s| s.to_str()) {
        Some("html") => "text/html",
        Some("js") => "text/javascript",
        Some("css") => "text/css",
        Some("wasm") => "application/wasm",
        Some("ttf") => "font/ttf",
        _ => "application/octet-stream",
    };
    match std::fs::read(root.join(path)) {
        Ok(bytes) => ([("content-type", mime), ("content-security-policy", "default-src 'self'; script-src 'self' 'wasm-unsafe-eval'; style-src 'self' 'unsafe-inline'; worker-src 'self' blob:; connect-src 'self'; img-src 'self' data:; font-src 'self' data:; frame-ancestors 'none'; base-uri 'none'"), ("referrer-policy", "no-referrer"), ("cache-control", "no-store")], bytes).into_response(),
        Err(_) => (StatusCode::NOT_FOUND, "Desktop assets unavailable. Run npm ci && npm run build in desktop.").into_response(),
    }
}
fn router(app: Arc<App>) -> Router {
    let api = Router::new()
        .route("/snapshot", get(snapshot))
        .route("/notebook/events", get(notebook_events))
        .route("/notebook/search", get(notebook_search))
        .route("/notebook/cells/{id}/download", get(notebook_download))
        .route("/files", get(files))
        .route("/file", get(file))
        .route("/range", get(range))
        .route("/patch/preview", post(preview))
        .route("/action", post(action))
        .route_layer(middleware::from_fn_with_state(app.clone(), auth));
    Router::new()
        .route(
            "/desktop/",
            get(|| desktop_asset(UrlPath("index.html".into()))),
        )
        .route("/desktop/{*path}", get(desktop_asset))
        .route("/", get(index))
        .route(
            "/app.js",
            get(|| async {
                (
                    [("content-type", "text/javascript")],
                    include_str!("../web/app.js"),
                )
            }),
        )
        .route(
            "/style.css",
            get(|| async {
                (
                    [("content-type", "text/css")],
                    include_str!("../web/style.css"),
                )
            }),
        )
        .nest("/api", api)
        .layer(DefaultBodyLimit::max(8 * 1024 * 1024))
        .with_state(app)
}
#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().is_some_and(|s| s == "--workspace-rpc") {
        return transport::serve(Path::new(
            args.get(1)
                .ok_or_else(|| anyhow::anyhow!("missing workspace root"))?,
        ));
    }
    if args.is_empty() || args.iter().any(|s| s == "--help") {
        println!("Usage: dk-terminal-ide WORKSPACE [PORT] | --remote CONFIG.json [PORT]\nWorkspace shell; HTTP stays on loopback. Open the printed URL. Closing a browser detaches; Ctrl-C stops the daemon.");
        return Ok(());
    }
    let mut shell = std::env::var("SHELL").unwrap_or_else(|_| {
        if cfg!(target_os = "macos") {
            "/bin/zsh".into()
        } else {
            "/bin/bash".into()
        }
    });
    let mut default_port = 8787;
    let mut notebook_config = notebook_config::NotebookConfig::default();
    let (workspace, port_arg) = if args[0] == "--remote" {
        let config: transport::Remote = serde_json::from_reader(std::fs::File::open(
            args.get(1)
                .ok_or_else(|| anyhow::anyhow!("missing remote config"))?,
        )?)?;
        notebook_config = config.notebook.clone();
        if let Some(display) = &config.display {
            default_port = display.port();
        }
        shell = config.shell.clone().unwrap_or_else(|| "/bin/bash".into());
        (Workspace::remote(config)?, args.get(2))
    } else {
        (Workspace::new(Path::new(&args[0]))?, args.get(1))
    };
    let port: u16 = port_arg
        .map(|s| s.parse())
        .transpose()?
        .unwrap_or(default_port);
    let listener = tokio::net::TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, port)).await?;
    let origin = format!("http://{}", listener.local_addr()?);
    let notebook_config = notebook_config.resolve(|key| std::env::var_os(key))?;
    let enabled = notebook_config.enabled;
    let (notebook, store) = if enabled {
        let identity = workspace.notebook_identity();
        let store = notebook_config
            .directory
            .as_ref()
            .map(|p| notebook::storage::Store::open(p, &identity, notebook_config.retention_days))
            .transpose()?;
        let journal = match &store {
            Some(s) => s.load(&identity)?,
            None => notebook::Journal::new(identity),
        };
        (
            Some(notebook::Notebook::new(
                journal,
                workspace.root.to_string_lossy().into_owned(),
            )),
            store,
        )
    } else {
        (None, None)
    };
    let terminal = Terminal::spawn_notebook(workspace.command(&shell)?, notebook, store)?;
    let app = Arc::new(App {
        terminal,
        workspace,
        origin,
        token: uuid::Uuid::new_v4().to_string(),
        generation: uuid::Uuid::new_v4().to_string(),
        lease: Mutex::new(None),
        files: Mutex::new(()),
        sync: sync::SyncJob::default(),
        agents: load_agents()?,
        secrets: Default::default(),
        workers: workers::Workers::from_env()?,
    });
    if app.workspace.kind() == "local" {
        println!(
            "Local user session (not sandboxed): {}",
            app.workspace.root.display()
        );
    } else {
        println!("Remote workspace session: {}", app.workspace.root.display());
    }
    println!("Open {}/#{}", app.origin, app.token);
    let shutdown = app.clone();
    axum::serve(listener, router(app))
        .with_graceful_shutdown(async move {
            let _ = tokio::signal::ctrl_c().await;
            shutdown.sync.cancel();
            let _ = tokio::task::spawn_blocking(move || {
                while shutdown.sync.running() {
                    std::thread::sleep(Duration::from_millis(10));
                }
                shutdown.workers.shutdown();
                let _ = shutdown.terminal.terminate();
            })
            .await;
        })
        .await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::Body;
    use tower::ServiceExt;
    fn fixture() -> (tempfile::TempDir, Arc<App>) {
        let dir = tempfile::tempdir().unwrap();
        let app = Arc::new(App {
            terminal: Terminal::spawn(dir.path(), "/bin/sh").unwrap(),
            workspace: Workspace::new(dir.path()).unwrap(),
            token: "test-token".into(),
            generation: "generation".into(),
            origin: "http://127.0.0.1:8787".into(),
            lease: Mutex::new(None),
            files: Mutex::new(()),
            sync: sync::SyncJob::default(),
            agents: Default::default(),
            secrets: Default::default(),
            workers: workers::Workers::default(),
        });
        (dir, app)
    }
    #[tokio::test]
    async fn rejects_missing_token_foreign_origin_and_host() {
        let (_dir, app) = fixture();
        for (token, origin, host, expected) in [
            ("", "http://127.0.0.1:8787", "127.0.0.1:8787", 401),
            (
                "Bearer test-token",
                "https://evil.example",
                "127.0.0.1:8787",
                401,
            ),
            (
                "Bearer test-token",
                "http://127.0.0.1:8787",
                "evil.example",
                401,
            ),
            (
                "Bearer test-token",
                "http://127.0.0.1:8787",
                "127.0.0.1:8787",
                200,
            ),
        ] {
            let response = router(app.clone())
                .oneshot(
                    Request::builder()
                        .uri("/api/snapshot")
                        .header("host", host)
                        .header("origin", origin)
                        .header("authorization", token)
                        .body(Body::empty())
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(response.status().as_u16(), expected);
        }
        app.terminal.terminate().unwrap();
    }
    #[test]
    fn takeover_fences_old_controller_and_generation() {
        let (_dir, app) = fixture();
        let request = |client: &str, action| Envelope {
            generation: "generation".into(),
            client: client.into(),
            action,
        };
        assert!(app
            .action(request("one", Action::Claim { takeover: false }))
            .is_ok());
        assert!(app
            .action(request("two", Action::Claim { takeover: false }))
            .is_err());
        assert!(app
            .action(request("two", Action::Claim { takeover: true }))
            .is_ok());
        assert!(app
            .action(request("one", Action::Input { bytes: vec![b'x'] }))
            .is_err());
        assert!(app
            .action(Envelope {
                generation: "old".into(),
                client: "two".into(),
                action: Action::Input { bytes: vec![b'x'] }
            })
            .is_err());
        assert!(app.terminal.resize(0, 0).is_err());
        assert!(app.terminal.input(vec![0; 65537]).is_err());
        app.terminal.terminate().unwrap();
    }
    #[test]
    fn real_pty_output_resize_and_exit() {
        let (_dir, app) = fixture();
        app.terminal.resize(30, 80).unwrap();
        app.terminal
            .input(b"printf '\\033[2J\\033[HPTY_OK'; exit 7\r".to_vec())
            .unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            let snapshot = app.terminal.snapshot();
            if snapshot.exit.is_some() && snapshot.eof {
                let value = json!(snapshot);
                let text: String = value["cells"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .flat_map(|r| r.as_array().unwrap())
                    .map(|c| c["text"].as_str().unwrap())
                    .collect();
                assert!(text.contains("PTY_OK"));
                assert_eq!(value["rows"], 30);
                assert_eq!(value["cols"], 80);
                assert!(snapshot
                    .exit
                    .as_ref()
                    .is_some_and(|exit| exit.contains('7')));
                break;
            }
            assert!(Instant::now() < deadline, "PTY failed to exit and drain");
            std::thread::sleep(Duration::from_millis(20));
        }
    }
}
