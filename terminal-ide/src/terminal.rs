use alacritty_terminal::{
    event::{Event, EventListener},
    grid::Dimensions,
    index::{Column, Line},
    term::{cell::Flags, Config, TermMode},
    vte::ansi::{self, Color},
    Term,
};
use anyhow::{bail, Result};
use portable_pty::{native_pty_system, Child, CommandBuilder, PtySize};
use serde::Serialize;
use std::{
    io::{Read, Write},
    sync::{
        mpsc::{self, SyncSender},
        Arc, Mutex,
    },
    thread,
};

#[derive(Clone, Copy)]
struct Size {
    rows: u16,
    cols: u16,
}
impl Dimensions for Size {
    fn total_lines(&self) -> usize {
        self.rows as usize
    }
    fn screen_lines(&self) -> usize {
        self.rows as usize
    }
    fn columns(&self) -> usize {
        self.cols as usize
    }
}
enum Command {
    Input(Vec<u8>),
    Resize(Size),
}
#[derive(Clone)]
struct Listener(SyncSender<Command>);
impl EventListener for Listener {
    fn send_event(&self, event: Event) {
        // Clipboard, title, URL and external actions are deliberately unsupported.
        if let Event::PtyWrite(s) = event {
            if s.len() <= 4096 {
                let _ = self.0.try_send(Command::Input(s.into_bytes()));
            }
        }
    }
}
struct Grid {
    term: Term<Listener>,
    revision: u64,
    shell: crate::shell::State,
    notebook: Option<crate::notebook::Notebook>,
    eof: bool,
    exit: Option<String>,
    io_error: Option<String>,
}
pub struct Terminal {
    grid: Arc<Mutex<Grid>>,
    commands: SyncSender<Command>,
    child: Arc<Mutex<Box<dyn Child + Send + Sync>>>,
    store: Option<Arc<crate::notebook::storage::Store>>,
    persistence: Arc<Mutex<String>>,
    persistence_stop: Arc<std::sync::atomic::AtomicBool>,
    persistence_worker: Option<thread::JoinHandle<()>>,
}
#[derive(Serialize)]
pub struct Cell {
    text: String,
    fg: String,
    bg: String,
    bold: bool,
    wide: bool,
    spacer: bool,
}
#[derive(Serialize)]
pub struct Snapshot {
    pub revision: u64,
    pub shell: crate::shell::State,
    rows: usize,
    cols: usize,
    cells: Vec<Vec<Cell>>,
    cursor: (usize, usize),
    show_cursor: bool,
    app_cursor: bool,
    bracketed_paste: bool,
    pub eof: bool,
    pub exit: Option<String>,
    pub io_error: Option<String>,
}
fn color(c: Color) -> String {
    const PALETTE: [&str; 16] = [
        "#16202b", "#ef7070", "#91cf91", "#eac178", "#80aaff", "#c99be8", "#77c9ce", "#d8e0ea",
        "#64748b", "#ff9393", "#b5efac", "#ffe1a1", "#a3c3ff", "#e5b5ff", "#a0e9ec", "#ffffff",
    ];
    match c {
        Color::Spec(c) => format!("#{:02x}{:02x}{:02x}", c.r, c.g, c.b),
        Color::Named(n) => {
            let i = n as usize;
            if i < 16 {
                PALETTE[i].into()
            } else if i == 257 {
                PALETTE[0].into()
            } else {
                PALETTE[7].into()
            }
        }
        Color::Indexed(i) if i < 16 => PALETTE[i as usize].into(),
        Color::Indexed(i) if i >= 232 => {
            let v = 8 + (i as u16 - 232) * 10;
            format!("#{v:02x}{v:02x}{v:02x}")
        }
        Color::Indexed(i) => {
            let i = i - 16;
            let cv = |n: u8| if n == 0 { 0 } else { 55 + n as u16 * 40 };
            format!("#{:02x}{:02x}{:02x}", cv(i / 36), cv(i / 6 % 6), cv(i % 6))
        }
    }
}
impl Terminal {
    #[cfg(test)]
    pub fn spawn(root: &std::path::Path, shell: &str) -> Result<Self> {
        let ws = crate::workspace::Workspace::new(root)?;
        Self::spawn_command(ws.command(shell)?)
    }
    #[cfg(test)]
    pub fn spawn_command(command: CommandBuilder) -> Result<Self> {
        Self::spawn_notebook(command, None, None)
    }
    pub fn spawn_notebook(
        mut command: CommandBuilder,
        notebook: Option<crate::notebook::Notebook>,
        store: Option<crate::notebook::storage::Store>,
    ) -> Result<Self> {
        let size = Size {
            rows: 24,
            cols: 100,
        };
        let pair = native_pty_system().openpty(PtySize {
            rows: size.rows,
            cols: size.cols,
            pixel_width: 0,
            pixel_height: 0,
        })?;
        command.env("TERM", "xterm-256color");
        let child = Arc::new(Mutex::new(pair.slave.spawn_command(command)?));
        drop(pair.slave);
        let mut reader = pair.master.try_clone_reader()?;
        let mut writer = pair.master.take_writer()?;
        let (tx, rx) = mpsc::sync_channel(32);
        let grid = Arc::new(Mutex::new(Grid {
            term: Term::new(
                Config {
                    scrolling_history: 0,
                    ..Config::default()
                },
                &size,
                Listener(tx.clone()),
            ),
            revision: 0,
            shell: crate::shell::State::default(),
            notebook,
            eof: false,
            exit: None,
            io_error: None,
        }));
        let read_grid = grid.clone();
        thread::Builder::new()
            .name("ide-pty-read".into())
            .spawn(move || {
                let mut parser: ansi::Processor = ansi::Processor::new();
                let mut bytes = [0; 16384];
                loop {
                    match reader.read(&mut bytes) {
                        Ok(0) => break,
                        Ok(n) => {
                            let mut g = read_grid.lock().unwrap();
                            let tokens = g.shell.advance(&bytes[..n]);
                            if let Some(notebook) = &mut g.notebook {
                                notebook.advance(tokens);
                            }
                            parser.advance(&mut g.term, &bytes[..n]);
                            g.revision += 1;
                        }
                        Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                        // Linux returns EIO when the slave has closed.
                        Err(e) => {
                            if e.raw_os_error() != Some(5) {
                                read_grid.lock().unwrap().io_error = Some(e.to_string());
                            }
                            break;
                        }
                    }
                }
                let mut g = read_grid.lock().unwrap();
                let tokens = g.shell.finish();
                if let Some(notebook) = &mut g.notebook {
                    notebook.advance(tokens);
                    notebook.finish();
                }
                g.eof = true;
            })?;
        let write_grid = grid.clone();
        thread::Builder::new()
            .name("ide-pty-write".into())
            .spawn(move || loop {
                let command = match rx.recv_timeout(std::time::Duration::from_millis(200)) {
                    Ok(command) => command,
                    Err(mpsc::RecvTimeoutError::Timeout)
                        if write_grid.lock().unwrap().exit.is_none() =>
                    {
                        continue
                    }
                    Err(_) => break,
                };
                let result = match command {
                    Command::Input(bytes) => writer.write_all(&bytes),
                    Command::Resize(size) => {
                        match pair.master.resize(PtySize {
                            rows: size.rows,
                            cols: size.cols,
                            pixel_width: 0,
                            pixel_height: 0,
                        }) {
                            Ok(()) => {
                                let mut g = write_grid.lock().unwrap();
                                g.term.resize(size);
                                g.revision += 1;
                                Ok(())
                            }
                            Err(e) => Err(std::io::Error::other(e.to_string())),
                        }
                    }
                };
                if let Err(e) = result {
                    write_grid.lock().unwrap().io_error = Some(e.to_string());
                    break;
                }
            })?;
        let exit_grid = grid.clone();
        let exit_child = child.clone();
        thread::Builder::new()
            .name("ide-pty-wait".into())
            .spawn(move || loop {
                // Reaping and signaling share the child handle; never signal a stale PID.
                let status = match exit_child.lock().unwrap().try_wait() {
                    Ok(Some(status)) => Some(status.to_string()),
                    Ok(None) => None,
                    Err(error) => Some(error.to_string()),
                };
                if let Some(status) = status {
                    exit_grid.lock().unwrap().exit = Some(status);
                    break;
                }
                thread::sleep(std::time::Duration::from_millis(50));
            })?;
        let persistence = Arc::new(Mutex::new(
            if store.is_some() {
                "pending"
            } else {
                "memory_only"
            }
            .into(),
        ));
        let store = store.map(Arc::new);
        let persistence_stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let persistence_worker = if let Some(storage) = store.clone() {
            let stop = persistence_stop.clone();
            let persist_grid = grid.clone();
            let status = persistence.clone();
            Some(
                thread::Builder::new()
                    .name("ide-notebook-store".into())
                    .spawn(move || {
                        let mut saved = None;
                        loop {
                            let journal = {
                                let mut g = persist_grid.lock().unwrap();
                                g.notebook.as_mut().and_then(|n| {
                                    n.journal.expire(storage.retention_ms);
                                    (saved != Some(n.journal.document.seq))
                                        .then(|| n.journal.clone())
                                })
                            };
                            if let Some(journal) = journal {
                                match storage.save(&journal) {
                                    Ok(()) => {
                                        saved = Some(journal.document.seq);
                                        *status.lock().unwrap() = "saved".into();
                                    }
                                    Err(e) => {
                                        *status.lock().unwrap() = format!("storage_error: {e}")
                                    }
                                }
                            }
                            if stop.load(std::sync::atomic::Ordering::Acquire) {
                                break;
                            }
                            thread::sleep(std::time::Duration::from_millis(500));
                        }
                    })?,
            )
        } else {
            None
        };
        Ok(Self {
            grid,
            commands: tx,
            child,
            store,
            persistence,
            persistence_stop,
            persistence_worker,
        })
    }
    pub fn input(&self, bytes: Vec<u8>) -> Result<()> {
        if bytes.len() > 65536 {
            bail!("input exceeds 64 KiB");
        }
        let mut g = self.grid.lock().unwrap();
        if g.exit.is_some() || g.eof {
            bail!("shell exited or disconnected");
        }
        self.commands
            .try_send(Command::Input(bytes))
            .map_err(|_| anyhow::anyhow!("input queue unavailable; input was not accepted"))?;
        if g.shell.phase == crate::shell::Phase::Ready {
            g.shell.phase = crate::shell::Phase::Editing;
        }
        if let Some(n) = &mut g.notebook {
            n.raw_input();
        }
        Ok(())
    }
    #[cfg(test)]
    pub fn execute(&self, text: String, command_id: u64) -> Result<()> {
        self.execute_cell(text, command_id, None).map(|_| ())
    }
    pub fn execute_cell(
        &self,
        text: String,
        command_id: u64,
        source_cell_id: Option<String>,
    ) -> Result<Option<String>> {
        if text.is_empty()
            || text.len() > 60000
            || text
                .chars()
                .any(|c| c.is_control() && c != '\n' && c != '\t')
        {
            bail!("command must contain 1..60000 bytes without terminal control characters");
        }
        let mut g = self.grid.lock().unwrap();
        if g.exit.is_some()
            || g.eof
            || g.shell.phase != crate::shell::Phase::Ready
            || g.shell.command_id != command_id
        {
            bail!("prompt changed or is not ready; command was not sent");
        }
        if !g.term.mode().contains(TermMode::BRACKETED_PASTE) {
            bail!("command composer requires bracketed paste support");
        }
        if let Some(n) = &g.notebook {
            n.validate_source(source_cell_id.as_deref())?;
        } else if source_cell_id.is_some() {
            bail!("notebook is disabled");
        }
        self.commands
            .try_send(Command::Input(
                format!("\x1b[200~{text}\x1b[201~\r").into_bytes(),
            ))
            .map_err(|_| anyhow::anyhow!("input queue unavailable; command was not sent"))?;
        let cwd = g.shell.cwd.clone();
        let id = g
            .notebook
            .as_mut()
            .map(|n| n.submit(text, source_cell_id, cwd.as_deref()));
        g.shell.submitted();
        Ok(id)
    }
    pub fn validate_agent(&self, command_id: u64, source: Option<&str>) -> Result<()> {
        let g = self.grid.lock().unwrap();
        anyhow::ensure!(
            g.shell.phase == crate::shell::Phase::Ready
                && g.shell.command_id == command_id
                && !g.eof
                && g.exit.is_none(),
            "prompt changed; agent was not started"
        );
        g.notebook
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("notebook disabled"))?
            .validate_source(source)
    }
    pub fn agent_annotation(
        &self,
        output: terminal_agent_core::macros::AgentOutput,
        source: Option<String>,
    ) -> Result<String> {
        let (id, journal) = {
            let mut g = self.grid.lock().unwrap();
            let n = g
                .notebook
                .as_mut()
                .ok_or_else(|| anyhow::anyhow!("notebook disabled"))?;
            let id = n.annotate(output, source)?;
            (id, n.journal.clone())
        };
        if let Some(store) = &self.store {
            store.save(&journal)?;
        }
        Ok(id)
    }
    pub fn notebook_replay(
        &self,
        after: u64,
        session: Option<&str>,
    ) -> Option<crate::notebook::Replay> {
        let status = self.persistence.lock().unwrap().clone();
        self.grid
            .lock()
            .unwrap()
            .notebook
            .as_ref()
            .map(|n| n.journal.replay(after, session, status))
    }
    pub fn notebook_tags(&self, id: &str, tags: Vec<String>) -> Result<()> {
        let journal = {
            let mut g = self.grid.lock().unwrap();
            let notebook = g
                .notebook
                .as_mut()
                .ok_or_else(|| anyhow::anyhow!("notebook is disabled"))?;
            notebook.journal.tags(id, tags)?;
            self.store.as_ref().map(|_| notebook.journal.clone())
        };
        // Acknowledge durable tag edits only after saving, including after PTY EOF.
        if let (Some(store), Some(journal)) = (&self.store, journal) {
            if let Err(e) = store.save(&journal) {
                *self.persistence.lock().unwrap() = format!("storage_error: {e}");
                return Err(e);
            }
            *self.persistence.lock().unwrap() = "saved".into();
        }
        Ok(())
    }
    pub fn notebook_cell(&self, id: &str) -> Option<crate::notebook::Cell> {
        self.grid
            .lock()
            .unwrap()
            .notebook
            .as_ref()?
            .journal
            .cell(id)
            .cloned()
    }
    pub fn notebook_enabled(&self) -> bool {
        self.grid.lock().unwrap().notebook.is_some()
    }
    pub fn resize(&self, rows: u16, cols: u16) -> Result<()> {
        if !(2..=240).contains(&cols) || !(1..=100).contains(&rows) {
            bail!("size must be 2..240 columns and 1..100 rows");
        }
        self.commands
            .try_send(Command::Resize(Size { rows, cols }))
            .map_err(|_| anyhow::anyhow!("input queue unavailable"))
    }
    pub fn terminate(&self) -> Result<()> {
        {
            let mut child = self.child.lock().unwrap();
            if child.try_wait()?.is_none() {
                child.kill()?;
            }
        }
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(1);
        while !self.grid.lock().unwrap().eof && std::time::Instant::now() < deadline {
            thread::sleep(std::time::Duration::from_millis(10));
        }
        let mut g = self.grid.lock().unwrap();
        if let Some(n) = &mut g.notebook {
            n.finish();
            if let Some(store) = &self.store {
                store.save(&n.journal)?;
            }
        }
        Ok(())
    }
    pub fn snapshot(&self) -> Snapshot {
        let g = self.grid.lock().unwrap();
        let term = &g.term;
        let content = term.renderable_content();
        let cells = (0..term.screen_lines())
            .map(|r| {
                (0..term.columns())
                    .map(|c| {
                        let cell = &term.grid()[Line(r as i32)][Column(c)];
                        let mut text = cell.c.to_string();
                        if let Some(z) = cell.zerowidth() {
                            text.extend(z);
                        }
                        let (fg, bg) = if cell.flags.contains(Flags::INVERSE) {
                            (cell.bg, cell.fg)
                        } else {
                            (cell.fg, cell.bg)
                        };
                        if cell.flags.contains(Flags::HIDDEN) {
                            text = " ".into();
                        }
                        Cell {
                            text,
                            fg: color(fg),
                            bg: color(bg),
                            bold: cell.flags.contains(Flags::BOLD),
                            wide: cell.flags.contains(Flags::WIDE_CHAR),
                            spacer: cell.flags.contains(Flags::WIDE_CHAR_SPACER),
                        }
                    })
                    .collect()
            })
            .collect();
        Snapshot {
            revision: g.revision,
            shell: g.shell.clone(),
            rows: term.screen_lines(),
            cols: term.columns(),
            cells,
            cursor: (
                content.cursor.point.line.0.max(0) as usize,
                content.cursor.point.column.0,
            ),
            show_cursor: content.mode.contains(TermMode::SHOW_CURSOR),
            app_cursor: content.mode.contains(TermMode::APP_CURSOR),
            bracketed_paste: content.mode.contains(TermMode::BRACKETED_PASTE),
            eof: g.eof,
            exit: g.exit.clone(),
            io_error: g.io_error.clone(),
        }
    }
}
impl Drop for Terminal {
    fn drop(&mut self) {
        self.persistence_stop
            .store(true, std::sync::atomic::Ordering::Release);
        if let Ok(mut child) = self.child.lock() {
            if matches!(child.try_wait(), Ok(None)) {
                let _ = child.kill();
            }
        }
        if let Some(worker) = self.persistence_worker.take() {
            let _ = worker.join();
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bash_hooks_gate_commands_and_report_exit_status() {
        let dir = tempfile::tempdir().unwrap();
        let terminal = Terminal::spawn(dir.path(), "/bin/bash").unwrap();
        let wait_ready = |id| {
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(8);
            loop {
                let snapshot = terminal.snapshot();
                if snapshot.shell.phase == crate::shell::Phase::Ready
                    && snapshot.shell.command_id == id
                {
                    return snapshot;
                }
                assert!(
                    std::time::Instant::now() < deadline,
                    "shell did not become ready: {:?}",
                    snapshot.shell
                );
                std::thread::sleep(std::time::Duration::from_millis(20));
            }
        };
        wait_ready(0);
        terminal
            .execute("printf 'composer-ok'; false".into(), 0)
            .unwrap();
        assert!(terminal.execute("echo duplicate".into(), 0).is_err());
        let result = wait_ready(1);
        assert_eq!(result.shell.exit_code, Some(1));
        assert!(terminal.execute("echo stale".into(), 0).is_err());
        assert!(terminal.execute("echo bad\x1b".into(), 1).is_err());
        terminal.input(b"draft".to_vec()).unwrap();
        assert_eq!(
            terminal.snapshot().shell.phase,
            crate::shell::Phase::Editing
        );
        assert!(terminal.execute("echo mixed".into(), 1).is_err());
        terminal.terminate().unwrap();
    }
    #[test]
    fn parser_is_chunk_independent_and_restores_alternate_screen() {
        let (tx, _) = mpsc::sync_channel(32);
        let size = Size { rows: 4, cols: 20 };
        let trace = "hello α界\x1b[?1049hother\x1b[?1049l\r\nnext".as_bytes();
        let render = |chunks: usize| {
            let mut term = Term::new(Config::default(), &size, Listener(tx.clone()));
            let mut parser: ansi::Processor = ansi::Processor::new();
            for part in trace.chunks(chunks) {
                parser.advance(&mut term, part);
            }
            (0..4)
                .map(|r| {
                    (0..20)
                        .map(|c| term.grid()[Line(r)][Column(c)].c)
                        .collect::<String>()
                })
                .collect::<Vec<_>>()
        };
        let expected = render(trace.len());
        assert!(expected[0].starts_with("hello α界"));
        for n in 1..trace.len() {
            assert_eq!(expected, render(n));
        }
    }
}
