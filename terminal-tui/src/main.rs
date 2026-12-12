use anyhow::{bail, Context, Result};
use crossterm::{
    event::{self, Event, KeyCode, KeyEvent, KeyModifiers},
    execute,
    terminal::{disable_raw_mode, enable_raw_mode, EnterAlternateScreen, LeaveAlternateScreen},
};
use ratatui::{
    prelude::*,
    widgets::{Block, Paragraph, Widget},
};
use serde::{de::DeserializeOwned, Deserialize};
use serde_json::{json, Value};
use std::{
    io::{self, Read},
    sync::mpsc::{self, SyncSender},
    thread,
    time::{Duration, Instant},
};
use unicode_width::UnicodeWidthStr;

#[derive(Clone, Debug, Deserialize, PartialEq)]
struct Cell {
    text: String,
    fg: String,
    bg: String,
    bold: bool,
    spacer: bool,
}
#[derive(Clone, Debug, Deserialize, PartialEq)]
struct Grid {
    revision: u64,
    cells: Vec<Vec<Cell>>,
    cursor: (usize, usize),
    show_cursor: bool,
    app_cursor: bool,
    bracketed_paste: bool,
    eof: bool,
}
#[derive(Clone, Debug, Deserialize, PartialEq)]
struct Snapshot {
    protocol: u32,
    generation: String,
    workspace: String,
    terminal: Grid,
}
struct Api {
    agent: ureq::Agent,
    url: String,
    token: String,
}
impl Api {
    fn new(url: String, token: String) -> Result<Self> {
        let parsed = url::Url::parse(&url).context("invalid daemon URL")?;
        if parsed.scheme() != "http"
            || !matches!(parsed.host_str(), Some("127.0.0.1" | "localhost" | "[::1]"))
            || !parsed.username().is_empty()
            || parsed.password().is_some()
            || parsed.fragment().is_some()
            || parsed.path() != "/"
            || parsed.query().is_some()
        {
            bail!("use a loopback http://host:port URL (SSH tunnel for remote attachment)");
        }
        Ok(Self {
            agent: ureq::AgentBuilder::new()
                .timeout(Duration::from_secs(2))
                .redirects(0)
                .build(),
            url: url.trim_end_matches('/').into(),
            token,
        })
    }
    fn request<T: DeserializeOwned>(&self, action: Option<Value>) -> Result<T> {
        let request = self
            .agent
            .request(
                if action.is_some() { "POST" } else { "GET" },
                &format!(
                    "{}/api/{}",
                    self.url,
                    if action.is_some() {
                        "action"
                    } else {
                        "snapshot"
                    }
                ),
            )
            .set("Authorization", &format!("Bearer {}", self.token));
        let response = match action {
            Some(v) => request.send_json(v),
            None => request.call(),
        }
        .map_err(|_| {
            anyhow::anyhow!(
                "daemon request failed; action delivery may be uncertain; no input retried"
            )
        })?;
        let mut bytes = Vec::new();
        response
            .into_reader()
            .take(8 * 1024 * 1024 + 1)
            .read_to_end(&mut bytes)?;
        if bytes.len() > 8 * 1024 * 1024 {
            bail!("snapshot exceeds 8 MiB limit");
        }
        Ok(serde_json::from_slice(&bytes)?)
    }
}
const INPUT_QUEUE_CAPACITY: usize = 32;

struct Restore;
fn restore() {
    let _ = disable_raw_mode();
    let _ = execute!(
        io::stdout(),
        event::DisableBracketedPaste,
        LeaveAlternateScreen
    );
}
impl Drop for Restore {
    fn drop(&mut self) {
        restore();
    }
}
fn clean(s: &str) -> String {
    s.chars().filter(|c| !c.is_control()).collect()
}
struct GridWidget<'a>(&'a Grid);
impl Widget for GridWidget<'_> {
    fn render(self, area: Rect, buf: &mut Buffer) {
        for (y, row) in self.0.cells.iter().take(area.height as usize).enumerate() {
            for (x, cell) in row.iter().take(area.width as usize).enumerate() {
                if cell.spacer {
                    continue;
                }
                let symbol = clean(&cell.text);
                let width = UnicodeWidthStr::width(symbol.as_str());
                if width == 0 || width > 2 || x + width > area.width as usize {
                    continue;
                }
                let mut style = Style::default()
                    .fg(cell.fg.parse().unwrap_or(Color::Reset))
                    .bg(cell.bg.parse().unwrap_or(Color::Reset));
                if cell.bold {
                    style = style.add_modifier(Modifier::BOLD);
                }
                buf[(area.x + x as u16, area.y + y as u16)]
                    .set_symbol(&symbol)
                    .set_style(style);
            }
        }
    }
}
fn key_bytes(key: KeyEvent, app_cursor: bool) -> Option<Vec<u8>> {
    let s = match key.code {
        KeyCode::Char(c) if key.modifiers.contains(KeyModifiers::CONTROL) && c.is_ascii() => {
            return Some(vec![(c as u8) & 0x1f])
        }
        KeyCode::Char(c) => c.to_string(),
        KeyCode::Enter => "\r".into(),
        KeyCode::Backspace => "\x7f".into(),
        KeyCode::Tab => "\t".into(),
        KeyCode::Esc => "\x1b".into(),
        KeyCode::Up | KeyCode::Down | KeyCode::Right | KeyCode::Left => format!(
            "\x1b{}{}",
            if app_cursor { "O" } else { "[" },
            match key.code {
                KeyCode::Up => "A",
                KeyCode::Down => "B",
                KeyCode::Right => "C",
                _ => "D",
            }
        ),
        KeyCode::Home => "\x1b[H".into(),
        KeyCode::End => "\x1b[F".into(),
        KeyCode::Delete => "\x1b[3~".into(),
        KeyCode::PageUp => "\x1b[5~".into(),
        KeyCode::PageDown => "\x1b[6~".into(),
        _ => return None,
    };
    let mut bytes = s.into_bytes();
    if key.modifiers.contains(KeyModifiers::ALT) {
        bytes.insert(0, 27);
    }
    Some(bytes)
}
fn submit(tx: &SyncSender<Value>, generation: &str, client: &str, mut action: Value) -> Result<()> {
    action["generation"] = generation.into();
    action["client"] = client.into();
    tx.try_send(action)
        .context("input queue busy; input was not submitted")
}
fn main() -> Result<()> {
    let auto_claim = std::env::args().any(|a| a == "--claim");
    if std::env::args().any(|a| a == "--help") {
        println!("dk-terminal-tui: set DK_IDE_URL=http://127.0.0.1:PORT and DK_IDE_TOKEN from daemon launch. --claim claims control on startup; Ctrl-G claims control manually; Ctrl-Q detaches; Ctrl-C goes to child.");
        return Ok(());
    }
    let api = Api::new(
        std::env::var("DK_IDE_URL").unwrap_or_else(|_| "http://127.0.0.1:8787".into()),
        std::env::var("DK_IDE_TOKEN").context("DK_IDE_TOKEN is required")?,
    )?;
    let initial: Snapshot = api.request(None)?;
    if initial.protocol != 1 {
        bail!("unsupported daemon protocol");
    }
    let (tx, rx) = mpsc::sync_channel::<Value>(INPUT_QUEUE_CAPACITY);
    let (updates, results) = mpsc::sync_channel::<Result<(Snapshot, bool)>>(1);
    thread::spawn(move || loop {
        let mut claimed = false;
        let result = (|| {
            match rx.recv_timeout(Duration::from_millis(50)) {
                Ok(action) => {
                    // Send queued keystrokes in order before fetching another full grid.
                    let queued = rx.try_iter().take(INPUT_QUEUE_CAPACITY - 1);
                    for action in std::iter::once(action).chain(queued) {
                        claimed |= action["type"] == "claim";
                        api.request::<Value>(Some(action))?;
                    }
                }
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    return Err(anyhow::anyhow!("detached"))
                }
                Err(mpsc::RecvTimeoutError::Timeout) => (),
            }
            Ok((api.request(None)?, claimed))
        })();
        if updates.send(result).is_err() {
            break;
        }
    });
    let hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        restore();
        hook(info);
    }));
    let _guard = Restore;
    enable_raw_mode()?;
    execute!(
        io::stdout(),
        EnterAlternateScreen,
        event::EnableBracketedPaste
    )?;
    let mut terminal = ratatui::Terminal::new(CrosstermBackend::new(io::stdout()))?;
    let client = format!(
        "tui-{}-{:?}",
        std::process::id(),
        std::time::SystemTime::now()
    );
    let mut snapshot = initial;
    let mut status = "Read only; Ctrl-G claims control".to_string();
    if auto_claim {
        submit(&tx, &snapshot.generation, &client, json!({"type":"claim"}))?;
        status = "Connecting to shell…".into();
    }
    let mut controlled = false;
    let mut renewed = Instant::now();
    let mut dirty = true;
    loop {
        while let Ok(result) = results.try_recv() {
            match result {
                Ok((next, claimed)) => {
                    if next.protocol != 1 {
                        bail!("daemon protocol changed");
                    }
                    if next.generation != snapshot.generation {
                        controlled = false;
                        status = "Session changed; Ctrl-G to claim new session".into();
                    } else if claimed {
                        if !controlled {
                            let (cols, rows) = crossterm::terminal::size()?;
                            submit(
                                &tx,
                                &next.generation,
                                &client,
                                json!({"type":"resize","cols":cols.max(1),"rows":rows.saturating_sub(3).max(1)}),
                            )?;
                        }
                        controlled = true;
                        renewed = Instant::now();
                        status = "Controlling shell".into();
                    }
                    dirty |= next != snapshot || claimed;
                    snapshot = next;
                }
                Err(e) => {
                    controlled = false;
                    let message = e.to_string();
                    dirty |= status != message;
                    status = message;
                }
            }
        }
        if controlled && !snapshot.terminal.eof && renewed.elapsed() > Duration::from_secs(5) {
            if let Err(e) = submit(&tx, &snapshot.generation, &client, json!({"type":"claim"})) {
                status = e.to_string();
                dirty = true;
            }
            renewed = Instant::now();
        }
        if dirty {
            terminal.draw(|f| {
                let areas = Layout::vertical([
                    Constraint::Length(1),
                    Constraint::Min(1),
                    Constraint::Length(2),
                ])
                .split(f.area());
                f.render_widget(Paragraph::new(clean(&snapshot.workspace)), areas[0]);
                f.render_widget(GridWidget(&snapshot.terminal), areas[1]);
                let display_status = if snapshot.terminal.eof {
                    "Workspace shell exited"
                } else {
                    &status
                };
                f.render_widget(
                    Paragraph::new(format!(
                        "{} | Ctrl-G control | Ctrl-Q detach",
                        clean(display_status)
                    ))
                    .block(Block::default().title("Pandora terminal")),
                    areas[2],
                );
                let (row, col) = snapshot.terminal.cursor;
                if snapshot.terminal.show_cursor
                    && row < areas[1].height as usize
                    && col < areas[1].width as usize
                {
                    f.set_cursor_position((areas[1].x + col as u16, areas[1].y + row as u16));
                }
            })?;
            dirty = false;
        }
        if !event::poll(Duration::from_millis(16))? {
            continue;
        }
        let action = match event::read()? {
            Event::Key(k) if k.kind != event::KeyEventKind::Release => {
                if k.modifiers.contains(KeyModifiers::CONTROL) && k.code == KeyCode::Char('q') {
                    break;
                }
                if k.modifiers.contains(KeyModifiers::CONTROL) && k.code == KeyCode::Char('g') {
                    Some(json!({"type":"claim"}))
                } else if controlled && !snapshot.terminal.eof {
                    key_bytes(k, snapshot.terminal.app_cursor)
                        .map(|bytes| json!({"type":"input","bytes":bytes}))
                } else {
                    None
                }
            }
            Event::Resize(cols, rows) => {
                dirty = true;
                if controlled && !snapshot.terminal.eof {
                    Some(
                        json!({"type":"resize","cols":cols.max(1),"rows":rows.saturating_sub(3).max(1)}),
                    )
                } else {
                    None
                }
            }
            Event::Paste(text) if controlled && !snapshot.terminal.eof => {
                if text.len() > 4096 || text.contains('\x1b') {
                    status = "Paste rejected: maximum 4096 bytes, no escape characters".into();
                    dirty = true;
                    None
                } else {
                    let text = if snapshot.terminal.bracketed_paste {
                        format!("\x1b[200~{text}\x1b[201~")
                    } else {
                        text
                    };
                    Some(json!({"type":"input","bytes":text.into_bytes()}))
                }
            }
            _ => None,
        };
        if let Some(action) = action {
            if let Err(e) = submit(&tx, &snapshot.generation, &client, action) {
                status = e.to_string();
                dirty = true;
            }
        }
    }
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn attachment_url_stays_local_and_keeps_tokens_out_of_urls() {
        for url in [
            "https://example.com",
            "http://example.com",
            "http://127.0.0.1:8787/#secret",
            "http://user@localhost:8787",
            "http://localhost:8787/snapshot",
        ] {
            assert!(Api::new(url.into(), "token".into()).is_err());
        }
        assert!(Api::new("http://127.0.0.1:8787".into(), "token".into()).is_ok());
    }
    #[test]
    fn cursor_mode_and_interrupt() {
        assert_eq!(
            key_bytes(KeyEvent::new(KeyCode::Up, KeyModifiers::NONE), true).unwrap(),
            b"\x1bOA"
        );
        assert_eq!(
            key_bytes(
                KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL),
                false
            )
            .unwrap(),
            vec![3]
        );
    }
    #[test]
    fn bounded_queue_does_not_replay() {
        let (tx, rx) = mpsc::sync_channel(1);
        submit(
            &tx,
            "generation",
            "client",
            json!({"type":"input","bytes":[3]}),
        )
        .unwrap();
        assert!(submit(
            &tx,
            "generation",
            "client",
            json!({"type":"input","bytes":[4]})
        )
        .is_err());
        assert_eq!(rx.recv().unwrap()["bytes"], json!([3]));
        assert!(rx.try_recv().is_err());
    }
    #[test]
    fn grid_filters_escape_and_clips_wide_cells() {
        let grid = Grid {
            revision: 0,
            cells: vec![vec![
                Cell {
                    text: "\x1b".into(),
                    fg: "#ffffff".into(),
                    bg: "#000000".into(),
                    bold: false,
                    spacer: false,
                },
                Cell {
                    text: "界".into(),
                    fg: "#ffffff".into(),
                    bg: "#000000".into(),
                    bold: false,
                    spacer: false,
                },
            ]],
            cursor: (0, 0),
            show_cursor: false,
            app_cursor: false,
            bracketed_paste: false,
            eof: false,
        };
        let mut buf = Buffer::empty(Rect::new(0, 0, 2, 1));
        GridWidget(&grid).render(buf.area, &mut buf);
        assert_eq!(buf[(0, 0)].symbol(), " ");
        assert_eq!(buf[(1, 0)].symbol(), " ");
    }
}
