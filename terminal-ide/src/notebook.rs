//! Versioned notebook IR and display compiler. This module never executes text.
use crate::{shell::Marker, stream::Token};
use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::time::{SystemTime, UNIX_EPOCH};

pub const VERSION: u32 = 1;
pub const MAX_CELLS: usize = 200;
pub const MAX_CELL_BYTES: usize = 256 * 1024;
pub const MAX_DOCUMENT_BYTES: usize = 4 * 1024 * 1024;
pub const MAX_EVENT_BYTES: usize = 2 * 1024 * 1024;
pub const MAX_LINE: usize = 8192;
pub fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Style {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fg: Option<u8>,
    #[serde(default)]
    pub bold: bool,
    #[serde(default)]
    pub italic: bool,
    #[serde(default)]
    pub underline: bool,
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Span {
    pub text: String,
    pub style: Style,
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Node {
    pub line: u64,
    pub kind: String,
    pub text: String,
    pub spans: Vec<Span>,
    pub complete: bool,
}
fn node_bytes(node: &Node) -> usize {
    serde_json::to_vec(node).unwrap().len()
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Cell {
    pub id: String,
    pub session_id: String,
    pub kind: String,
    pub source: Option<String>,
    pub source_cell_id: Option<String>,
    pub cwd: String,
    pub submitted_at: u64,
    pub started_at: Option<u64>,
    pub finished_at: Option<u64>,
    pub duration_ms: Option<u64>,
    pub status: String,
    pub exit_code: Option<i32>,
    pub output: VecDeque<Node>,
    pub tags: Vec<String>,
    pub truncated: bool,
    pub retained_bytes: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub annotation: Option<serde_json::Value>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Change {
    Submitted {
        cell: Cell,
    },
    Started,
    Output {
        node: Node,
    },
    ProgressReplace {
        node: Node,
    },
    Finished {
        exit_code: Option<i32>,
        duration_ms: Option<u64>,
    },
    Interrupted {
        reason: String,
        duration_ms: Option<u64>,
    },
    TerminalMode {
        mode: String,
    },
    Ambient {
        cell: Cell,
    },
    Tags {
        tags: Vec<String>,
    },
    Truncated,
    Evicted,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Event {
    pub version: u32,
    pub session_id: String,
    pub seq: u64,
    pub cell_id: Option<String>,
    pub timestamp: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub retained_from: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub retained_bytes: Option<usize>,
    #[serde(default)]
    pub truncated: bool,
    #[serde(flatten)]
    pub change: Change,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Document {
    pub version: u32,
    pub workspace_id: String,
    pub session_id: String,
    pub seq: u64,
    pub cells: VecDeque<Cell>,
    pub terminal_mode: String,
    pub evicted_cells: u64,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Journal {
    pub document: Document,
    events: VecDeque<Event>,
    event_bytes: usize,
}
#[derive(Serialize)]
pub struct Replay {
    pub version: u32,
    pub session_id: String,
    pub cursor: u64,
    pub oldest_cursor: u64,
    pub gap: Option<String>,
    pub document: Option<Document>,
    pub events: Vec<Event>,
    pub persistence: String,
}
impl Journal {
    pub fn new(workspace_id: String) -> Self {
        Self {
            document: Document {
                version: VERSION,
                workspace_id,
                session_id: uuid::Uuid::new_v4().to_string(),
                seq: 0,
                cells: VecDeque::new(),
                terminal_mode: "awaiting_hooks".into(),
                evicted_cells: 0,
            },
            events: VecDeque::new(),
            event_bytes: 0,
        }
    }
    pub fn cell(&self, id: &str) -> Option<&Cell> {
        self.document.cells.iter().find(|c| c.id == id)
    }
    fn emit(&mut self, cell_id: Option<String>, change: Change) {
        self.document.seq += 1;
        let mut event = Event {
            retained_from: None,
            retained_bytes: None,
            truncated: false,
            version: VERSION,
            session_id: self.document.session_id.clone(),
            seq: self.document.seq,
            cell_id,
            timestamp: now(),
            change,
        };
        self.apply(&event);
        if let Change::Output { node } | Change::ProgressReplace { node } = &event.change {
            if let Some(cell) = event.cell_id.as_deref().and_then(|id| self.cell(id)) {
                event.retained_from = Some(cell.output.front().map_or(node.line + 1, |n| n.line));
                event.truncated = cell.truncated;
                event.retained_bytes = Some(cell.retained_bytes);
            }
        }
        self.event_bytes += serde_json::to_vec(&event).unwrap().len();
        self.events.push_back(event);
        while self.event_bytes > MAX_EVENT_BYTES || self.events.len() > 4096 {
            if let Some(e) = self.events.pop_front() {
                self.event_bytes = self
                    .event_bytes
                    .saturating_sub(serde_json::to_vec(&e).unwrap().len());
            }
        }
    }
    fn apply(&mut self, e: &Event) {
        match &e.change {
            Change::Submitted { cell } | Change::Ambient { cell } => {
                self.document.cells.push_back(cell.clone());
                return;
            }
            Change::TerminalMode { mode } => {
                self.document.terminal_mode = mode.clone();
                return;
            }
            Change::Evicted => {
                self.document
                    .cells
                    .retain(|c| Some(&c.id) != e.cell_id.as_ref());
                self.document.evicted_cells += 1;
                return;
            }
            _ => (),
        }
        let Some(c) = self
            .document
            .cells
            .iter_mut()
            .find(|c| Some(&c.id) == e.cell_id.as_ref())
        else {
            return;
        };
        match &e.change {
            Change::Started => {
                c.status = "running".into();
                c.started_at = Some(e.timestamp);
            }
            Change::Output { node } | Change::ProgressReplace { node } => {
                if let Some(previous) = c.output.pop_back_if(|n| n.line == node.line) {
                    c.retained_bytes = c.retained_bytes.saturating_sub(node_bytes(&previous));
                }
                c.retained_bytes += node_bytes(node);
                c.output.push_back(node.clone());
                while c.retained_bytes > MAX_CELL_BYTES || c.output.len() > 4096 {
                    if let Some(n) = c.output.pop_front() {
                        c.retained_bytes = c.retained_bytes.saturating_sub(node_bytes(&n));
                        c.truncated = true;
                    }
                }
            }
            Change::Finished {
                exit_code,
                duration_ms,
            } => {
                c.exit_code = *exit_code;
                c.duration_ms = *duration_ms;
                c.finished_at = Some(e.timestamp);
                c.status = match exit_code {
                    Some(0) => "succeeded",
                    Some(130) | Some(137) | Some(143) => "interrupted",
                    Some(_) => "failed",
                    None => "unknown",
                }
                .into();
            }
            Change::Interrupted { duration_ms, .. } => {
                c.status = "interrupted".into();
                c.duration_ms = *duration_ms;
                c.finished_at = Some(e.timestamp);
            }
            Change::Tags { tags } => c.tags = tags.clone(),
            Change::Truncated => c.truncated = true,
            _ => (),
        }
    }
    fn retain(&mut self, active: Option<&str>) {
        loop {
            let too_large = self.document.cells.len() > MAX_CELLS
                || self
                    .document
                    .cells
                    .iter()
                    .map(|c| c.retained_bytes + c.source.as_ref().map_or(0, String::len))
                    .sum::<usize>()
                    > MAX_DOCUMENT_BYTES;
            if !too_large {
                break;
            }
            let Some(id) = self
                .document
                .cells
                .iter()
                .find(|c| Some(c.id.as_str()) != active)
                .map(|c| c.id.clone())
            else {
                break;
            };
            self.emit(Some(id), Change::Evicted);
        }
    }
    pub fn replay(&self, after: u64, session: Option<&str>, persistence: String) -> Replay {
        let oldest = self
            .events
            .front()
            .map_or(self.document.seq, |e| e.seq.saturating_sub(1));
        let gap = if session.is_some_and(|s| s != self.document.session_id) {
            Some("session_changed")
        } else if after > self.document.seq {
            Some("cursor_ahead")
        } else if after < oldest {
            Some("events_evicted")
        } else {
            None
        };
        let reset = after == 0 || gap.is_some();
        Replay {
            version: VERSION,
            session_id: self.document.session_id.clone(),
            cursor: self.document.seq,
            oldest_cursor: oldest,
            gap: gap.map(str::to_owned),
            document: reset.then(|| self.document.clone()),
            events: if reset {
                vec![]
            } else {
                self.events
                    .iter()
                    .filter(|e| e.seq > after)
                    .cloned()
                    .collect()
            },
            persistence,
        }
    }
    pub fn tags(&mut self, id: &str, tags: Vec<String>) -> Result<()> {
        if self.cell(id).is_none() {
            bail!("cell not retained");
        }
        if tags.len() > 16
            || tags
                .iter()
                .any(|t| t.is_empty() || t.len() > 64 || t.chars().any(char::is_control))
        {
            bail!("use up to 16 tags of 1..64 bytes without control characters");
        }
        let mut tags = tags;
        tags.sort();
        tags.dedup();
        self.emit(Some(id.into()), Change::Tags { tags });
        Ok(())
    }
    pub fn expire(&mut self, retention_ms: u64) {
        let cutoff = now().saturating_sub(retention_ms);
        let expired: Vec<_> = self
            .document
            .cells
            .iter()
            .filter(|c| {
                c.submitted_at < cutoff && !["running", "submitted"].contains(&c.status.as_str())
            })
            .map(|c| c.id.clone())
            .collect();
        if !expired.is_empty() {
            for id in expired {
                self.emit(Some(id), Change::Evicted);
            }
            self.events.clear();
            self.event_bytes = 0;
        }
    }
    pub fn restart(&mut self) {
        self.document.session_id = uuid::Uuid::new_v4().to_string();
        let unfinished: Vec<_> = self
            .document
            .cells
            .iter()
            .filter(|c| ["running", "submitted"].contains(&c.status.as_str()))
            .map(|c| c.id.clone())
            .collect();
        for id in unfinished {
            self.emit(
                Some(id),
                Change::Interrupted {
                    reason: "daemon restarted; execution was not replayed".into(),
                    duration_ms: None,
                },
            );
        }
        self.emit(
            None,
            Change::TerminalMode {
                mode: "awaiting_hooks".into(),
            },
        );
    }
}
#[derive(Clone)]
struct Glyph {
    ch: char,
    style: Style,
}
pub struct Notebook {
    pub journal: Journal,
    active: Option<String>,
    ambient: Option<String>,
    capture: bool,
    started: bool,
    hooks: bool,
    alternate: bool,
    cwd: String,
    line: Vec<Glyph>,
    column: usize,
    line_id: u64,
    dirty: bool,
    progress: bool,
    clipped: bool,
    style: Style,
    started_clock: Option<std::time::Instant>,
}
impl Notebook {
    pub fn new(journal: Journal, cwd: String) -> Self {
        Self {
            journal,
            active: None,
            ambient: None,
            capture: true,
            started: false,
            hooks: false,
            alternate: false,
            cwd,
            line: vec![],
            column: 0,
            line_id: 0,
            dirty: false,
            progress: false,
            clipped: false,
            style: Style::default(),
            started_clock: None,
        }
    }
    fn cell(&self, kind: &str, source: Option<String>, source_cell_id: Option<String>) -> Cell {
        Cell {
            id: uuid::Uuid::new_v4().to_string(),
            session_id: self.journal.document.session_id.clone(),
            kind: kind.into(),
            source,
            source_cell_id,
            cwd: self.cwd.clone(),
            submitted_at: now(),
            started_at: None,
            finished_at: None,
            duration_ms: None,
            status: if kind == "command" {
                "submitted"
            } else {
                "ambient"
            }
            .into(),
            exit_code: None,
            output: VecDeque::new(),
            tags: vec![],
            truncated: false,
            retained_bytes: 0,
            annotation: None,
        }
    }
    pub fn annotate(
        &mut self,
        output: terminal_agent_core::macros::AgentOutput,
        source: Option<String>,
    ) -> Result<String> {
        self.validate_source(source.as_deref())?;
        let mut cell = self.cell("agent", None, source);
        cell.status = "annotated".into();
        let source_digest = cell
            .source_cell_id
            .as_deref()
            .and_then(|id| self.journal.cell(id))
            .map(|source| {
                use sha2::{Digest, Sha256};
                format!(
                    "{:x}",
                    Sha256::digest(serde_json::to_vec(&source.output).unwrap())
                )
            });
        cell.finished_at = Some(now());
        cell.annotation = Some(
            serde_json::json!({"provider":output.provider, "model_digest":output.model_digest,
            "adapter_digest":output.adapter_digest, "output_digest":output.output_digest, "source_output_digest":source_digest}),
        );
        let node = Node {
            line: 0,
            kind: "text".into(),
            spans: vec![],
            text: output.text,
            complete: true,
        };
        cell.retained_bytes = node_bytes(&node);
        anyhow::ensure!(
            cell.retained_bytes <= MAX_CELL_BYTES,
            "annotation exceeds cell limit"
        );
        cell.output.push_back(node);
        let id = cell.id.clone();
        self.journal
            .emit(Some(id.clone()), Change::Submitted { cell });
        self.journal.retain(self.active.as_deref());
        Ok(id)
    }
    pub fn validate_source(&self, source: Option<&str>) -> Result<()> {
        if source.is_some_and(|s| self.journal.cell(s).is_none_or(|c| c.kind != "command")) {
            bail!("source cell is not a retained command");
        }
        Ok(())
    }
    pub fn submit(
        &mut self,
        source: String,
        source_cell_id: Option<String>,
        cwd: Option<&str>,
    ) -> String {
        self.flush(false);
        self.reset_line();
        // Advisory markers may have been missing: retain the old receipt explicitly.
        self.interrupt("next command submitted before lifecycle completion");
        if let Some(cwd) = cwd {
            self.cwd = cwd.into();
        }
        let cell = self.cell("command", Some(source), source_cell_id);
        let id = cell.id.clone();
        self.journal
            .emit(Some(id.clone()), Change::Submitted { cell });
        self.active = Some(id.clone());
        self.ambient = None;
        self.capture = false;
        self.started = false;
        self.style = Style::default();
        self.journal.retain(self.active.as_deref());
        id
    }
    pub fn advance(&mut self, tokens: Vec<Token>) {
        for token in tokens {
            match token {
                Token::Shell(marker) => self.marker(marker),
                Token::Csi(bytes) => self.csi(&bytes),
                Token::Print(c) if self.capture && !self.alternate => self.put(c),
                Token::Control(b) if self.capture && !self.alternate => match b {
                    b'\n' => {
                        self.flush(true);
                        self.reset_line();
                    }
                    b'\r' => {
                        self.column = 0;
                        self.progress = true;
                    }
                    8 => self.column = self.column.saturating_sub(1),
                    b'\t' => {
                        let n = 8 - self.column % 8;
                        for _ in 0..n {
                            self.put(' ');
                        }
                    }
                    _ => (),
                },
                _ => (),
            }
        }
        self.flush(false);
        self.journal.retain(self.active.as_deref());
    }
    fn marker(&mut self, marker: Marker) {
        match marker {
            Marker::Cwd(cwd) => self.cwd = cwd,
            Marker::Prompt => {
                self.flush(false);
                self.reset_line();
                self.capture = false;
                self.ambient = None;
            }
            Marker::Ready => {
                self.hooks = true;
                // Readline can re-emit B while redrawing bracketed paste, before C.
                // A prompt after a known start but no D means lifecycle was lost.
                // A redraw before C must never close the pending submission.
                if self.active.is_some() && self.started && !self.capture {
                    self.interrupt("shell returned to its prompt without a finish marker");
                    self.started = false;
                }
                self.capture = self.active.is_none() || self.started;
                self.set_mode("notebook");
            }
            Marker::Started => {
                self.reset_line();
                self.capture = true;
                if !self.started {
                    if let Some(id) = &self.active {
                        self.journal.emit(Some(id.clone()), Change::Started);
                        self.started_clock = Some(std::time::Instant::now());
                    }
                    self.started = true;
                }
            }
            Marker::Finished(code) => {
                self.flush(false);
                self.reset_line();
                if let Some(id) = self.active.take() {
                    let duration_ms = self
                        .started_clock
                        .take()
                        .map(|t| t.elapsed().as_millis() as u64);
                    self.journal.emit(
                        Some(id),
                        Change::Finished {
                            exit_code: code,
                            duration_ms,
                        },
                    );
                }
                self.started = false;
                self.capture = false;
                self.ambient = None;
            }
        }
    }
    fn set_mode(&mut self, mode: &str) {
        if self.journal.document.terminal_mode != mode {
            self.journal.emit(
                self.active.clone(),
                Change::TerminalMode { mode: mode.into() },
            );
        }
    }
    pub fn raw_input(&mut self) {
        if self.active.is_none() {
            self.capture = false;
            self.set_mode("untracked_input");
        }
    }
    fn put(&mut self, ch: char) {
        if self.column >= MAX_LINE {
            self.clipped = true;
            return;
        }
        while self.line.len() <= self.column {
            self.line.push(Glyph {
                ch: ' ',
                style: Style::default(),
            });
        }
        self.line[self.column] = Glyph {
            ch,
            style: self.style.clone(),
        };
        self.column += 1;
        self.dirty = true;
    }
    fn reset_line(&mut self) {
        self.line.clear();
        self.column = 0;
        self.line_id += 1;
        self.dirty = false;
        self.progress = false;
        self.clipped = false;
    }
    fn owner(&mut self) -> String {
        if let Some(id) = &self.active {
            return id.clone();
        }
        if let Some(id) = &self.ambient {
            if self.journal.cell(id).is_some() {
                return id.clone();
            }
        }
        let cell = self.cell(
            if self.hooks { "background" } else { "startup" },
            None,
            None,
        );
        let id = cell.id.clone();
        self.journal
            .emit(Some(id.clone()), Change::Ambient { cell });
        self.ambient = Some(id.clone());
        id
    }
    fn flush(&mut self, complete: bool) {
        if !self.capture || self.alternate || (!self.dirty && !complete) {
            return;
        }
        let id = self.owner();
        let mut spans: Vec<Span> = Vec::new();
        for g in &self.line {
            if let Some(last) = spans.last_mut().filter(|s| s.style == g.style) {
                last.text.push(g.ch);
            } else {
                spans.push(Span {
                    text: g.ch.to_string(),
                    style: g.style.clone(),
                });
            }
        }
        let mut text: String = self.line.iter().map(|g| g.ch).collect();
        if complete {
            text.push('\n');
            if let Some(span) = spans.last_mut() {
                span.text.push('\n');
            } else {
                spans.push(Span {
                    text: "\n".into(),
                    style: Style::default(),
                });
            }
        }
        let node = Node {
            line: self.line_id,
            kind: if self.progress {
                "progress"
            } else if spans.iter().any(|s| s.style != Style::default()) {
                "styled"
            } else {
                "text"
            }
            .into(),
            text,
            spans,
            complete,
        };
        let change = if self
            .journal
            .cell(&id)
            .is_some_and(|c| c.output.back().is_some_and(|n| n.line == self.line_id))
        {
            Change::ProgressReplace { node }
        } else {
            Change::Output { node }
        };
        self.journal.emit(Some(id.clone()), change);
        if self.clipped {
            self.journal.emit(Some(id), Change::Truncated);
        }
        self.dirty = false;
    }
    fn csi(&mut self, bytes: &[u8]) {
        let Some((&final_byte, params)) = bytes.split_last() else {
            return;
        };
        if (final_byte == b'h' || final_byte == b'l') && params.first() == Some(&b'?') {
            let alternate = params[1..]
                .split(|b| *b == b';')
                .any(|s| [b"47".as_slice(), b"1047", b"1049"].contains(&s));
            if alternate {
                self.flush(false);
                self.reset_line();
                self.alternate = final_byte == b'h';
                self.set_mode(if self.alternate {
                    "alternate_screen"
                } else if self.hooks {
                    "notebook"
                } else {
                    "awaiting_hooks"
                });
            }
            return;
        }
        if !self.capture || self.alternate {
            return;
        }
        let p: Vec<u16> = params
            .split(|b| *b == b';')
            .map(|p| {
                std::str::from_utf8(p)
                    .ok()
                    .and_then(|p| p.parse().ok())
                    .unwrap_or(0)
            })
            .collect();
        match final_byte {
            b'K' => {
                match p.first().copied().unwrap_or(0) {
                    0 => self.line.truncate(self.column),
                    1 => {
                        for g in self.line.iter_mut().take(self.column + 1) {
                            g.ch = ' ';
                        }
                    }
                    2 => self.line.clear(),
                    _ => return,
                }
                self.dirty = true;
                self.progress = true;
            }
            b'G' => self.column = usize::from(p[0].max(1) - 1).min(MAX_LINE),
            b'C' => self.column = (self.column + usize::from(p[0].max(1))).min(MAX_LINE),
            b'D' => self.column = self.column.saturating_sub(usize::from(p[0].max(1))),
            b'm' => {
                let mut i = 0;
                while i < p.len() {
                    match p[i] {
                        0 => self.style = Style::default(),
                        1 => self.style.bold = true,
                        3 => self.style.italic = true,
                        4 => self.style.underline = true,
                        22 => self.style.bold = false,
                        23 => self.style.italic = false,
                        24 => self.style.underline = false,
                        30..=37 => self.style.fg = Some((p[i] - 30) as u8),
                        90..=97 => self.style.fg = Some((p[i] - 90 + 8) as u8),
                        39 => self.style.fg = None,
                        // Consume unsupported extended colors as a group, not as style codes.
                        38 | 48 | 58 => {
                            i += match p.get(i + 1) {
                                Some(5) => 2,
                                Some(2) => 4,
                                _ => 0,
                            };
                        }
                        _ => (),
                    }
                    i += 1;
                }
            }
            _ => (),
        }
    }
    fn interrupt(&mut self, reason: &str) {
        if let Some(id) = self.active.take() {
            let duration_ms = self
                .started_clock
                .take()
                .map(|t| t.elapsed().as_millis() as u64);
            self.journal.emit(
                Some(id),
                Change::Interrupted {
                    reason: reason.into(),
                    duration_ms,
                },
            );
        }
    }
    pub fn finish(&mut self) {
        self.flush(false);
        self.interrupt("PTY disconnected or shell exited");
        self.set_mode("disconnected");
    }
}

pub mod storage;

#[cfg(test)]
mod tests {
    use super::*;
    fn fixture() -> (Notebook, crate::shell::State) {
        (
            Notebook::new(Journal::new("test".into()), "/workspace".into()),
            crate::shell::State::default(),
        )
    }
    fn feed(n: &mut Notebook, s: &mut crate::shell::State, bytes: &[u8]) {
        n.advance(s.advance(bytes));
    }
    fn text(c: &Cell) -> String {
        c.output.iter().map(|n| n.text.as_str()).collect()
    }
    #[test]
    fn agent_annotations_preserve_receipts_and_replay_is_inert() {
        let (mut n, mut shell) = fixture();
        let original = n.submit("printf original".into(), None, None);
        feed(
            &mut n,
            &mut shell,
            b"\x1b]133;C\x07original\x1b]133;D;7\x07",
        );
        let before = serde_json::to_value(n.journal.cell(&original).unwrap()).unwrap();
        let output = terminal_agent_core::macros::AgentOutput {
            text: "suggestion".into(),
            provider: "fixture".into(),
            model_digest: "a".repeat(64),
            adapter_digest: "b".repeat(64),
            output_digest: "c".repeat(64),
        };
        let id = n.annotate(output, Some(original.clone())).unwrap();
        let cell = n.journal.cell(&id).unwrap();
        assert_eq!(cell.kind, "agent");
        assert_eq!(cell.status, "annotated");
        assert_eq!(cell.exit_code, None);
        assert_eq!(cell.source, None);
        assert!(cell.annotation.as_ref().unwrap()["source_output_digest"].is_string());
        assert_eq!(
            serde_json::to_value(n.journal.cell(&original).unwrap()).unwrap(),
            before
        );
        let first = serde_json::to_value(n.journal.replay(0, None, "test".into())).unwrap();
        assert_eq!(
            first,
            serde_json::to_value(n.journal.replay(0, None, "test".into())).unwrap()
        );
    }
    #[test]
    fn golden_stream_all_fragment_sizes() {
        let trace = "\x1b]133;B\x07echo should disappear\r\n\x1b]133;C\x07α界🙂\n\x1b[31merror\x1b[0m\n10%\r20%\x1b[K\nabc\x08!\n\x1b]52;c;malicious\x07\x1b]8;;javascript:alert(1)\x1b\\safe\x1b]8;;\x1b\\\n\x1b]133;D;1\x1b\\\x1b]133;A\x07prompt\x1b]133;B\x07background\n";
        for size in 1..=trace.len() {
            let (mut n, mut s) = fixture();
            feed(
                &mut n,
                &mut s,
                b"startup\n\x1b]133;A\x07prompt\x1b]133;B\x07",
            );
            let id = n.submit("test".into(), None, None);
            for bytes in trace.as_bytes().chunks(size) {
                feed(&mut n, &mut s, bytes);
            }
            let c = n.journal.cell(&id).unwrap();
            assert_eq!(text(c), "α界🙂\nerror\n20%\nab!\nsafe\n", "chunk {size}");
            assert_eq!(c.status, "failed");
            assert_eq!(c.exit_code, Some(1));
            assert!(c
                .output
                .iter()
                .any(|n| n.spans.iter().any(|s| s.style.fg == Some(1))));
            assert_eq!(n.journal.document.cells.len(), 3);
            assert_eq!(n.journal.document.cells[0].kind, "startup");
            assert_eq!(n.journal.document.cells[2].kind, "background");
            assert_eq!(text(&n.journal.document.cells[2]), "background\n");
        }
    }
    #[test]
    fn alternate_screen_preserves_receipt_and_ignores_fullscreen_noise() {
        let (mut n, mut s) = fixture();
        let id = n.submit("vim".into(), None, None);
        feed(
            &mut n,
            &mut s,
            b"\x1b]133;C\x07before\n\x1b[?1049hFULLSCREEN",
        );
        assert_eq!(n.journal.document.terminal_mode, "alternate_screen");
        assert_eq!(text(n.journal.cell(&id).unwrap()), "before\n");
        feed(&mut n, &mut s, b"\x1b[?1049lafter\n\x1b]133;D;0\x07");
        assert_eq!(text(n.journal.cell(&id).unwrap()), "before\nafter\n");
        assert_eq!(n.journal.cell(&id).unwrap().status, "succeeded");
    }
    #[test]
    fn forged_markers_cannot_create_submissions_and_replay_is_read_only() {
        let (mut n, mut s) = fixture();
        feed(&mut n, &mut s, b"\x1b]133;C;rm -rf /\x07\x1b]133;D;0\x07");
        assert!(n.journal.document.cells.is_empty());
        let id = n.submit("printf ok".into(), None, None);
        let cursor = n.journal.document.seq;
        feed(&mut n, &mut s, b"\x1b]133;C\x07ok\x1b]133;D;0\x07");
        let first = n.journal.replay(cursor, None, "test".into());
        let again = n.journal.replay(cursor, None, "test".into());
        assert_eq!(
            serde_json::to_value(first).unwrap(),
            serde_json::to_value(again).unwrap()
        );
        assert_eq!(
            n.journal
                .document
                .cells
                .iter()
                .filter(|c| c.kind == "command")
                .count(),
            1
        );
        assert_eq!(text(n.journal.cell(&id).unwrap()), "ok");
    }
    #[test]
    fn output_limits_and_cursor_gaps_are_explicit() {
        let (mut n, mut s) = fixture();
        let id = n.submit("flood".into(), None, None);
        feed(&mut n, &mut s, b"\x1b]133;C\x07");
        let bytes = vec![b'x'; MAX_LINE * 4];
        feed(&mut n, &mut s, &bytes);
        assert!(n.line.len() <= MAX_LINE);
        assert!(n.journal.cell(&id).unwrap().truncated);
        for _ in 0..5000 {
            feed(&mut n, &mut s, b"\nmore output");
        }
        assert!(n.journal.cell(&id).unwrap().retained_bytes <= MAX_CELL_BYTES);
        assert!(n.journal.events.len() <= 4096);
        assert!(n.journal.event_bytes <= MAX_EVENT_BYTES);
        assert_eq!(
            n.journal.replay(1, None, "test".into()).gap.as_deref(),
            Some("events_evicted")
        );
        assert_eq!(
            n.journal
                .replay(u64::MAX, None, "test".into())
                .gap
                .as_deref(),
            Some("cursor_ahead")
        );
    }
    #[test]
    fn rerun_provenance_tags_restart_and_retention() {
        let (mut n, mut s) = fixture();
        let id = n.submit("first".into(), None, Some("/one"));
        feed(&mut n, &mut s, b"\x1b]133;C\x07\x1b]133;D;0\x07");
        n.journal
            .tags(&id, vec!["test".into(), "test".into()])
            .unwrap();
        assert_eq!(n.journal.cell(&id).unwrap().tags, vec!["test"]);
        assert!(n.journal.tags(&id, vec!["bad\n".into()]).is_err());
        assert!(n.validate_source(Some("missing")).is_err());
        let next = n.submit("second".into(), Some(id.clone()), Some("/two"));
        assert_eq!(n.journal.cell(&id).unwrap().cwd, "/one");
        assert_eq!(n.journal.cell(&next).unwrap().cwd, "/two");
        assert_eq!(
            n.journal.cell(&next).unwrap().source_cell_id.as_deref(),
            Some(id.as_str())
        );
        let old_session = n.journal.document.session_id.clone();
        n.journal.restart();
        assert_eq!(n.journal.cell(&next).unwrap().status, "interrupted");
        assert_eq!(
            n.journal
                .replay(n.journal.document.seq, Some(&old_session), "test".into())
                .gap
                .as_deref(),
            Some("session_changed")
        );
        for _ in 0..MAX_CELLS {
            n.submit("bounded".into(), None, None);
        }
        assert!(n.journal.document.cells.len() <= MAX_CELLS);
        assert!(n.journal.document.evicted_cells > 0);
    }
    #[test]
    fn missing_finish_marker_is_explicit_after_execution_started() {
        let (mut n, mut s) = fixture();
        let id = n.submit("lost marker".into(), None, None);
        feed(
            &mut n,
            &mut s,
            b"\x1b]133;C\x07result\x1b]133;A\x07prompt\x1b]133;B\x07",
        );
        assert_eq!(n.journal.cell(&id).unwrap().status, "interrupted");
        assert_eq!(text(n.journal.cell(&id).unwrap()), "result");
    }
    #[test]
    fn expired_background_owner_is_recreated() {
        let (mut n, mut s) = fixture();
        feed(&mut n, &mut s, b"\x1b]133;B\x07before\n");
        n.journal.document.cells[0].submitted_at = 0;
        n.journal.expire(1);
        feed(&mut n, &mut s, b"after\n");
        assert_eq!(n.journal.document.cells.len(), 1);
        assert_eq!(text(&n.journal.document.cells[0]), "after\n");
    }
    #[test]
    fn eof_and_interrupt_status_do_not_claim_success() {
        let (mut n, mut s) = fixture();
        let id = n.submit("sleep".into(), None, None);
        feed(&mut n, &mut s, b"\x1b]133;C\x07partial");
        n.finish();
        assert_eq!(n.journal.cell(&id).unwrap().status, "interrupted");
        assert_eq!(text(n.journal.cell(&id).unwrap()), "partial");
        assert_eq!(n.journal.document.terminal_mode, "disconnected");
    }
}
