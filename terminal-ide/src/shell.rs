//! OSC 133 shell lifecycle. Advisory state, never an authentication signal.
use serde::Serialize;
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Phase {
    #[default]
    Unknown,
    Prompt,
    Ready,
    Editing,
    Running,
}
#[derive(Clone, Debug, PartialEq)]
pub enum Marker {
    Prompt,
    Ready,
    Started,
    Finished(Option<i32>),
    Cwd(String),
}
/// The only interpretation of lifecycle metadata, used by both notebook and shell.
pub fn parse_marker(bytes: &[u8]) -> Option<Marker> {
    let text = std::str::from_utf8(bytes).ok()?;
    if let Some(cwd) = text.strip_prefix("7;file://localhost") {
        return (cwd.starts_with('/') && !cwd.chars().any(char::is_control))
            .then(|| Marker::Cwd(cwd.into()));
    }
    let mut parts = text.split(';');
    if parts.next()? != "133" {
        return None;
    }
    match parts.next()? {
        "A" => Some(Marker::Prompt),
        "B" => Some(Marker::Ready),
        "C" => Some(Marker::Started),
        "D" => Some(Marker::Finished(parts.next().and_then(|s| s.parse().ok()))),
        _ => None,
    }
}
#[derive(Clone, Debug, Default, Serialize)]
pub struct State {
    pub phase: Phase,
    pub command_id: u64,
    pub exit_code: Option<i32>,
    pub cwd: Option<String>,
    #[serde(skip)]
    parser: crate::stream::Parser,
    #[serde(skip)]
    submission_pending: bool,
}
impl State {
    pub fn advance(&mut self, bytes: &[u8]) -> Vec<crate::stream::Token> {
        let tokens = self.parser.advance(bytes);
        for token in &tokens {
            if let crate::stream::Token::Shell(marker) = token {
                match marker {
                    Marker::Prompt if !self.submission_pending => self.phase = Phase::Prompt,
                    Marker::Ready if !self.submission_pending => self.phase = Phase::Ready,
                    Marker::Prompt | Marker::Ready => (),
                    Marker::Started => {
                        self.phase = Phase::Running;
                        if !self.submission_pending {
                            self.command_id += 1;
                        }
                        self.submission_pending = false;
                        self.exit_code = None;
                    }
                    Marker::Finished(code) => {
                        self.submission_pending = false;
                        self.phase = Phase::Prompt;
                        self.exit_code = *code;
                    }
                    Marker::Cwd(cwd) => self.cwd = Some(cwd.clone()),
                }
            }
        }
        tokens
    }
    /// Reserve the command epoch at acceptance, not at an advisory output marker.
    pub fn submitted(&mut self) {
        self.command_id += 1;
        self.phase = Phase::Running;
        self.submission_pending = true;
        self.exit_code = None;
    }
    pub fn finish(&mut self) -> Vec<crate::stream::Token> {
        self.parser.finish()
    }
}
pub fn launch(shell: &str) -> String {
    use crate::transport::quote;
    let name = std::path::Path::new(shell)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("");
    let (file, source, command) = match name {
        "bash" => (
            "bashrc",
            include_str!("../shell/bash.sh"),
            format!("exec {} --rcfile \"$ide_tmp/bashrc\" -i", quote(shell)),
        ),
        "zsh" => (
            ".zshrc",
            include_str!("../shell/zsh.sh"),
            format!(
                "IDE_ORIGINAL_ZDOTDIR=\"${{ZDOTDIR:-$HOME}}\" ZDOTDIR=\"$ide_tmp\" exec {} -i",
                quote(shell)
            ),
        ),
        _ => return format!("exec {} -i", quote(shell)),
    };
    let environment = if name == "zsh" {
        format!(
            "printf %s {} > \"$ide_tmp/.zshenv\" || exit 1; ",
            quote(include_str!("../shell/zshenv.sh"))
        )
    } else {
        String::new()
    };
    format!("ide_tmp=$(mktemp -d) || exit 1; trap 'rm -rf -- \"$ide_tmp\"' EXIT; printf %s {} > \"$ide_tmp/{}\" || exit 1; export IDE_STARTUP_DIR=\"$ide_tmp\"; {}{}", quote(source), file, environment, command)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn lifecycle_is_chunk_independent() {
        let trace = b"\x1b]133;A\x07prompt\x1b]133;B\x1b\\\x1b]133;C\x07output\x1b]133;D;7\x07\x1b]133;A\x07\x1b]133;B\x07";
        for n in 1..=trace.len() {
            let mut state = State::default();
            for part in trace.chunks(n) {
                state.advance(part);
            }
            assert_eq!(state.phase, Phase::Ready);
            assert_eq!(state.command_id, 1);
            assert_eq!(state.exit_code, Some(7));
        }
    }
    #[test]
    fn accepted_submission_is_fenced_across_readline_redraw_and_syntax_error() {
        let mut state = State::default();
        state.advance(b"\x1b]133;B\x07");
        state.submitted();
        assert_eq!(state.command_id, 1);
        state.advance(b"\x1b]133;A\x07prompt\x1b]133;B\x07echo");
        assert_eq!(state.phase, Phase::Running);
        state.advance(b"\x1b]133;C\x07");
        assert_eq!(state.command_id, 1);
        state.advance(b"\x1b]133;D;0\x07\x1b]133;B\x07");
        state.submitted();
        state.advance(b"syntax error\x1b]133;D;2\x07\x1b]133;B\x07");
        assert_eq!(state.command_id, 2);
        assert_eq!(state.phase, Phase::Ready);
    }
    #[test]
    fn ignores_other_osc_and_bounds_buffer() {
        let mut state = State::default();
        state.advance(b"\x1b]0;title\x07");
        assert_eq!(state.phase, Phase::Unknown);
        state.advance(b"\x1b]");
        state.advance(&vec![b'x'; 10000]);

        state.advance(b"\x07\x1b]133;B\x07");
        assert_eq!(state.phase, Phase::Ready);
    }
}
