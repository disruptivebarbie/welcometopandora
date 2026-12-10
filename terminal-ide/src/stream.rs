//! Bounded, incremental terminal tokenization shared by shell hooks and notebook.
//! Strings other than recognized shell metadata are discarded, never displayed.
use crate::shell::Marker;

#[derive(Clone, Debug, PartialEq)]
pub enum Token {
    Print(char),
    Control(u8),
    Csi(Vec<u8>),
    Shell(Marker),
}
#[derive(Clone, Debug, Default)]
enum Mode {
    #[default]
    Ground,
    Escape,
    EscapeIntermediate,
    Csi,
    Osc,
    String,
}
#[derive(Clone, Debug, Default)]
pub struct Parser {
    mode: Mode,
    pending: Vec<u8>,
    utf8: Vec<u8>,
    escaped: bool,
    overflow: bool,
}
impl Parser {
    pub fn advance(&mut self, bytes: &[u8]) -> Vec<Token> {
        let mut tokens = Vec::new();
        let mut cursor = 0;
        while cursor < bytes.len() {
            if matches!(self.mode, Mode::Ground) && self.utf8.is_empty() {
                let count = dk_payload_simd::printable_prefix(&bytes[cursor..]);
                if count > 0 {
                    tokens.extend(
                        bytes[cursor..cursor + count]
                            .iter()
                            .map(|b| Token::Print(*b as char)),
                    );
                    cursor += count;
                    continue;
                }
            }
            let b = bytes[cursor];
            cursor += 1;
            match self.mode {
                Mode::Ground => {
                    if b == 27 || b < 32 || b == 127 {
                        self.flush_utf8(&mut tokens);
                        if b == 27 {
                            self.mode = Mode::Escape;
                        } else {
                            tokens.push(Token::Control(b));
                        }
                    } else {
                        self.print(b, &mut tokens);
                    }
                }
                Mode::Escape => {
                    self.pending.clear();
                    self.overflow = false;
                    self.escaped = false;
                    self.mode = match b {
                        b'[' => Mode::Csi,
                        b']' => Mode::Osc,
                        b'P' | b'X' | b'^' | b'_' => Mode::String,
                        0x20..=0x2f => Mode::EscapeIntermediate,
                        27 => Mode::Escape,
                        _ => Mode::Ground,
                    };
                }
                Mode::EscapeIntermediate => {
                    if b == 27 {
                        self.mode = Mode::Escape;
                    } else if !(0x20..=0x2f).contains(&b) {
                        self.mode = Mode::Ground;
                    }
                }
                Mode::Csi => {
                    if b == 27 {
                        self.mode = Mode::Escape;
                    } else if b == 0x18 || b == 0x1a {
                        self.mode = Mode::Ground;
                    } else if (0x40..=0x7e).contains(&b) {
                        if !self.overflow {
                            self.pending.push(b);
                            tokens.push(Token::Csi(std::mem::take(&mut self.pending)));
                        }
                        self.mode = Mode::Ground;
                    } else if self.pending.len() < 256 {
                        self.pending.push(b);
                    } else {
                        self.overflow = true;
                        self.pending.clear();
                    }
                }
                Mode::Osc | Mode::String => {
                    let osc = matches!(self.mode, Mode::Osc);
                    if (osc && b == 7) || (self.escaped && b == b'\\') {
                        if osc && !self.overflow {
                            if self.escaped {
                                self.pending.pop();
                            }
                            if let Some(marker) = crate::shell::parse_marker(&self.pending) {
                                tokens.push(Token::Shell(marker));
                            }
                        }
                        self.pending.clear();
                        self.mode = Mode::Ground;
                        self.escaped = false;
                    } else if b == 0x18 || b == 0x1a {
                        self.pending.clear();
                        self.mode = Mode::Ground;
                        self.escaped = false;
                    } else {
                        if osc && !self.overflow {
                            if self.pending.len() < 4096 {
                                self.pending.push(b);
                            } else {
                                self.pending.clear();
                                self.overflow = true;
                            }
                        }
                        self.escaped = b == 27;
                    }
                }
            }
        }
        tokens
    }
    pub fn finish(&mut self) -> Vec<Token> {
        let mut tokens = Vec::new();
        self.flush_utf8(&mut tokens);
        tokens
    }
    fn flush_utf8(&mut self, tokens: &mut Vec<Token>) {
        if !self.utf8.is_empty() {
            tokens.push(Token::Print('\u{fffd}'));
            self.utf8.clear();
        }
    }
    fn print(&mut self, b: u8, tokens: &mut Vec<Token>) {
        if !self.utf8.is_empty() && !(0x80..=0xbf).contains(&b) {
            self.flush_utf8(tokens);
        }
        self.utf8.push(b);
        match std::str::from_utf8(&self.utf8) {
            Ok(text) => {
                tokens.extend(text.chars().map(Token::Print));
                self.utf8.clear();
            }
            Err(e) if e.error_len().is_some() || self.utf8.len() >= 4 => self.flush_utf8(tokens),
            Err(_) => (),
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn all_partitions_preserve_unicode_and_controls() {
        let bytes =
            "α界🙂\x1b[31mred\x1b[0m\r\x08\x1b]133;C\x1b\\\x1b]52;c;evil\x07\x1bPignored\x1b\\done"
                .as_bytes();
        let expected = Parser::default().advance(bytes);
        for size in 1..=bytes.len() {
            let mut p = Parser::default();
            let actual: Vec<_> = bytes.chunks(size).flat_map(|s| p.advance(s)).collect();
            assert_eq!(actual, expected, "chunk {size}");
        }
    }
    #[test]
    fn bounded_strings_are_discarded_until_terminated() {
        let mut p = Parser::default();
        p.advance(b"\x1b]");
        assert!(p.advance(&vec![b'x'; 100_000]).is_empty());
        assert!(p.pending.len() <= 4096);
        assert_eq!(
            p.advance(b"\x07ok"),
            vec![Token::Print('o'), Token::Print('k')]
        );
        p.advance(b"\x1b[");
        p.advance(&vec![b'1'; 100_000]);
        assert!(p.pending.len() <= 256);
        assert_eq!(p.advance(b"m!"), vec![Token::Print('!')]);
    }
    #[test]
    fn malformed_utf8_does_not_swallow_ascii() {
        assert_eq!(
            Parser::default().advance(b"\xf0ok"),
            vec![
                Token::Print('\u{fffd}'),
                Token::Print('o'),
                Token::Print('k')
            ]
        );
    }
}
