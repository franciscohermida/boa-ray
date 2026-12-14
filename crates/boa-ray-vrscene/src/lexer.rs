//! Splits `.vrscene` text into tokens. Strings are raw: V-Ray writes Windows paths like
//! `"renders\out\"` with single backslashes, so a backslash is never an escape.

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Tok<'a> {
    Ident(&'a str),
    Int(i64),
    Float(f64),
    Str(&'a str),
    /// `#include`, `#time` and other directives, without the `#`.
    Directive(&'a str),
    Punct(char),
    /// `::` between a plugin and one of its outputs.
    Scope,
    Eof,
}

#[derive(Debug, Clone, Copy)]
pub struct Token<'a> {
    pub tok: Tok<'a>,
    pub at: usize,
}

pub struct Lexer<'a> {
    src: &'a str,
    pos: usize,
}

impl<'a> Lexer<'a> {
    pub fn new(src: &'a str) -> Self {
        Lexer { src, pos: 0 }
    }

    fn peek_byte(&self, ahead: usize) -> Option<u8> {
        self.src.as_bytes().get(self.pos + ahead).copied()
    }

    fn skip_space(&mut self) {
        let b = self.src.as_bytes();
        while self.pos < b.len() {
            if b[self.pos].is_ascii_whitespace() {
                self.pos += 1;
            } else if b[self.pos] == b'/' && b.get(self.pos + 1) == Some(&b'/') {
                while self.pos < b.len() && b[self.pos] != b'\n' {
                    self.pos += 1;
                }
            } else {
                break;
            }
        }
    }

    pub fn next(&mut self) -> Result<Token<'a>, (usize, String)> {
        self.skip_space();
        let at = self.pos;
        let Some(c) = self.peek_byte(0) else {
            return Ok(Token { tok: Tok::Eof, at });
        };
        let tok = match c {
            b'"' | b'\'' => {
                let body = at + 1;
                let len = self.src[body..]
                    .find(c as char)
                    .ok_or((at, "unterminated string".to_string()))?;
                self.pos = body + len + 1;
                Tok::Str(&self.src[body..body + len])
            }
            b'#' => {
                self.pos += 1;
                let start = self.pos;
                self.eat_ident_chars();
                Tok::Directive(&self.src[start..self.pos])
            }
            b':' if self.peek_byte(1) == Some(b':') => {
                self.pos += 2;
                Tok::Scope
            }
            b'0'..=b'9' => self.number()?,
            b'.' if self.peek_byte(1).is_some_and(|d| d.is_ascii_digit()) => self.number()?,
            c if is_ident_start(c) => {
                self.eat_ident_chars();
                Tok::Ident(&self.src[at..self.pos])
            }
            b'{' | b'}' | b'(' | b')' | b'[' | b']' | b'=' | b';' | b',' | b'.' | b'+' | b'-'
            | b'*' | b'/' => {
                self.pos += 1;
                Tok::Punct(c as char)
            }
            _ => {
                let ch = self.src[at..].chars().next().unwrap();
                return Err((at, format!("unexpected character {ch:?}")));
            }
        };
        Ok(Token { tok, at })
    }

    fn eat_ident_chars(&mut self) {
        while let Some(c) = self.peek_byte(0) {
            if is_ident_char(c) {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn number(&mut self) -> Result<Tok<'a>, (usize, String)> {
        let start = self.pos;
        let mut float = false;
        while let Some(c) = self.peek_byte(0) {
            match c {
                b'0'..=b'9' => self.pos += 1,
                b'.' => {
                    float = true;
                    self.pos += 1;
                }
                b'e' | b'E' => {
                    float = true;
                    self.pos += 1;
                    if matches!(self.peek_byte(0), Some(b'+' | b'-')) {
                        self.pos += 1;
                    }
                }
                _ => break,
            }
        }
        // V-Ray may print non-finite floats as 1.#INF or 1.#QNAN
        if self.peek_byte(0) == Some(b'#') {
            let rest = &self.src[self.pos..];
            for (suffix, value) in [
                ("#INF", f64::INFINITY),
                ("#QNAN", f64::NAN),
                ("#IND", f64::NAN),
            ] {
                if rest.starts_with(suffix) {
                    self.pos += suffix.len();
                    while self.peek_byte(0).is_some_and(|d| d.is_ascii_digit()) {
                        self.pos += 1;
                    }
                    return Ok(Tok::Float(value));
                }
            }
        }
        let text = &self.src[start..self.pos];
        let bad = || (start, format!("bad number {text:?}"));
        if float {
            text.parse().map(Tok::Float).map_err(|_| bad())
        } else {
            text.parse()
                .map(Tok::Int)
                .or_else(|_| text.parse().map(Tok::Float))
                .map_err(|_| bad())
        }
    }
}

fn is_ident_start(c: u8) -> bool {
    c.is_ascii_alphabetic() || c == b'_' || c >= 0x80
}

fn is_ident_char(c: u8) -> bool {
    c.is_ascii_alphanumeric() || matches!(c, b'_' | b'@' | b'|') || c >= 0x80
}
