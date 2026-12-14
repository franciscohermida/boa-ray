use std::path::Path;

use indexmap::IndexMap;

use crate::lexer::{Lexer, Tok, Token};
use crate::value::{Key, PluginRef, Transform, Value};
use crate::{Error, Plugin, Scene, decode};

pub fn parse_into(scene: &mut Scene, src: &str, path: Option<&Path>) -> Result<(), Error> {
    let file = path
        .map(|p| format!("{}: ", p.display()))
        .unwrap_or_default();
    let syntax = |at: usize, message: String| {
        let before = &src[..at.min(src.len())];
        let line = before.matches('\n').count() + 1;
        let column = before.len() - before.rfind('\n').map_or(0, |i| i + 1) + 1;
        Error::Syntax {
            file: file.clone(),
            line,
            column,
            message,
        }
    };
    // Tokens are read as the parser needs them, one ahead: a 136 MB scene lexed whole first was about 35 million
    // tokens held at once, and with the parse past 3 GB in a browser worker, whose memory stops at 4
    let mut p = Parser::new(src);
    let result = parse_with(scene, &mut p, path, &syntax);
    // A lexing error stopped the parse; it, not what the parser made of the stop, is the error
    match p.lex_error.take() {
        Some((at, m)) => Err(syntax(at, m)),
        None => result,
    }
}

fn parse_with<'a, F: Fn(usize, String) -> Error>(
    scene: &mut Scene,
    p: &mut Parser<'a>,
    path: Option<&Path>,
    syntax: &F,
) -> Result<(), Error> {
    let mut time: Option<f64> = None;
    loop {
        let t = p.peek();
        match t.tok {
            Tok::Eof => return Ok(()),
            Tok::Directive("include") => {
                p.advance();
                let Tok::Str(name) = p.bump().tok else {
                    return Err(syntax(t.at, "#include needs a file name in quotes".into()));
                };
                let Some(path) = path else {
                    return Err(syntax(
                        t.at,
                        "#include needs Scene::load, which knows the file's folder".into(),
                    ));
                };
                let target = path.parent().unwrap_or(Path::new(".")).join(name);
                crate::load_into(scene, &target)?;
            }
            Tok::Directive("time") => {
                p.advance();
                let v = p.expr().map_err(|(at, m)| syntax(at, m))?;
                time = Some(
                    v.as_f64()
                        .ok_or_else(|| syntax(t.at, "#time needs a number".into()))?,
                );
            }
            Tok::Directive(other) => {
                return Err(syntax(t.at, format!("unknown directive #{other}")));
            }
            _ => p.plugin(scene, time).map_err(|(at, m)| syntax(at, m))?,
        }
    }
}

type PResult<T> = Result<T, (usize, String)>;

struct Parser<'a> {
    lexer: Lexer<'a>,
    /// The token the parser is looking at.
    current: Token<'a>,
    /// Where lexing failed: the parse then sees the end of the file there, and this is the error reported.
    lex_error: Option<(usize, String)>,
    /// The lexer has given its end-of-file token.
    ended: bool,
}

impl<'a> Parser<'a> {
    fn new(src: &'a str) -> Parser<'a> {
        let mut p = Parser {
            lexer: Lexer::new(src),
            current: Token { tok: Tok::Eof, at: 0 },
            lex_error: None,
            ended: false,
        };
        p.advance();
        p
    }

    /// Moves to the next token (staying at the end once there).
    fn advance(&mut self) {
        if self.ended {
            return;
        }
        self.current = match self.lexer.next() {
            Ok(t) => {
                self.ended = t.tok == Tok::Eof;
                t
            }
            Err((at, m)) => {
                self.lex_error = Some((at, m));
                self.ended = true;
                Token { tok: Tok::Eof, at }
            }
        };
    }

    fn peek(&self) -> Token<'a> {
        self.current
    }

    fn bump(&mut self) -> Token<'a> {
        let t = self.current;
        if t.tok != Tok::Eof {
            self.advance();
        }
        t
    }

    fn expect(&mut self, c: char) -> PResult<()> {
        let t = self.bump();
        if t.tok == Tok::Punct(c) {
            Ok(())
        } else {
            Err((t.at, format!("expected '{c}', found {}", show(t.tok))))
        }
    }

    fn eat(&mut self, c: char) -> bool {
        if self.peek().tok == Tok::Punct(c) {
            self.advance();
            true
        } else {
            false
        }
    }

    fn ident(&mut self, what: &str) -> PResult<&'a str> {
        let t = self.bump();
        match t.tok {
            Tok::Ident(s) => Ok(s),
            other => Err((t.at, format!("expected {what}, found {}", show(other)))),
        }
    }

    fn plugin(&mut self, scene: &mut Scene, time: Option<f64>) -> PResult<()> {
        let at = self.peek().at;
        let kind = self.ident("a plugin type")?;
        let name = self.ident("a plugin name")?;
        self.expect('{')?;
        let plugin = scene
            .plugins
            .entry(name.to_string())
            .or_insert_with(|| Plugin {
                kind: kind.to_string(),
                name: name.to_string(),
                params: IndexMap::new(),
            });
        if plugin.kind != kind {
            return Err((
                at,
                format!("{name} was declared as {} and now as {kind}", plugin.kind),
            ));
        }
        while !self.eat('}') {
            let param = self.ident("a parameter name")?;
            self.expect('=')?;
            let value = self.expr()?;
            if !self.eat(';') && self.peek().tok != Tok::Punct('}') {
                return Err((self.peek().at, format!("expected ';' after {param}")));
            }
            assign(&mut plugin.params, param, value, time);
        }
        Ok(())
    }

    fn expr(&mut self) -> PResult<Value> {
        let mut left = self.term()?;
        loop {
            let t = self.peek();
            let op = match t.tok {
                Tok::Punct(c @ ('+' | '-')) => c,
                _ => return Ok(left),
            };
            self.advance();
            let right = self.term()?;
            left = arith(t.at, op, left, right)?;
        }
    }

    fn term(&mut self) -> PResult<Value> {
        let mut left = self.unary()?;
        loop {
            let t = self.peek();
            let op = match t.tok {
                Tok::Punct(c @ ('*' | '/')) => c,
                _ => return Ok(left),
            };
            self.advance();
            let right = self.unary()?;
            left = arith(t.at, op, left, right)?;
        }
    }

    fn unary(&mut self) -> PResult<Value> {
        let t = self.peek();
        if self.eat('-') {
            return match self.unary()? {
                Value::Int(v) => Ok(Value::Int(-v)),
                Value::Float(v) => Ok(Value::Float(-v)),
                Value::Vector(v) => Ok(Value::Vector(v.map(|x| -x))),
                other => Err((t.at, format!("can't negate a {}", other.type_name()))),
            };
        }
        self.primary()
    }

    fn primary(&mut self) -> PResult<Value> {
        let t = self.bump();
        match t.tok {
            Tok::Int(v) => Ok(Value::Int(v)),
            Tok::Float(v) => Ok(Value::Float(v)),
            Tok::Str(s) => Ok(Value::String(s.to_string())),
            Tok::Punct('(') => {
                let v = self.expr()?;
                self.expect(')')?;
                Ok(v)
            }
            Tok::Ident(name) if self.peek().tok == Tok::Punct('(') => {
                self.advance();
                self.call(t.at, name)
            }
            Tok::Ident("true") => Ok(Value::Bool(true)),
            Tok::Ident("false") => Ok(Value::Bool(false)),
            Tok::Ident(name) => {
                let output = if self.peek().tok == Tok::Scope {
                    self.advance();
                    Some(self.ident("an output name")?.to_string())
                } else {
                    None
                };
                if self.peek().tok == Tok::Punct('.') {
                    return Err((
                        t.at,
                        format!("property references ({name}.param) aren't supported yet"),
                    ));
                }
                Ok(Value::Ref(PluginRef {
                    plugin: name.to_string(),
                    output,
                }))
            }
            other => Err((t.at, format!("expected a value, found {}", show(other)))),
        }
    }

    /// Everything after `Name(`: constructors, hex lists and `interpolate`.
    fn call(&mut self, at: usize, name: &str) -> PResult<Value> {
        if let Some(kind) = name.strip_suffix("Hex") {
            let t = self.bump();
            let Tok::Str(s) = t.tok else {
                return Err((t.at, format!("{name} needs a string")));
            };
            self.expect(')')?;
            let bytes = decode::payload(s).map_err(|m| (t.at, m))?;
            let value = match kind {
                "ListInt" => decode::ints(&bytes).map(Value::ListInt),
                "ListFloat" => decode::floats(&bytes).map(Value::ListFloat),
                "ListVector" => decode::vectors(&bytes).map(Value::ListVector),
                "ListColor" => decode::vectors(&bytes).map(Value::ListColor),
                "Transform" => decode::transform(&bytes).map(Value::Transform),
                _ => Err(format!("{name} isn't a known hex type")),
            };
            return value.map_err(|m| (t.at, m));
        }
        if name == "interpolate" {
            let mut keys = Vec::new();
            loop {
                self.expect('(')?;
                let kt = self.peek().at;
                let time = self
                    .expr()?
                    .as_f64()
                    .ok_or((kt, "a keyframe time must be a number".into()))?;
                self.expect(',')?;
                let value = self.expr()?;
                self.expect(')')?;
                keys.push(Key { time, value });
                if !self.eat(',') {
                    break;
                }
            }
            self.expect(')')?;
            keys.sort_by(|a, b| a.time.total_cmp(&b.time));
            return Ok(Value::Animated(keys));
        }

        let mut args = Vec::new();
        if !self.eat(')') {
            loop {
                args.push(self.expr()?);
                if self.eat(')') {
                    break;
                }
                self.expect(',')?;
            }
        }
        let num = |v: &Value| {
            v.as_f64()
                .map(|x| x as f32)
                .ok_or((at, format!("{name} takes numbers, got a {}", v.type_name())))
        };
        let vec3 = |v: &Value| match v {
            Value::Vector(x) | Value::Color(x) => Ok(*x),
            other => Err((
                at,
                format!("{name} takes vectors, got a {}", other.type_name()),
            )),
        };
        let arity = |n: usize| {
            if args.len() == n {
                Ok(())
            } else {
                Err((at, format!("{name} takes {n} values, got {}", args.len())))
            }
        };
        match name {
            "Vector" => {
                arity(3)?;
                Ok(Value::Vector([
                    num(&args[0])?,
                    num(&args[1])?,
                    num(&args[2])?,
                ]))
            }
            "Color" => {
                arity(3)?;
                Ok(Value::Color([
                    num(&args[0])?,
                    num(&args[1])?,
                    num(&args[2])?,
                ]))
            }
            "AColor" => {
                arity(4)?;
                Ok(Value::AColor([
                    num(&args[0])?,
                    num(&args[1])?,
                    num(&args[2])?,
                    num(&args[3])?,
                ]))
            }
            "Matrix" => {
                arity(3)?;
                Ok(Value::Matrix([
                    vec3(&args[0])?,
                    vec3(&args[1])?,
                    vec3(&args[2])?,
                ]))
            }
            "Transform" => {
                arity(2)?;
                let Value::Matrix(matrix) = args[0] else {
                    return Err((at, "Transform takes a Matrix first".into()));
                };
                let o = vec3(&args[1])?;
                Ok(Value::Transform(Transform {
                    matrix,
                    offset: o.map(f64::from),
                }))
            }
            "List" => Ok(Value::List(args)),
            "ListInt" => args
                .iter()
                .map(|v| {
                    v.as_i64()
                        .map(|x| x as i32)
                        .ok_or((at, "ListInt takes integers".into()))
                })
                .collect::<PResult<_>>()
                .map(Value::ListInt),
            "ListFloat" => args
                .iter()
                .map(num)
                .collect::<PResult<_>>()
                .map(Value::ListFloat),
            "ListVector" => args
                .iter()
                .map(vec3)
                .collect::<PResult<_>>()
                .map(Value::ListVector),
            "ListColor" => args
                .iter()
                .map(vec3)
                .collect::<PResult<_>>()
                .map(Value::ListColor),
            "ListString" => args
                .iter()
                .map(|v| {
                    v.as_str()
                        .map(str::to_string)
                        .ok_or((at, "ListString takes strings".into()))
                })
                .collect::<PResult<_>>()
                .map(Value::ListString),
            _ => Err((at, format!("the function {name}() isn't supported yet"))),
        }
    }
}

/// Arithmetic on plain numbers, which is all Max exports have been seen to use.
fn arith(at: usize, op: char, a: Value, b: Value) -> PResult<Value> {
    if let (Value::Int(x), Value::Int(y)) = (&a, &b)
        && op != '/'
    {
        return Ok(Value::Int(match op {
            '+' => x + y,
            '-' => x - y,
            _ => x * y,
        }));
    }
    match (a.as_f64(), b.as_f64()) {
        (Some(x), Some(y)) => Ok(Value::Float(match op {
            '+' => x + y,
            '-' => x - y,
            '*' => x * y,
            _ => x / y,
        })),
        _ => Err((
            at,
            format!(
                "'{op}' on a {} and a {} isn't supported yet",
                a.type_name(),
                b.type_name()
            ),
        )),
    }
}

/// Sets a parameter. Under `#time t` the value becomes a keyframe at t; keyframes merge with the
/// ones already there, replacing a key at the same time.
fn assign(params: &mut IndexMap<String, Value>, name: &str, value: Value, time: Option<f64>) {
    let incoming = match (value, time) {
        (Value::Animated(keys), _) => keys,
        (value, Some(time)) => vec![Key { time, value }],
        (value, None) => {
            params.insert(name.to_string(), value);
            return;
        }
    };
    let merged = match params.get_mut(name) {
        Some(Value::Animated(keys)) => keys,
        _ => {
            params.insert(name.to_string(), Value::Animated(Vec::new()));
            let Some(Value::Animated(keys)) = params.get_mut(name) else {
                unreachable!()
            };
            keys
        }
    };
    for key in incoming {
        merged.retain(|k| k.time != key.time);
        merged.push(key);
    }
    merged.sort_by(|a, b| a.time.total_cmp(&b.time));
}

fn show(t: Tok) -> String {
    match t {
        Tok::Ident(s) => format!("'{s}'"),
        Tok::Int(v) => v.to_string(),
        Tok::Float(v) => v.to_string(),
        Tok::Str(_) => "a string".into(),
        Tok::Directive(d) => format!("#{d}"),
        Tok::Punct(c) => format!("'{c}'"),
        Tok::Scope => "'::'".into(),
        Tok::Eof => "the end of the file".into(),
    }
}
