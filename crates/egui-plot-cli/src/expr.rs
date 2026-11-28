//! Zero-dependency recursive-descent mathematical expression parser and evaluator.

use std::collections::HashSet;
use std::f64::consts::{E, PI, TAU};

#[derive(Clone, Debug)]
enum Token {
    Num(f64),
    Ident(String),
    Plus,
    Minus,
    Star,
    Slash,
    Caret,
    LParen,
    RParen,
    Comma,
}

#[derive(Clone, Debug)]
enum Node {
    Num(f64),
    Var(String),
    Neg(Box<Node>),
    BinOp(BinOp, Box<Node>, Box<Node>),
    Call(String, Vec<Node>),
}

#[derive(Clone, Copy, Debug)]
enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Pow,
}

/// Compiled arithmetic expression over real variables such as `x`, `y`, `t`, `theta`, and `r`.
#[derive(Clone, Debug)]
pub struct Expr {
    root: Node,
    vars: HashSet<String>,
}

impl Expr {
    /// Parses a mathematical expression string such as `"sin(x) * exp(-0.1 * x)"`.
    pub fn parse(input: &str) -> Result<Self, String> {
        let tokens = tokenize(input)?;
        if tokens.is_empty() {
            return Err("empty mathematical expression".to_owned());
        }
        let mut pos = 0;
        let root = parse_add(&tokens, &mut pos)?;
        if pos < tokens.len() {
            return Err(format!(
                "unexpected trailing token {:?} in expression {input:?}",
                tokens[pos]
            ));
        }
        let mut vars = HashSet::new();
        collect_vars(&root, &mut vars);
        Ok(Self { root, vars })
    }

    /// Returns `true` when the expression references `name` as a variable.
    #[must_use]
    pub fn uses_var(&self, name: &str) -> bool {
        self.vars.contains(name)
    }

    /// Evaluates a 1D expression where `x` and `t` both bind to `x`.
    #[must_use]
    pub fn eval_1d(&self, x: f64) -> f64 {
        eval_node(&self.root, x, 0.0, false)
    }

    /// Evaluates a 2D expression where `x`/`t` bind to `x`, `y` binds to `y`, and `r` binds to `hypot(x, y)`.
    #[must_use]
    pub fn eval_2d(&self, x: f64, y: f64) -> f64 {
        eval_node(&self.root, x, y, true)
    }
}

/// Samples `expr` uniformly across `[x_min, x_max]` into `(xs, ys)`.
pub fn eval_range_1d(
    expr_str: &str,
    xlim: [f64; 2],
    samples: usize,
) -> Result<(Vec<f64>, Vec<f64>), String> {
    let expr = Expr::parse(expr_str)?;
    let n = samples.max(2);
    let [x0, x1] = xlim;
    if !x0.is_finite() || !x1.is_finite() {
        return Err("xlim bounds must be finite".to_owned());
    }
    let mut xs = Vec::with_capacity(n);
    let mut ys = Vec::with_capacity(n);
    let denom = (n - 1) as f64;
    for i in 0..n {
        let x = x0 + (x1 - x0) * (i as f64 / denom);
        xs.push(x);
        ys.push(expr.eval_1d(x));
    }
    Ok((xs, ys))
}

/// Column X, row Y, and flattened row-major Z grid sampled from a 2D formula.
pub type GridSamples2D = (Vec<f64>, Vec<f64>, Vec<f64>);

/// Samples a 2D expression `f(x, y)` on a `[cols x rows]` grid into row-major `(xs, ys, z)`.
pub fn eval_grid_2d(
    expr_str: &str,
    xlim: [f64; 2],
    ylim: [f64; 2],
    cols: usize,
    rows: usize,
) -> Result<GridSamples2D, String> {
    let expr = Expr::parse(expr_str)?;
    let nx = cols.max(2);
    let ny = rows.max(2);
    let [x0, x1] = xlim;
    let [y0, y1] = ylim;
    if !x0.is_finite() || !x1.is_finite() || !y0.is_finite() || !y1.is_finite() {
        return Err("xlim/ylim bounds must be finite".to_owned());
    }
    let xs: Vec<f64> = (0..nx)
        .map(|c| x0 + (x1 - x0) * (c as f64 / (nx - 1) as f64))
        .collect();
    let ys: Vec<f64> = (0..ny)
        .map(|r| y0 + (y1 - y0) * (r as f64 / (ny - 1) as f64))
        .collect();
    let mut z = Vec::with_capacity(nx * ny);
    for &y in &ys {
        for &x in &xs {
            z.push(expr.eval_2d(x, y));
        }
    }
    Ok((xs, ys, z))
}

fn tokenize(input: &str) -> Result<Vec<Token>, String> {
    let bytes = input.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        match b {
            b'+' => {
                out.push(Token::Plus);
                i += 1;
            }
            b'-' => {
                out.push(Token::Minus);
                i += 1;
            }
            b'*' => {
                out.push(Token::Star);
                i += 1;
            }
            b'/' => {
                out.push(Token::Slash);
                i += 1;
            }
            b'^' => {
                out.push(Token::Caret);
                i += 1;
            }
            b'(' => {
                out.push(Token::LParen);
                i += 1;
            }
            b')' => {
                out.push(Token::RParen);
                i += 1;
            }
            b',' => {
                out.push(Token::Comma);
                i += 1;
            }
            b'0'..=b'9' | b'.' => {
                let start = i;
                while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b'.') {
                    i += 1;
                }
                if i < bytes.len() && (bytes[i] == b'e' || bytes[i] == b'E') {
                    let save = i;
                    i += 1;
                    if i < bytes.len() && (bytes[i] == b'+' || bytes[i] == b'-') {
                        i += 1;
                    }
                    let digits_start = i;
                    while i < bytes.len() && bytes[i].is_ascii_digit() {
                        i += 1;
                    }
                    if i == digits_start {
                        i = save;
                    }
                }
                let s = &input[start..i];
                let val: f64 = s
                    .parse()
                    .map_err(|_| format!("invalid numeric literal {s:?}"))?;
                out.push(Token::Num(val));
            }
            b'a'..=b'z' | b'A'..=b'Z' | b'_' => {
                let start = i;
                while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                    i += 1;
                }
                out.push(Token::Ident(input[start..i].to_ascii_lowercase()));
            }
            _ => {
                return Err(format!(
                    "unexpected character {:?} at offset {i} in expression {input:?}",
                    input[i..].chars().next().unwrap_or('?')
                ));
            }
        }
    }
    Ok(out)
}

fn parse_add(tokens: &[Token], pos: &mut usize) -> Result<Node, String> {
    let mut left = parse_mul(tokens, pos)?;
    while *pos < tokens.len() {
        let op = match tokens[*pos] {
            Token::Plus => BinOp::Add,
            Token::Minus => BinOp::Sub,
            _ => break,
        };
        *pos += 1;
        let right = parse_mul(tokens, pos)?;
        left = Node::BinOp(op, Box::new(left), Box::new(right));
    }
    Ok(left)
}

fn parse_mul(tokens: &[Token], pos: &mut usize) -> Result<Node, String> {
    let mut left = parse_pow(tokens, pos)?;
    while *pos < tokens.len() {
        let op = match tokens[*pos] {
            Token::Star => BinOp::Mul,
            Token::Slash => BinOp::Div,
            _ => break,
        };
        *pos += 1;
        let right = parse_pow(tokens, pos)?;
        left = Node::BinOp(op, Box::new(left), Box::new(right));
    }
    Ok(left)
}

fn parse_pow(tokens: &[Token], pos: &mut usize) -> Result<Node, String> {
    let base = parse_unary(tokens, pos)?;
    if *pos < tokens.len() && matches!(tokens[*pos], Token::Caret) {
        *pos += 1;
        let exp = parse_pow(tokens, pos)?;
        return Ok(Node::BinOp(BinOp::Pow, Box::new(base), Box::new(exp)));
    }
    Ok(base)
}

fn parse_unary(tokens: &[Token], pos: &mut usize) -> Result<Node, String> {
    if *pos >= tokens.len() {
        return Err("unexpected end of expression".to_owned());
    }
    match tokens[*pos] {
        Token::Plus => {
            *pos += 1;
            parse_unary(tokens, pos)
        }
        Token::Minus => {
            *pos += 1;
            Ok(Node::Neg(Box::new(parse_unary(tokens, pos)?)))
        }
        _ => parse_primary(tokens, pos),
    }
}

fn parse_primary(tokens: &[Token], pos: &mut usize) -> Result<Node, String> {
    if *pos >= tokens.len() {
        return Err("unexpected end of expression".to_owned());
    }
    match tokens[*pos].clone() {
        Token::Num(v) => {
            *pos += 1;
            Ok(Node::Num(v))
        }
        Token::LParen => {
            *pos += 1;
            let inner = parse_add(tokens, pos)?;
            match tokens.get(*pos) {
                Some(Token::RParen) => {
                    *pos += 1;
                    Ok(inner)
                }
                _ => Err("missing closing parenthesis ')'".to_owned()),
            }
        }
        Token::Ident(name) => {
            *pos += 1;
            if matches!(tokens.get(*pos), Some(Token::LParen)) {
                *pos += 1;
                let mut args = Vec::new();
                if !matches!(tokens.get(*pos), Some(Token::RParen)) {
                    loop {
                        args.push(parse_add(tokens, pos)?);
                        match tokens.get(*pos) {
                            Some(Token::Comma) => {
                                *pos += 1;
                            }
                            Some(Token::RParen) => break,
                            _ => {
                                return Err(format!(
                                    "expected ',' or ')' in call to function {name:?}"
                                ));
                            }
                        }
                    }
                }
                *pos += 1;
                validate_call(&name, args.len())?;
                Ok(Node::Call(name, args))
            } else {
                match name.as_str() {
                    "pi" => Ok(Node::Num(PI)),
                    "tau" => Ok(Node::Num(TAU)),
                    "e" => Ok(Node::Num(E)),
                    "x" | "y" | "t" | "theta" | "r" => Ok(Node::Var(name)),
                    _ => Err(format!(
                        "unknown identifier {name:?} (allowed variables: x, y, t, theta, r; constants: pi, tau, e)"
                    )),
                }
            }
        }
        other => Err(format!("unexpected token {other:?} in expression")),
    }
}

fn validate_call(name: &str, argc: usize) -> Result<(), String> {
    let expected = match name {
        "sin" | "cos" | "tan" | "asin" | "acos" | "atan" | "sinh" | "cosh" | "tanh" | "exp"
        | "ln" | "log" | "log10" | "log2" | "sqrt" | "cbrt" | "abs" | "floor" | "ceil"
        | "round" | "sign" | "sinc" => 1,
        "atan2" | "min" | "max" | "hypot" | "pow" => 2,
        "clamp" => 3,
        _ => return Err(format!("unknown math function {name:?}")),
    };
    if argc != expected {
        return Err(format!(
            "function {name} expects {expected} argument(s), got {argc}"
        ));
    }
    Ok(())
}

fn collect_vars(node: &Node, out: &mut HashSet<String>) {
    match node {
        Node::Num(_) => {}
        Node::Var(v) => {
            out.insert(v.clone());
        }
        Node::Neg(inner) => collect_vars(inner, out),
        Node::BinOp(_, a, b) => {
            collect_vars(a, out);
            collect_vars(b, out);
        }
        Node::Call(_, args) => {
            for arg in args {
                collect_vars(arg, out);
            }
        }
    }
}

fn eval_node(node: &Node, x: f64, y: f64, is_2d: bool) -> f64 {
    match node {
        Node::Num(v) => *v,
        Node::Var(name) => match name.as_str() {
            "x" | "t" | "theta" => x,
            "y" => y,
            "r" => {
                if is_2d {
                    x.hypot(y)
                } else {
                    x.abs()
                }
            }
            _ => f64::NAN,
        },
        Node::Neg(inner) => -eval_node(inner, x, y, is_2d),
        Node::BinOp(op, a, b) => {
            let va = eval_node(a, x, y, is_2d);
            let vb = eval_node(b, x, y, is_2d);
            match op {
                BinOp::Add => va + vb,
                BinOp::Sub => va - vb,
                BinOp::Mul => va * vb,
                BinOp::Div => va / vb,
                BinOp::Pow => va.powf(vb),
            }
        }
        Node::Call(name, args) => {
            let v0 = eval_node(&args[0], x, y, is_2d);
            match name.as_str() {
                "sin" => v0.sin(),
                "cos" => v0.cos(),
                "tan" => v0.tan(),
                "asin" => v0.asin(),
                "acos" => v0.acos(),
                "atan" => v0.atan(),
                "sinh" => v0.sinh(),
                "cosh" => v0.cosh(),
                "tanh" => v0.tanh(),
                "exp" => v0.exp(),
                "ln" | "log" => v0.ln(),
                "log10" => v0.log10(),
                "log2" => v0.log2(),
                "sqrt" => v0.sqrt(),
                "cbrt" => v0.cbrt(),
                "abs" => v0.abs(),
                "floor" => v0.floor(),
                "ceil" => v0.ceil(),
                "round" => v0.round(),
                "sign" => {
                    if v0.is_nan() {
                        f64::NAN
                    } else if v0 > 0.0 {
                        1.0
                    } else if v0 < 0.0 {
                        -1.0
                    } else {
                        0.0
                    }
                }
                "sinc" => {
                    if v0.abs() < 1e-12 {
                        1.0
                    } else {
                        v0.sin() / v0
                    }
                }
                "atan2" => v0.atan2(eval_node(&args[1], x, y, is_2d)),
                "min" => v0.min(eval_node(&args[1], x, y, is_2d)),
                "max" => v0.max(eval_node(&args[1], x, y, is_2d)),
                "hypot" => v0.hypot(eval_node(&args[1], x, y, is_2d)),
                "pow" => v0.powf(eval_node(&args[1], x, y, is_2d)),
                "clamp" => {
                    let lo = eval_node(&args[1], x, y, is_2d);
                    let hi = eval_node(&args[2], x, y, is_2d);
                    v0.clamp(lo, hi)
                }
                _ => f64::NAN,
            }
        }
    }
}
