//! The reference side of tools/rust_oracle.py: runs patterns on the `regex`
//! crate, or on `fancy-regex` when `regex` rejects them, and prints what
//! each verb returns.
//!
//! Requests, one per line of the file named by the first argument:
//!
//! ```text
//! P <id> <engine> <mode> <hex pattern> <hex pattern of the full match>
//! I <id> <n> <hex input>
//! ```
//!
//! engine: `r` regex, `f` fancy-regex, `a` regex, else fancy-regex.
//! mode: `b` bytes (`unicode(false)`), `u` text, `m` bytes with
//! `unicode(true)`, for a pattern with `(?-u:...)` parts that match single
//! bytes. The crate's bytes API reports the empty matches inside a
//! character, its text API (`utf8_empty`) does not: with `m` they are refused
//! as there, and the search goes on one byte later (tools/byte_parts.py).
//!
//! Answers: `B <id>` when a pattern is begun (a crash belongs to the last
//! one), `P <id> r|f|E [error]` once it compiled and
//! `I <id> <n> M<full match> Q<search from 0, 1, n/2, n> I<all matches>
//! [R<replace> T<template> P<split>]` per input; `X<error>` stands for the
//! fields of an input fancy-regex gave up on. With fancy-regex the second
//! opinion of its unoptimised form follows as `U<all matches>` and
//! `V<full match>` where it differs. The groups of a match are `start,end;start,end;...` with -1,-1
//! for a group that did not take part.
use std::io::Write;
use std::panic::{catch_unwind, AssertUnwindSafe};

const FOLD: usize = 150;

fn fnv(b: &[u8]) -> String {
    let mut h: u64 = 1469598103934665603;
    for &c in b {
        h = (h ^ c as u64).wrapping_mul(1099511628211);
    }
    format!("{}:{}", b.len(), h % 1000000007)
}

fn fold(items: &[String]) -> String {
    let txt = items.concat();
    if items.len() > FOLD {
        return format!("#{}:{}", items.len(), fnv(txt.as_bytes()));
    }
    txt
}

type Groups = Vec<Option<(usize, usize)>>;

fn show(g: &Option<Groups>) -> String {
    match g {
        None => "-".to_string(),
        Some(g) => g
            .iter()
            .map(|s| s.map_or("-1,-1".to_string(), |(a, b)| format!("{a},{b}")))
            .collect::<Vec<_>>()
            .join(";"),
    }
}

/// `<$0|$1|$N>`, N the last group.
fn template(n: usize) -> String {
    if n < 2 {
        "<${0}>".to_string()
    } else {
        format!("<${{0}}|${{1}}|${{{}}}>", n - 1)
    }
}

enum Rx {
    Bytes(regex::bytes::Regex),
    Mixed(regex::bytes::Regex),
    Text(regex::Regex),
    Fancy(fancy_regex::Regex, bool),
}

/// Is `p` strictly inside a well-formed sequence?
fn inside(s: &[u8], p: usize) -> bool {
    (p.saturating_sub(3)..p).any(|q| {
        (p - q + 1..=4).any(|n| {
            let c = s.get(q..q + n).and_then(|c| std::str::from_utf8(c).ok());
            c.is_some_and(|c| c.chars().count() == 1)
        })
    })
}

/// The first match at or after `pos` under the rule of mode `m`; `given`:
/// `pos` is the caller's own, where an empty match always counts.
fn mixed(r: &regex::bytes::Regex, s: &[u8], pos: usize, given: bool) -> Option<Groups> {
    let mut p = pos;
    while p <= s.len() {
        let c = r.captures_at(s, p)?;
        let m = c.get(0).unwrap();
        if m.start() < m.end() || (given && m.start() == pos) || !inside(s, m.start()) {
            return Some((0..c.len()).map(|i| c.get(i).map(|m| (m.start(), m.end()))).collect());
        }
        p = m.start() + 1;
    }
    None
}

impl Rx {
    fn new(engine: &str, mode: &str, pat: &str, plain: bool) -> Result<Rx, String> {
        let text = mode == "u";
        if engine != "f" {
            let r = if text {
                regex::Regex::new(pat).map(Rx::Text)
            } else if mode == "m" {
                regex::bytes::Regex::new(pat).map(Rx::Mixed)
            } else {
                regex::bytes::RegexBuilder::new(pat).unicode(false).build().map(Rx::Bytes)
            };
            match r {
                Ok(r) => return Ok(r),
                Err(e) if engine == "r" => return Err(e.to_string()),
                Err(_) => (),
            }
        }
        let mut b = fancy_regex::RegexBuilder::new(pat);
        b.backtrack_limit(3_000_000);
        if !text {
            b.bytes_mode(fancy_regex::BytesMode::Ascii);
        }
        if plain {
            b.optimize(false).seek(false);
        }
        b.build().map(|r| Rx::Fancy(r, text)).map_err(|e| e.to_string())
    }

    /// The first match at or after `pos`; what is before `pos` stays context.
    fn at(&self, s: &[u8], pos: usize) -> Result<Option<Groups>, String> {
        macro_rules! g {
            ($c:expr) => {
                $c.map(|c| (0..c.len()).map(|i| c.get(i).map(|m| (m.start(), m.end()))).collect())
            };
        }
        Ok(match self {
            Rx::Bytes(r) => g!(r.captures_at(s, pos)),
            Rx::Mixed(r) => mixed(r, s, pos, true),
            Rx::Text(r) => g!(r.captures_at(std::str::from_utf8(s).unwrap(), pos)),
            Rx::Fancy(r, true) => {
                g!(r.captures_from_pos(std::str::from_utf8(s).unwrap(), pos).map_err(|e| e.to_string())?)
            }
            Rx::Fancy(r, false) => g!(r.captures_from_pos(s, pos).map_err(|e| e.to_string())?),
        })
    }

    fn all(&self, s: &[u8]) -> Result<Vec<Groups>, String> {
        macro_rules! g {
            ($c:expr) => {
                (0..$c.len()).map(|i| $c.get(i).map(|m| (m.start(), m.end()))).collect()
            };
        }
        let mut out = Vec::new();
        match self {
            Rx::Bytes(r) => out.extend(r.captures_iter(s).map(|c| g!(c))),
            Rx::Mixed(r) => {
                // `captures_iter`, with its rule for an empty match right
                // behind the last one.
                let (mut pos, mut behind) = (0, None);
                while let Some(g) = if pos <= s.len() { mixed(r, s, pos, pos == 0) } else { None } {
                    let (a, b) = g[0].unwrap();
                    pos = if a == b { b + 1 } else { b };
                    if a < b || behind != Some(b) {
                        out.push(g);
                    }
                    behind = Some(b);
                }
            }
            Rx::Text(r) => out.extend(r.captures_iter(std::str::from_utf8(s).unwrap()).map(|c| g!(c))),
            Rx::Fancy(r, true) => {
                for c in r.captures_iter(std::str::from_utf8(s).unwrap()) {
                    let c = c.map_err(|e| e.to_string())?;
                    out.push(g!(c));
                }
            }
            Rx::Fancy(r, false) => {
                for c in r.captures_iter(s) {
                    let c = c.map_err(|e| e.to_string())?;
                    out.push(g!(c));
                }
            }
        }
        Ok(out)
    }

    /// The string verbs. fancy-regex has them for text only.
    fn cut(&self, s: &[u8]) -> String {
        let parts;
        let (r, t) = match self {
            Rx::Bytes(r) => {
                parts = r.split(s).map(fnv).collect::<Vec<_>>();
                let t = template(r.captures_len());
                (r.replace_all(s, &b"<#>"[..]).to_vec(), r.replace_all(s, t.as_bytes()).to_vec())
            }
            Rx::Mixed(r) => {
                let t = template(r.captures_len());
                let (mut a, mut b, mut cuts, mut at) = (Vec::new(), Vec::new(), Vec::new(), 0);
                for g in self.all(s).unwrap() {
                    let (lo, hi) = g[0].unwrap();
                    cuts.push(fnv(&s[at..lo]));
                    a.extend_from_slice(&s[at..lo]);
                    b.extend_from_slice(&s[at..lo]);
                    a.extend_from_slice(b"<#>");
                    r.captures_at(s, lo).unwrap().expand(t.as_bytes(), &mut b);
                    at = hi;
                }
                cuts.push(fnv(&s[at..]));
                a.extend_from_slice(&s[at..]);
                b.extend_from_slice(&s[at..]);
                parts = cuts;
                (a, b)
            }
            Rx::Text(r) => {
                let s = std::str::from_utf8(s).unwrap();
                parts = r.split(s).map(|x| fnv(x.as_bytes())).collect();
                let t = template(r.captures_len());
                (r.replace_all(s, "<#>").as_bytes().to_vec(), r.replace_all(s, &t).as_bytes().to_vec())
            }
            Rx::Fancy(r, true) => {
                let s = std::str::from_utf8(s).unwrap();
                parts = r.split(s).map(|x| x.map_or("!".into(), |x| fnv(x.as_bytes()))).collect();
                let t = template(r.captures_len());
                (r.replace_all(s, "<#>").as_bytes().to_vec(), r.replace_all(s, &t).as_bytes().to_vec())
            }
            Rx::Fancy(_, false) => return String::new(),
        };
        let parts: Vec<String> = parts.iter().map(|p| format!("[{p}]")).collect();
        format!(" R{} T{} P{}", fnv(&r), fnv(&t), fold(&parts))
    }
}

fn items(all: &[Groups]) -> String {
    all.iter().map(|g| format!("[{}]", show(&Some(g.clone())))).collect()
}

fn unhex(s: &str) -> Vec<u8> {
    (0..s.len() / 2).map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).unwrap()).collect()
}

struct Pat {
    rx: Rx,
    full: Rx,
    plain: Option<(Rx, Rx)>,
    text: bool,
}

fn answer(p: &Pat, s: &[u8]) -> Result<String, String> {
    let whole = show(&p.full.at(s, 0)?);
    let mut out = format!("M{whole} Q");
    let mut at = vec![0, 1, s.len() / 2, s.len()];
    at.retain(|&i| i <= s.len());
    for i in at {
        // A position inside a character does not exist for text.
        if p.text && !std::str::from_utf8(s).unwrap().is_char_boundary(i) {
            out += "[?]";
        } else {
            out += &format!("[{}]", show(&p.rx.at(s, i)?));
        }
    }
    let all = items(&p.rx.all(s)?);
    out += &format!(" I{}{}", all, p.rx.cut(s));
    if let Some((q, full)) = &p.plain {
        let other = q.all(s).map_or("?".to_string(), |x| items(&x));
        if other != all {
            out += &format!(" U{other}");
        }
        let other = full.at(s, 0).map_or("?".to_string(), |x| show(&x));
        if other != whole {
            out += &format!(" V{other}");
        }
    }
    Ok(out)
}

fn main() {
    std::panic::set_hook(Box::new(|_| ()));
    let text = std::fs::read_to_string(std::env::args().nth(1).expect("request file")).unwrap();
    let mut out = std::io::BufWriter::new(std::io::stdout().lock());
    let mut cur: Option<Pat> = None;
    for line in text.lines() {
        let f: Vec<&str> = line.split(' ').collect();
        if f[0] == "P" {
            // Tells the caller which pattern a crash belongs to.
            writeln!(out, "B {}", f[1]).unwrap();
            out.flush().unwrap();
            let (pat, full) = (unhex(f[4]), unhex(f[5]));
            let (pat, full) = (String::from_utf8(pat).unwrap(), String::from_utf8(full).unwrap());
            let (mode, is_text) = (f[3], f[3] == "u");
            let built = Rx::new(f[2], mode, &pat, false).and_then(|rx| {
                let engine = if matches!(rx, Rx::Fancy(..)) { "f" } else { "r" };
                let plain = match engine {
                    "f" => Some((Rx::new("f", mode, &pat, true)?, Rx::new("f", mode, &full, true)?)),
                    _ => None,
                };
                let full = Rx::new(engine, mode, &full, false)?;
                Ok(Pat { rx, full, plain, text: is_text })
            });
            match built {
                Ok(p) => {
                    writeln!(out, "P {} {}", f[1], if matches!(p.rx, Rx::Fancy(..)) { "f" } else { "r" }).unwrap();
                    cur = Some(p);
                }
                Err(e) => {
                    let e = e.lines().last().unwrap_or("").to_string();
                    writeln!(out, "P {} E {}", f[1], e).unwrap();
                    cur = None;
                }
            }
        } else if let Some(p) = &cur {
            let s = unhex(f.get(3).unwrap_or(&""));
            let r = catch_unwind(AssertUnwindSafe(|| answer(p, &s)));
            let r = r.unwrap_or_else(|_| Err("panic".to_string()));
            let r = r.unwrap_or_else(|e| format!("X{}", e.replace(' ', "_")));
            writeln!(out, "I {} {} {}", f[1], f[2], r).unwrap();
        }
    }
}
