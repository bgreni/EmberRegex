use crate::{Bench, Case, Out};

mod ac;
mod dense;
mod ezi;
mod fancy;
mod ferroni_;
mod irgx_;
mod meta;
mod regexr_;
mod resharp_;
mod rust;

pub const NAMES: &[&str] = &[
    "rust", "rust-meta", "rust-meta-dfa", "rust-dense", "ac", "fancy", "resharp", "regexr", "ferroni", "irgx", "ezi",
];

/// The keys of `patterns_for` / `skip` that speak about an engine.
pub fn keys(engine: &str) -> &'static [&'static str] {
    match engine {
        "rust" => &["rust"],
        "rust-meta" => &["rust-meta", "rust"],
        "rust-meta-dfa" => &["rust-meta-dfa", "rust"],
        "rust-dense" => &["rust-dense", "rust"],
        "ac" => &["ac", "aho", "rust"],
        "fancy" => &["fancy"],
        "resharp" => &["resharp"],
        "regexr" => &["regexr"],
        "ferroni" => &["ferroni", "onig"],
        "irgx" => &["irgx"],
        "ezi" => &["ezi"],
        _ => &[],
    }
}

pub fn run(engine: &str, c: &Case, hay: &[u8], b: &Bench) -> Out {
    match engine {
        "rust" => rust::run(c, hay, b),
        "rust-meta" => meta::run(c, hay, b, false),
        "rust-meta-dfa" => meta::run(c, hay, b, true),
        "rust-dense" => dense::run(c, hay, b),
        "ac" => ac::run(c, hay, b),
        "fancy" => fancy::run(c, hay, b),
        "resharp" => resharp_::run(c, hay, b),
        "regexr" => regexr_::run(c, hay, b),
        "ferroni" => ferroni_::run(c, hay, b),
        "irgx" => irgx_::run(c, hay, b),
        "ezi" => ezi::run(c, hay, b),
        "null" => b.go(hay, |h| h.len() as i64), // the cost of the loop itself
        _ => Err("no such engine".into()),
    }
}

// ---- helpers shared by the engines ----------------------------------------

pub const REP: &[u8] = b"<>";

#[inline(always)]
pub fn se(m: Option<(usize, usize)>) -> i64 {
    match m {
        Some((s, e)) => s as i64 * 1000003 + e as i64,
        None => -1,
    }
}

#[inline(always)]
pub fn slot(s: usize, e: usize) -> i64 {
    (s as i64 + 1) * 31 + e as i64
}

/// `\A(?:p)\z`
pub fn full(p: &str) -> String {
    format!(r"\A(?:{p})\z")
}

pub fn utf8(h: &[u8]) -> Result<(), String> {
    std::str::from_utf8(h).map(|_| ()).map_err(|_| "haystack is not UTF-8".into())
}

/// Only after `utf8` accepted the same haystack.
#[inline(always)]
pub fn st(h: &[u8]) -> &str {
    unsafe { std::str::from_utf8_unchecked(h) }
}

/// Pieces between the matches, handed out as slices.
#[inline(always)]
pub fn split_with(h: &[u8], ms: impl Iterator<Item = (usize, usize)>) -> i64 {
    let (mut n, mut at) = (0, 0);
    for (s, e) in ms {
        std::hint::black_box(&h[at..s]);
        at = e;
        n += 1;
    }
    std::hint::black_box(&h[at..]);
    n + 1
}

#[inline(always)]
pub fn replace_with(h: &[u8], ms: impl Iterator<Item = (usize, usize)>) -> i64 {
    let mut out = Vec::with_capacity(h.len());
    let mut at = 0;
    for (s, e) in ms {
        out.extend_from_slice(&h[at..s]);
        out.extend_from_slice(REP);
        at = e;
    }
    out.extend_from_slice(&h[at..]);
    std::hint::black_box(&out).len() as i64
}

/// The arena's iteration drops an empty match right behind a match, and in
/// UTF-8 mode one between the bytes of a character. Engines that report those
/// are filtered, only for patterns that match empty (`on`).
#[inline(always)]
pub fn rust_iter<'h>(
    on: bool,
    unicode: bool,
    h: &'h [u8],
    ms: impl Iterator<Item = (usize, usize)> + 'h,
) -> impl Iterator<Item = (usize, usize)> + 'h {
    let mut last = usize::MAX;
    ms.filter(move |&(s, e)| {
        let keep = !on || s != e || (s != last && !(unicode && s < h.len() && h[s] & 0xC0 == 0x80));
        last = if keep { e } else { last };
        keep
    })
}

/// Walk a pattern: `f(rest, in_class)` may consume bytes and give their
/// replacement; everything else is copied. Escapes are handed over whole.
pub fn rewrite(p: &str, f: impl Fn(&str, bool) -> Option<(usize, String)>) -> String {
    let (mut out, mut i, mut depth) = (String::new(), 0, 0usize);
    let mut class_start = 0;
    while i < p.len() {
        let rest = &p[i..];
        if let Some((n, s)) = f(rest, depth > 0) {
            out.push_str(&s);
            i += n;
            continue;
        }
        let c = rest.chars().next().unwrap();
        let mut n = c.len_utf8();
        if c == '\\' {
            n += rest[1..].chars().next().map_or(0, |c| c.len_utf8());
        } else if c == '[' {
            depth += 1;
            class_start = i;
        } else if c == ']' && depth > 0 {
            // `[]a]` and `[^]a]`: a leading `]` is a member.
            let head = &p[class_start..i];
            if head != "[" && head != "[^" {
                depth -= 1;
            }
        }
        out.push_str(&rest[..n]);
        i += n;
    }
    out
}

/// ASCII `\w \d \s` spelled out, for engines whose classes are Unicode only.
pub fn ascii_classes(p: &str) -> String {
    rewrite(p, |r, inside| {
        let (a, neg) = match r.get(..2)? {
            r"\w" => ("0-9A-Za-z_", false),
            r"\W" => ("0-9A-Za-z_", true),
            r"\d" => ("0-9", false),
            r"\D" => ("0-9", true),
            r"\s" => (r"\t\n\x0b\x0c\r ", false),
            r"\S" => (r"\t\n\x0b\x0c\r ", true),
            _ => return None,
        };
        match (inside, neg) {
            (true, true) => None,
            (true, false) => Some((2, a.into())),
            (false, n) => Some((2, format!("[{}{a}]", if n { "^" } else { "" }))),
        }
    })
}
