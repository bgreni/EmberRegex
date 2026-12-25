//! `ferroni`: Oniguruma ported to Rust, with a DFA seek. Perl-NG syntax.
use super::*;
use ferroni::{AccelerationMode, Regex, Syntax};

pub fn run(c: &Case, hay: &[u8], b: &Bench) -> Out {
    if c.verb.starts_with("set_") {
        return Err("its RegSet reports the first match only".into());
    }
    utf8(hay)?;
    let mut p = c.pattern.clone();
    if !c.custom {
        let multi = c.pattern.contains("(?m") || c.pattern.contains("m)");
        p = rewrite(&p, |r, inside| {
            // `$` before a final newline; (?P<name>...) is Python's.
            if inside {
                None
            } else if r.starts_with('$') && !multi {
                Some((1, r"\z".into()))
            } else if r.starts_with('^') && !multi {
                Some((1, r"\A".into())) // `^` is always multi-line there
            } else if r.starts_with("(?P<") {
                Some((4, "(?<".into()))
            } else {
                None
            }
        });
        if !c.unicode && !hay.is_ascii() {
            p = ascii_classes(&p);
        }
    }
    if c.verb == "fullmatch" {
        p = full(&p);
    }
    let re = Regex::builder(&p)
        .syntax_mode(Syntax::PerlNg)
        .capture_group(true)
        .acceleration(AccelerationMode::Eager)
        .optimize_backtracking(true)
        .build()
        .map_err(|e| e.to_string())?;
    let nul = re.is_match("");
    match c.verb.as_str() {
        "is_match" | "fullmatch" => b.go(hay, |h| re.is_match(st(h)) as i64),
        "search" => b.go(hay, |h| se(re.find(st(h)).map(|m| (m.start(), m.end())))),
        "captures" => b.go(hay, |h| match re.captures(st(h)) {
            None => -1,
            Some(c) => (1..c.len()).filter_map(|i| c.get(i)).map(|m| slot(m.start(), m.end())).sum(),
        }),
        "count" => b.go(hay, |h| if nul {
            rust_iter(true, false, h, re.find_iter(st(h)).map(|m| (m.start(), m.end()))).count() as i64
        } else {
            re.find_iter(st(h)).count() as i64
        }),
        "spans" => b.go(hay, |h| re.find_iter(st(h)).map(|m| m.len() as i64).sum()),
        "count_captures" => b.go(hay, |h| {
            re.captures_iter(st(h)).map(|c| (0..c.len()).filter(|&i| c.get(i).is_some()).count() as i64).sum()
        }),
        "replace" => b.go(hay, |h| replace_with(h, rust_iter(nul, false, h, re.find_iter(st(h)).map(|m| (m.start(), m.end()))))),
        "split" => b.go(hay, |h| split_with(h, rust_iter(nul, false, h, re.find_iter(st(h)).map(|m| (m.start(), m.end()))))),
        v => Err(format!("verb {v}")),
    }
}
