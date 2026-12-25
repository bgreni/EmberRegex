//! `regexr` with its x86-64 JIT and SIMD. `&str` only.
use super::*;
use regexr::RegexBuilder;

pub fn run(c: &Case, hay: &[u8], b: &Bench) -> Out {
    if c.verb.starts_with("set_") {
        return Err("no pattern sets".into());
    }
    utf8(hay)?;
    let mut p = c.pattern.clone();
    if !c.custom && !c.unicode && !hay.is_ascii() {
        p = ascii_classes(&p);
    }
    if c.verb == "fullmatch" {
        p = full(&p);
    }
    if !c.custom && c.unicode {
        p.insert_str(0, "(?u)"); // \w \d \b are ASCII without it
    }
    let re = RegexBuilder::new(&p)
        .jit(true)
        .optimize_prefixes(true)
        .backtrack_limit(u64::MAX)
        .build()
        .map_err(|e| e.to_string())?;
    match c.verb.as_str() {
        "is_match" | "fullmatch" => b.go(hay, |h| re.is_match(st(h)) as i64),
        "search" => b.go(hay, |h| se(re.find(st(h)).map(|m| (m.start(), m.end())))),
        "captures" => b.go(hay, |h| match re.captures(st(h)) {
            None => -1,
            Some(c) => (1..c.len()).filter_map(|i| c.get(i)).map(|m| slot(m.start(), m.end())).sum(),
        }),
        "count" => b.go(hay, |h| re.find_iter(st(h)).count() as i64),
        "spans" => b.go(hay, |h| re.find_iter(st(h)).map(|m| m.len() as i64).sum()),
        "count_captures" => b.go(hay, |h| {
            re.captures_iter(st(h)).map(|c| (0..c.len()).filter(|&i| c.get(i).is_some()).count() as i64).sum()
        }),
        "replace" => b.go(hay, |h| replace_with(h, re.find_iter(st(h)).map(|m| (m.start(), m.end())))),
        "split" => b.go(hay, |h| split_with(h, re.find_iter(st(h)).map(|m| (m.start(), m.end())))),
        v => Err(format!("verb {v}")),
    }
}
