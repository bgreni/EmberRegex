//! `fancy-regex`: str input in UTF-8 mode, `&[u8]` with BytesMode::Ascii else.
use super::*;
use fancy_regex::{BytesMode, Input, Regex, RegexBuilder};

pub fn run(c: &Case, hay: &[u8], b: &Bench) -> Out {
    if c.verb == "set_ids" && c.unicode {
        utf8(hay)?;
        let set = fancy_regex::RegexSet::new(&c.patterns).map_err(|e| e.to_string())?;
        return b.go(hay, |h| set.matches(st(h)).unwrap().iter().count() as i64);
    }
    if c.verb.starts_with("set_") {
        return Err("no byte-mode sets, no set positions".into());
    }
    let p = if c.verb == "fullmatch" { full(&c.pattern) } else { c.pattern.clone() };
    let mode = if c.unicode { BytesMode::Unicode } else { BytesMode::Ascii };
    let re = RegexBuilder::new(&p)
        .bytes_mode(mode)
        .unicode_mode(c.unicode)
        .backtrack_limit(usize::MAX)
        .delegate_size_limit(1 << 28)
        .build()
        .map_err(|e| e.to_string())?;
    if c.unicode {
        utf8(hay)?;
        verbs(c, hay, b, &re, st, |m| (m.start(), m.end()))
    } else {
        verbs(c, hay, b, &re, |h| h, |m| (m.start(), m.end()))
    }
}

fn verbs<S: Input + ?Sized + 'static>(
    c: &Case,
    hay: &[u8],
    b: &Bench,
    re: &Regex,
    v: impl Fn(&[u8]) -> &S,
    r: impl Fn(&S::Match<'_>) -> (usize, usize),
) -> Out {
    match c.verb.as_str() {
        "is_match" | "fullmatch" => b.go(hay, |h| re.is_match(v(h)).unwrap() as i64),
        "search" => b.go(hay, |h| se(re.find(v(h)).unwrap().map(|m| r(&m)))),
        "captures" => b.go(hay, |h| match re.captures(v(h)).unwrap() {
            None => -1,
            Some(c) => (1..c.len()).filter_map(|i| c.get(i)).map(|m| { let (s, e) = r(&m); slot(s, e) }).sum(),
        }),
        "count" => b.go(hay, |h| re.find_iter(v(h)).map(|m| { m.unwrap(); 1 }).sum()),
        "spans" => b.go(hay, |h| re.find_iter(v(h)).map(|m| { let (s, e) = r(&m.unwrap()); (e - s) as i64 }).sum()),
        "count_captures" => b.go(hay, |h| {
            re.captures_iter(v(h)).map(|c| c.unwrap().iter().flatten().count() as i64).sum()
        }),
        "replace" => b.go(hay, |h| replace_with(h, re.find_iter(v(h)).map(|m| r(&m.unwrap())))),
        "split" => b.go(hay, |h| split_with(h, re.find_iter(v(h)).map(|m| r(&m.unwrap())))),
        v => Err(format!("verb {v}")),
    }
}
