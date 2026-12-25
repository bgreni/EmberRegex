//! RE# (`resharp`): leftmost-LONGEST. `is_match` and `find_all` are its two
//! verbs; there is no first-match search (`stream_first` returns the SHORTEST
//! match), so `search` is the first element of `find_all`.
use super::*;
use resharp::{Regex, RegexOptions, RegexSet, UnicodeMode};

fn opts(u: bool) -> RegexOptions {
    // Full = Unicode \w \d \s, `.` = a code point; Ascii = bytes. The authors'
    // own comparison with `regex` uses Full and multiline(false).
    RegexOptions::default()
        .unicode(if u { UnicodeMode::Full } else { UnicodeMode::Ascii })
        .multiline(false)
        .unbounded_size(true)
}

/// `_`, `&` and `~` are operators in RE#.
fn esc(p: &str) -> String {
    rewrite(p, |r, _| match r.as_bytes()[0] {
        b @ (b'_' | b'&' | b'~') => Some((1, format!("\\{}", b as char))),
        b'(' if r.starts_with("(?P<") => {
            let n = r.find('>')? + 1;
            Some((n, r[..n].replacen("(?P<", "(?<", 1)))
        }
        _ => None,
    })
}

pub fn run(c: &Case, hay: &[u8], b: &Bench) -> Out {
    let fix = |p: &str| if c.custom { p.to_string() } else { esc(p) };
    if c.verb == "set_ids" {
        let set = RegexSet::with_options(c.patterns.iter().map(|p| fix(p)), opts(c.unicode).regexset_enforce_disjoint(true))
            .map_err(|e| e.to_string())?;
        set.matched(hay).map_err(|e| e.to_string())?;
        return b.go(hay, |h| set.matched(h).unwrap().len() as i64);
    }
    if c.verb.starts_with("set_") {
        return Err("no overlapping set positions".into());
    }
    let p = fix(&c.pattern);
    let p = if c.verb == "fullmatch" { full(&p) } else { p };
    let caps = c.verb.contains("captures");
    let re = Regex::with_options(&p, opts(c.unicode).implicit_captures(caps)).map_err(|e| e.to_string())?;
    if caps {
        re.captures_all(hay).map_err(|e| e.to_string())?;
    } else if c.verb == "is_match" || c.verb == "fullmatch" {
        re.is_match(hay).map_err(|e| e.to_string())?;
    } else {
        re.find_all(hay).map_err(|e| e.to_string())?;
    }
    let all = |h: &[u8]| re.find_all(h).unwrap();
    // No filtering (and `Vec::len` as the count) unless it can match empty.
    let (nul, u) = (re.find_all(b"").is_ok_and(|v| !v.is_empty()), c.unicode);
    match c.verb.as_str() {
        "is_match" | "fullmatch" => b.go(hay, |h| re.is_match(h).unwrap() as i64),
        "search" => b.go(hay, |h| se(all(h).first().map(|m| (m.start, m.end)))),
        "captures" => b.go(hay, |h| match re.captures_all(h).unwrap().get(0) {
            None => -1,
            Some(c) => c.spans()[1..].iter().flatten().map(|&(s, e)| slot(s, e)).sum(),
        }),
        "count" => b.go(hay, |h| {
            let v = all(h);
            if !nul {
                return v.len() as i64;
            }
            rust_iter(true, u, h, v.iter().map(|m| (m.start, m.end))).count() as i64
        }),
        "spans" => b.go(hay, |h| all(h).iter().map(|m| (m.end - m.start) as i64).sum()),
        "count_captures" => b.go(hay, |h| {
            re.captures_all(h).unwrap().iter().map(|c| c.spans().iter().flatten().count() as i64).sum()
        }),
        "replace" => b.go(hay, |h| replace_with(h, rust_iter(nul, u, h, all(h).into_iter().map(|m| (m.start, m.end))))),
        "split" => b.go(hay, |h| split_with(h, rust_iter(nul, u, h, all(h).into_iter().map(|m| (m.start, m.end))))),
        v => Err(format!("verb {v}")),
    }
}
