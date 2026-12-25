//! `regex` as documented: `regex::bytes`, `CaptureLocations` for groups.
use super::*;
use regex::bytes::{NoExpand, Regex, RegexBuilder, RegexSetBuilder};

fn build(p: &str, u: bool) -> Result<Regex, String> {
    RegexBuilder::new(p).unicode(u).size_limit(1 << 28).build().map_err(|e| e.to_string())
}

pub fn run(c: &Case, hay: &[u8], b: &Bench) -> Out {
    if c.verb == "set_ids" {
        let set = RegexSetBuilder::new(&c.patterns)
            .unicode(c.unicode)
            .size_limit(1 << 28)
            .build()
            .map_err(|e| e.to_string())?;
        return b.go(hay, |h| set.matches(h).iter().count() as i64);
    }
    if c.verb.starts_with("set_") {
        return Err("RegexSet does not report positions (see rust-dense, ac)".into());
    }
    if c.verb == "fullmatch" {
        let re = build(&full(&c.pattern), c.unicode)?;
        return b.go(hay, |h| re.is_match(h) as i64);
    }
    let re = build(&c.pattern, c.unicode)?;
    // regex::bytes may match empty between the bytes of one character, which a
    // UTF-8 case does not want: such a case uses the &str API (regex::Regex).
    if c.unicode && re.is_match(b"") && !hay.is_ascii() {
        return run_str(c, hay, b);
    }
    match c.verb.as_str() {
        "is_match" => b.go(hay, |h| re.is_match(h) as i64),
        "search" => b.go(hay, |h| se(re.find(h).map(|m| (m.start(), m.end())))),
        "captures" => {
            let mut l = re.capture_locations();
            b.go(hay, |h| match re.captures_read(&mut l, h) {
                None => -1,
                Some(_) => (1..l.len()).filter_map(|i| l.get(i)).map(|(s, e)| slot(s, e)).sum(),
            })
        }
        "count" => b.go(hay, |h| re.find_iter(h).count() as i64),
        "spans" => b.go(hay, |h| re.find_iter(h).map(|m| m.len() as i64).sum()),
        "count_captures" => {
            let mut l = re.capture_locations();
            b.go(hay, |h| {
                let (mut at, mut last, mut n) = (0, usize::MAX, 0i64);
                while at <= h.len() {
                    let Some(m) = re.captures_read_at(&mut l, h, at) else { break };
                    if m.start() == m.end() && m.end() == last {
                        at += 1;
                        continue;
                    }
                    n += (0..l.len()).filter(|&i| l.get(i).is_some()).count() as i64;
                    last = m.end();
                    at = last;
                }
                n
            })
        }
        "replace" => b.go(hay, |h| std::hint::black_box(re.replace_all(h, NoExpand(REP)).into_owned()).len() as i64),
        "split" => b.go(hay, |h| re.split(h).inspect(|p| { std::hint::black_box(p); }).count() as i64),
        v => Err(format!("verb {v}")),
    }
}

fn run_str(c: &Case, hay: &[u8], b: &Bench) -> Out {
    utf8(hay)?;
    let re = regex::RegexBuilder::new(&c.pattern).size_limit(1 << 28).build().map_err(|e| e.to_string())?;
    match c.verb.as_str() {
        "is_match" => b.go(hay, |h| re.is_match(st(h)) as i64),
        "search" => b.go(hay, |h| se(re.find(st(h)).map(|m| (m.start(), m.end())))),
        "captures" => {
            let mut l = re.capture_locations();
            b.go(hay, |h| match re.captures_read(&mut l, st(h)) {
                None => -1,
                Some(_) => (1..l.len()).filter_map(|i| l.get(i)).map(|(s, e)| slot(s, e)).sum(),
            })
        }
        "count" => b.go(hay, |h| re.find_iter(st(h)).count() as i64),
        "spans" => b.go(hay, |h| re.find_iter(st(h)).map(|m| m.len() as i64).sum()),
        "count_captures" => b.go(hay, |h| {
            re.captures_iter(st(h)).map(|c| c.iter().flatten().count() as i64).sum()
        }),
        "replace" => b.go(hay, |h| std::hint::black_box(re.replace_all(st(h), regex::NoExpand("<>")).into_owned()).len() as i64),
        "split" => b.go(hay, |h| re.split(st(h)).inspect(|p| { std::hint::black_box(p); }).count() as i64),
        v => Err(format!("verb {v}")),
    }
}
