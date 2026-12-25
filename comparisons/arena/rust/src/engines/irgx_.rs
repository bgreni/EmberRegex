//! `irgx` (irregex): a Zig engine linked from the archive in the crate; what
//! its own grammar cannot express runs on the PCRE2 it bundles.
use super::*;
use irgx::{Error, Regex, RegexBuilder, RegexSetBuilder};

pub fn run(c: &Case, hay: &[u8], b: &Bench) -> Out {
    utf8(hay)?;
    if c.verb == "set_ids" {
        let set = RegexSetBuilder::new(&c.patterns).unicode(c.unicode).build().map_err(|e| e.to_string())?;
        return b.go(hay, |h| set.matches(st(h)).iter().len() as i64);
    }
    if c.verb.starts_with("set_") {
        return Err("no set positions".into());
    }
    let p = if c.verb == "fullmatch" { full(&c.pattern) } else { c.pattern.clone() };
    let mk = |pcre: bool| -> Result<Regex, Error> { RegexBuilder::new(&p).unicode(c.unicode).pcre(pcre).build() };
    let re = match mk(false) {
        Err(Error::NeedsPcre { .. }) => mk(true),
        r => r,
    }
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
