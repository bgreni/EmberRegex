//! `aho-corasick`, for literal sets and literal alternations only. The crate
//! picks Teddy (packed) as its prefilter; for one pattern with at most a
//! hundred or so alternatives `packed::Searcher` is Teddy alone, and the
//! faster of the two is reported.
use super::*;
use aho_corasick::{packed, AhoCorasick, AhoCorasickKind, MatchKind};
use regex_syntax::hir::{Hir, HirKind};

fn lits(p: &str, u: bool) -> Result<Vec<Vec<u8>>, String> {
    let hir = regex_syntax::ParserBuilder::new()
        .unicode(u)
        .utf8(false)
        .build()
        .parse(p)
        .map_err(|e| e.to_string())?;
    // `extract` factors common prefixes back out; an exact, finite sequence is
    // the pattern's language in priority order.
    let seq = regex_syntax::hir::literal::Extractor::new()
        .limit_total(100_000)
        .limit_literal_len(1000)
        .limit_repeat(1000)
        .limit_class(300)
        .extract(&hir);
    if !plain(&hir) || !seq.is_exact() {
        return Err("not a set of literals".into());
    }
    let v = seq.literals().ok_or("not a set of literals")?;
    Ok(v.iter().map(|l| l.as_bytes().to_vec()).collect())
}

fn plain(h: &Hir) -> bool {
    match h.kind() {
        HirKind::Literal(_) | HirKind::Class(_) => true,
        HirKind::Concat(v) | HirKind::Alternation(v) => v.iter().all(plain),
        _ => false,
    }
}

pub fn run(c: &Case, hay: &[u8], b: &Bench) -> Out {
    if c.verb.starts_with("set_") {
        let (mut all, mut owner) = (vec![], vec![]);
        for (i, p) in c.patterns.iter().enumerate() {
            for l in lits(p, c.unicode)? {
                all.push(l);
                owner.push(i);
            }
        }
        let ids = c.verb == "set_ids";
        if !ids && owner.len() != c.patterns.len() {
            return Err("a pattern with several literals: ends could repeat".into());
        }
        let ac = AhoCorasick::builder()
            .match_kind(MatchKind::Standard)
            .kind(Some(AhoCorasickKind::DFA))
            .build(&all)
            .map_err(|e| e.to_string())?;
        if !ids {
            return b.go(hay, |h| ac.find_overlapping_iter(h).count() as i64);
        }
        let mut seen = vec![0u32; c.patterns.len()];
        let mut epoch = 0;
        return b.go(hay, |h| {
            epoch += 1;
            let mut n = 0;
            for m in ac.find_overlapping_iter(h) {
                let s = &mut seen[owner[m.pattern().as_usize()]];
                if *s != epoch {
                    *s = epoch;
                    n += 1;
                    if n as usize == c.patterns.len() {
                        break;
                    }
                }
            }
            n
        });
    }
    let v = lits(&c.pattern, c.unicode)?;
    let ac = AhoCorasick::builder()
        .match_kind(MatchKind::LeftmostFirst)
        .kind(Some(AhoCorasickKind::DFA))
        .build(&v)
        .map_err(|e| e.to_string())?;
    let a = verbs(c, hay, b, |h| ac.find(h), |h| ac.find_iter(h))?;
    if let Some(s) = packed::Config::new().builder().extend(&v).build() {
        let p = verbs(c, hay, b, |h| s.find(h), |h| s.find_iter(h))?;
        if p.1 == a.1 && p.0 < a.0 {
            return Ok(p);
        }
    }
    Ok(a)
}

fn verbs<'a, I: Iterator<Item = aho_corasick::Match>>(
    c: &Case,
    hay: &'a [u8],
    b: &Bench,
    find: impl Fn(&'a [u8]) -> Option<aho_corasick::Match>,
    iter: impl Fn(&'a [u8]) -> I,
) -> Out {
    // The laundered slice has the haystack's lifetime.
    let l = |h: &[u8]| unsafe { std::slice::from_raw_parts(h.as_ptr(), h.len()) };
    match c.verb.as_str() {
        "is_match" => b.go(hay, |h| find(l(h)).is_some() as i64),
        "search" => b.go(hay, |h| se(find(l(h)).map(|m| (m.start(), m.end())))),
        "count" => b.go(hay, |h| iter(l(h)).count() as i64),
        "spans" => b.go(hay, |h| iter(l(h)).map(|m| m.len() as i64).sum()),
        "replace" => b.go(hay, |h| replace_with(h, iter(l(h)).map(|m| (m.start(), m.end())))),
        "split" => b.go(hay, |h| split_with(h, iter(l(h)).map(|m| (m.start(), m.end())))),
        v => Err(format!("verb {v}")),
    }
}
