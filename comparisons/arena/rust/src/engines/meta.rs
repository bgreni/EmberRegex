//! `regex_automata::meta::Regex` with an explicit `Cache`: the documented way
//! to skip the thread-local pool of `regex`. `big` also lifts the size limits
//! below which the engine builds a full DFA or a one-pass DFA (config only).
use super::*;
use regex_automata::{
    meta::{Cache, Config, Regex},
    util::{iter::Searcher, syntax},
    Input, MatchKind, PatternSet,
};

fn conf(big: bool, utf8_empty: bool) -> Config {
    let c = Config::new().utf8_empty(utf8_empty).nfa_size_limit(Some(1 << 28));
    if !big {
        // What `regex` itself uses for the hybrid cache.
        return c.hybrid_cache_capacity(2 << 20);
    }
    c.dfa_size_limit(Some(64 << 20))
        .dfa_state_limit(Some(50_000))
        .onepass_size_limit(Some(64 << 20))
        .hybrid_cache_capacity(64 << 20)
}

fn syn(u: bool) -> syntax::Config {
    syntax::Config::new().unicode(u).utf8(false)
}

pub fn run(c: &Case, hay: &[u8], b: &Bench, big: bool) -> Out {
    if c.verb == "set_ids" {
        let re = Regex::builder()
            .configure(conf(big, false).match_kind(MatchKind::All))
            .syntax(syn(c.unicode))
            .build_many(&c.patterns)
            .map_err(|e| format!("{e:?}"))?;
        let mut cache = re.create_cache();
        let mut set = PatternSet::new(re.pattern_len());
        return b.go(hay, |h| {
            set.clear();
            re.which_overlapping_matches_with(&mut cache, &Input::new(h), &mut set);
            set.len() as i64
        });
    }
    if c.verb.starts_with("set_") {
        return Err("no overlapping positions in the meta engine (see rust-dense)".into());
    }
    let p = if c.verb == "fullmatch" { full(&c.pattern) } else { c.pattern.clone() };
    let re = Regex::builder()
        .configure(conf(big, c.unicode && std::str::from_utf8(hay).is_ok()))
        .syntax(syn(c.unicode))
        .build(&p)
        .map_err(|e| format!("{e:?}"))?;
    let cache = re.create_cache();
    verbs(c, hay, b, &re, cache)
}

fn verbs(c: &Case, hay: &[u8], b: &Bench, re: &Regex, mut cache: Cache) -> Out {
    macro_rules! each {
        ($h:expr, |$s:ident, $e:ident| $body:expr) => {{
            let mut it = Searcher::new(Input::new($h));
            while let Some(m) = it.advance(|i| Ok(re.search_with(&mut cache, i))) {
                let ($s, $e) = (m.start(), m.end());
                $body
            }
        }};
    }
    match c.verb.as_str() {
        "is_match" | "fullmatch" => {
            b.go(hay, |h| re.search_half_with(&mut cache, &Input::new(h).earliest(true)).is_some() as i64)
        }
        "search" => {
            b.go(hay, |h| se(re.search_with(&mut cache, &Input::new(h)).map(|m| (m.start(), m.end()))))
        }
        "captures" => {
            let mut caps = re.create_captures();
            b.go(hay, |h| {
                re.search_captures_with(&mut cache, &Input::new(h), &mut caps);
                if !caps.is_match() {
                    return -1;
                }
                (1..caps.group_len()).filter_map(|i| caps.get_group(i)).map(|s| slot(s.start, s.end)).sum()
            })
        }
        "count" => b.go(hay, |h| {
            let mut it = Searcher::new(Input::new(h));
            let mut n = 0;
            while it.advance_half(|i| Ok(re.search_half_with(&mut cache, i))).is_some() {
                n += 1;
            }
            n
        }),
        "spans" => b.go(hay, |h| {
            let mut n = 0i64;
            each!(h, |s, e| n += (e - s) as i64);
            n
        }),
        "count_captures" => {
            let mut caps = re.create_captures();
            b.go(hay, |h| {
                let mut it = Searcher::new(Input::new(h));
                let mut n = 0i64;
                while it
                    .advance(|i| {
                        re.search_captures_with(&mut cache, i, &mut caps);
                        Ok(caps.get_match())
                    })
                    .is_some()
                {
                    n += caps.iter().flatten().count() as i64;
                }
                n
            })
        }
        "replace" => b.go(hay, |h| {
            let mut out = Vec::with_capacity(h.len());
            let mut at = 0;
            each!(h, |s, e| {
                out.extend_from_slice(&h[at..s]);
                out.extend_from_slice(REP);
                at = e;
            });
            out.extend_from_slice(&h[at..]);
            std::hint::black_box(&out).len() as i64
        }),
        "split" => b.go(hay, |h| {
            let (mut n, mut at) = (1, 0);
            each!(h, |s, e| {
                std::hint::black_box(&h[at..s]);
                at = e;
                n += 1;
            });
            std::hint::black_box(&h[at..]);
            n
        }),
        v => Err(format!("verb {v}")),
    }
}
