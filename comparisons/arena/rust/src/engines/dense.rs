//! `regex_automata::dfa`: the fully compiled forward + reverse DFA pair, with
//! the prefilter the crate derives from the pattern. No captures.
use super::*;
use regex_automata::{
    dfa::{dense, regex::Regex, Automaton, OverlappingState, StartKind},
    nfa::thompson,
    util::{iter::Searcher, prefilter::Prefilter, syntax},
    Input, MatchKind,
};

const LIMIT: usize = 512 << 20;

fn syn(u: bool) -> syntax::Config {
    syntax::Config::new().unicode(u).utf8(false)
}

pub fn run(c: &Case, hay: &[u8], b: &Bench) -> Out {
    let nfa = thompson::Config::new().nfa_size_limit(Some(1 << 28));
    if c.verb.starts_with("set_") {
        let dfa = dense::Builder::new()
            .configure(
                dense::Config::new()
                    .match_kind(MatchKind::All)
                    .start_kind(StartKind::Unanchored)
                    .unicode_word_boundary(true)
                    .dfa_size_limit(Some(LIMIT))
                    .determinize_size_limit(Some(LIMIT)),
            )
            .syntax(syn(c.unicode))
            .thompson(nfa)
            .build_many(&c.patterns)
            .map_err(|e| e.to_string())?;
        let mut st = OverlappingState::start();
        dfa.try_search_overlapping_fwd(&Input::new(hay), &mut st).map_err(|e| e.to_string())?;
        if c.verb == "set_count" {
            return b.go(hay, |h| {
                let (mut st, input, mut n) = (OverlappingState::start(), Input::new(h), 0i64);
                while { dfa.try_search_overlapping_fwd(&input, &mut st).unwrap(); st.get_match().is_some() } {
                    n += 1;
                }
                n
            });
        }
        let mut seen = regex_automata::PatternSet::new(c.patterns.len());
        return b.go(hay, |h| {
            seen.clear();
            dfa.try_which_overlapping_matches(&Input::new(h), &mut seen).unwrap();
            seen.len() as i64
        });
    }
    if c.verb.contains("captures") {
        return Err("a dense DFA has no captures".into());
    }
    let p = if c.verb == "fullmatch" { full(&c.pattern) } else { c.pattern.clone() };
    let hir = regex_syntax::ParserBuilder::new()
        .unicode(c.unicode)
        .utf8(false)
        .build()
        .parse(&p)
        .map_err(|e| e.to_string())?;
    let pre = Prefilter::from_hir_prefix(MatchKind::LeftmostFirst, &hir).filter(|p| p.is_fast());
    let mk = |min: bool| {
        Regex::builder()
            .syntax(syn(c.unicode))
            .thompson(nfa.clone().utf8(c.unicode && std::str::from_utf8(hay).is_ok()))
            .dense(
                dense::Config::new()
                    .minimize(min)
                    .unicode_word_boundary(true)
                    .specialize_start_states(pre.is_some())
                    .prefilter(pre.clone())
                    .dfa_size_limit(Some(LIMIT))
                    .determinize_size_limit(Some(LIMIT)),
            )
            .build(&p)
            .map_err(|e| e.to_string())
    };
    let mut re = mk(false)?;
    if re.forward().memory_usage() + re.reverse().memory_usage() < 256 << 10 {
        re = mk(true)?;
    }
    let mut it = Searcher::new(Input::new(hay));
    while it.try_advance(|i| re.try_search(i)).map_err(|e| e.to_string())?.is_some() {}
    let find = |h: &[u8]| re.find(h).map(|m| (m.start(), m.end()));
    match c.verb.as_str() {
        "is_match" | "fullmatch" => {
            let d = re.forward();
            b.go(hay, |h| d.try_search_fwd(&Input::new(h).earliest(true)).unwrap().is_some() as i64)
        }
        "search" => b.go(hay, |h| se(find(h))),
        "count" => {
            let d = re.forward();
            b.go(hay, |h| {
                let mut it = Searcher::new(Input::new(h));
                let mut n = 0;
                while it.advance_half(|i| d.try_search_fwd(i)).is_some() {
                    n += 1;
                }
                n
            })
        }
        "spans" => b.go(hay, |h| re.find_iter(h).map(|m| m.len() as i64).sum()),
        "replace" => b.go(hay, |h| replace_with(h, re.find_iter(h).map(|m| (m.start(), m.end())))),
        "split" => b.go(hay, |h| split_with(h, re.find_iter(h).map(|m| (m.start(), m.end())))),
        v => Err(format!("verb {v}")),
    }
}
