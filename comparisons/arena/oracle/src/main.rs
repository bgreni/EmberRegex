//! oracle ENGINE ROOT < cases.jsonl : the answer of every case, by an engine
//! that is not EmberRegex. ENGINE is `rust` (regex 1.13, fancy-regex for what
//! it rejects) or `pcre2`. One `case<TAB>answer` line per case, or
//! `case<TAB>error: ...`. See README.md for the verbs.

use regex_automata::{hybrid, nfa::thompson, util::syntax, Input, MatchKind};
use serde_json::Value;
use std::collections::HashMap;
use std::io::BufRead;
use std::rc::Rc;

type Slots = Vec<Option<(usize, usize)>>;

/// Everything the single-pattern verbs need: every match with its groups.
trait Engine {
    /// The first match at or after `at`.
    fn find(&self, hay: &[u8], at: usize) -> Result<Option<Slots>, String>;
    fn full(&self, hay: &[u8]) -> Result<bool, String>;
    /// All matches as (start, end, groups that took part, 0 included).
    fn all(&self, hay: &[u8], groups: bool) -> Result<Vec<(usize, usize, usize)>, String>;
}

fn taken(s: &Slots) -> usize {
    s.iter().filter(|x| x.is_some()).count()
}

struct Rust {
    re: regex::bytes::Regex,
    full: regex::bytes::Regex,
}

impl Engine for Rust {
    fn find(&self, hay: &[u8], at: usize) -> Result<Option<Slots>, String> {
        Ok(self.re.captures_at(hay, at).map(|c| {
            c.iter().map(|g| g.map(|m| (m.start(), m.end()))).collect()
        }))
    }
    fn full(&self, hay: &[u8]) -> Result<bool, String> {
        Ok(self.full.is_match(hay))
    }
    fn all(&self, hay: &[u8], groups: bool) -> Result<Vec<(usize, usize, usize)>, String> {
        if !groups {
            return Ok(self.re.find_iter(hay).map(|m| (m.start(), m.end(), 1)).collect());
        }
        Ok(self
            .re
            .captures_iter(hay)
            .map(|c| {
                let m = c.get(0).unwrap();
                (m.start(), m.end(), c.iter().filter(|g| g.is_some()).count())
            })
            .collect())
    }
}

struct Fancy {
    re: fancy_regex::Regex,
    full: fancy_regex::Regex,
}

impl Engine for Fancy {
    fn find(&self, hay: &[u8], at: usize) -> Result<Option<Slots>, String> {
        assert!(hay.is_ascii());
        let s = std::str::from_utf8(hay).map_err(|e| e.to_string())?;
        let c = self.re.captures_from_pos(s, at).map_err(|e| e.to_string())?;
        Ok(c.map(|c| c.iter().map(|g| g.map(|m| (m.start(), m.end()))).collect()))
    }
    fn full(&self, hay: &[u8]) -> Result<bool, String> {
        let s = std::str::from_utf8(hay).map_err(|e| e.to_string())?;
        self.full.is_match(s).map_err(|e| e.to_string())
    }
    fn all(&self, hay: &[u8], _groups: bool) -> Result<Vec<(usize, usize, usize)>, String> {
        by_hand(self, hay, false)
    }
}

/// Rust's iteration rule on top of `find`: an empty match where the last
/// match ended is dropped, and the search goes on one character further.
fn by_hand(e: &dyn Engine, hay: &[u8], unicode: bool) -> Result<Vec<(usize, usize, usize)>, String> {
    let mut out = Vec::new();
    let (mut at, mut last) = (0, usize::MAX);
    while at <= hay.len() {
        let Some(s) = e.find(hay, at)? else { break };
        let (b, z) = s[0].unwrap();
        if b == z && z == last {
            at += 1;
            while unicode && at < hay.len() && hay[at] & 0xC0 == 0x80 {
                at += 1;
            }
            continue;
        }
        out.push((b, z, taken(&s)));
        at = z;
        last = z;
    }
    Ok(out)
}

const DOLLAR_ENDONLY: u32 = 0x10;
const UCP: u32 = 0x0002_0000;
const UTF: u32 = 0x0008_0000;
const ANCHORED: u32 = 0x8000_0000;
const ENDANCHORED: u32 = 0x2000_0000;
const NO_UTF_CHECK: u32 = 0x4000_0000;
const NO_START_OPTIMIZE: u32 = 0x0001_0000;
// `a+` at the end of a pattern would become `a++` and report one end only.
const NO_AUTO_POSSESS: u32 = 0x0000_4000;

struct Pcre {
    code: *mut pcre2_sys::pcre2_code_8,
    md: *mut pcre2_sys::pcre2_match_data_8,
    mc: *mut pcre2_sys::pcre2_match_context_8,
    unicode: bool,
}

extern "C" {
    fn pcre2_dfa_match_8(
        code: *const pcre2_sys::pcre2_code_8,
        subject: *const u8,
        length: usize,
        start: usize,
        options: u32,
        md: *mut pcre2_sys::pcre2_match_data_8,
        mc: *mut pcre2_sys::pcre2_match_context_8,
        workspace: *mut i32,
        wscount: usize,
    ) -> i32;
}

impl Pcre {
    fn new(p: &str, unicode: bool, jit: bool) -> Result<Pcre, String> {
        let mut opt = DOLLAR_ENDONLY;
        if unicode {
            opt |= UTF | UCP;
        }
        if !jit {
            opt |= NO_START_OPTIMIZE | NO_AUTO_POSSESS;
        }
        let (mut err, mut off) = (0i32, 0usize);
        unsafe {
            let code = pcre2_sys::pcre2_compile_8(
                p.as_ptr(),
                p.len(),
                opt,
                &mut err,
                &mut off,
                std::ptr::null_mut(),
            );
            if code.is_null() {
                return Err(format!("pcre2 error {err} at {off}"));
            }
            if jit {
                pcre2_sys::pcre2_jit_compile_8(code, 1);
            }
            let mc = pcre2_sys::pcre2_match_context_create_8(std::ptr::null_mut());
            pcre2_sys::pcre2_set_match_limit_8(mc, 1 << 30);
            let stack = pcre2_sys::pcre2_jit_stack_create_8(32 << 10, 64 << 20, std::ptr::null_mut());
            pcre2_sys::pcre2_jit_stack_assign_8(mc, None, stack.cast());
            let md = if jit {
                pcre2_sys::pcre2_match_data_create_from_pattern_8(code, std::ptr::null_mut())
            } else {
                pcre2_sys::pcre2_match_data_create_8(4096, std::ptr::null_mut())
            };
            Ok(Pcre { code, md, mc, unicode })
        }
    }

    fn run(&self, hay: &[u8], at: usize, opt: u32) -> Result<Option<Slots>, String> {
        unsafe {
            let rc = pcre2_sys::pcre2_match_8(
                self.code, hay.as_ptr(), hay.len(), at, opt | NO_UTF_CHECK, self.md, self.mc,
            );
            if rc == -1 {
                return Ok(None);
            }
            if rc < 0 {
                return Err(format!("pcre2 match error {rc}"));
            }
            let ov = pcre2_sys::pcre2_get_ovector_pointer_8(self.md);
            let n = pcre2_sys::pcre2_get_ovector_count_8(self.md) as usize;
            let mut out = Vec::with_capacity(n);
            for i in 0..n {
                let (b, z) = (*ov.add(2 * i), *ov.add(2 * i + 1));
                out.push(if i >= rc as usize || b == usize::MAX { None } else { Some((b, z)) });
            }
            Ok(Some(out))
        }
    }

    /// Every position where some match of the pattern ends.
    fn ends(&self, hay: &[u8], ws: &mut [i32]) -> Result<usize, String> {
        let mut seen = vec![false; hay.len() + 1];
        for at in 0..=hay.len() {
            unsafe {
                let rc = pcre2_dfa_match_8(
                    self.code, hay.as_ptr(), hay.len(), at, ANCHORED | NO_UTF_CHECK, self.md,
                    self.mc, ws.as_mut_ptr(), ws.len(),
                );
                if rc == -1 {
                    continue;
                }
                if rc <= 0 {
                    return Err(format!("pcre2_dfa_match error {rc}"));
                }
                let ov = pcre2_sys::pcre2_get_ovector_pointer_8(self.md);
                for i in 0..rc as usize {
                    seen[*ov.add(2 * i + 1)] = true;
                }
            }
        }
        Ok(seen.iter().filter(|x| **x).count())
    }
}

impl Engine for Pcre {
    fn find(&self, hay: &[u8], at: usize) -> Result<Option<Slots>, String> {
        self.run(hay, at, 0)
    }
    fn full(&self, hay: &[u8]) -> Result<bool, String> {
        Ok(self.run(hay, 0, ANCHORED | ENDANCHORED)?.is_some())
    }
    fn all(&self, hay: &[u8], _groups: bool) -> Result<Vec<(usize, usize, usize)>, String> {
        by_hand(self, hay, self.unicode)
    }
}

fn compile(engine: &str, p: &str, unicode: bool) -> Result<Rc<dyn Engine>, String> {
    if engine == "pcre2" {
        return Ok(Rc::new(Pcre::new(p, unicode, true)?));
    }
    let full = format!("\\A(?:{p})\\z");
    let rust = |p: &str| {
        regex::bytes::RegexBuilder::new(p)
            .unicode(unicode)
            .size_limit(1 << 30)
            .dfa_size_limit(1 << 28)
            .build()
    };
    match rust(p) {
        Ok(re) => Ok(Rc::new(Rust { re, full: rust(&full).map_err(|e| e.to_string())? })),
        Err(_) => {
            // It only takes text, and a pattern that could match a part of a
            // character is an error to it. The haystacks of the cases that end
            // up here are ASCII, where its Unicode mode answers the same.
            let fancy = |p: &str| {
                fancy_regex::RegexBuilder::new(p)
                    .unicode_mode(true)
                    .backtrack_limit(1 << 30)
                    .build()
            };
            match (fancy(p), fancy(&full)) {
                (Ok(re), Ok(full)) => Ok(Rc::new(Fancy { re, full })),
                (Err(e), _) | (_, Err(e)) => Err(e.to_string().replace('\n', " ")),
            }
        }
    }
}

fn set_answer(engine: &str, verb: &str, ps: &[String], unicode: bool, hay: &[u8]) -> Result<i64, String> {
    if engine == "pcre2" {
        let mut n = 0;
        let mut ws = vec![0i32; 1 << 16];
        for p in ps {
            if verb == "set_ids" {
                n += Pcre::new(p, unicode, true)?.find(hay, 0)?.is_some() as i64;
            } else {
                n += Pcre::new(p, unicode, false)?.ends(hay, &mut ws)? as i64;
            }
        }
        return Ok(n);
    }
    if verb == "set_ids" {
        let set = regex::bytes::RegexSetBuilder::new(ps)
            .unicode(unicode)
            .size_limit(1 << 30)
            .build()
            .map_err(|e| e.to_string())?;
        return Ok(set.matches(hay).iter().count() as i64);
    }
    let re = hybrid::dfa::DFA::builder()
        .configure(hybrid::dfa::Config::new().match_kind(MatchKind::All).cache_capacity(1 << 28))
        .syntax(syntax::Config::new().unicode(unicode).utf8(unicode))
        .thompson(thompson::Config::new().nfa_size_limit(Some(1 << 28)).utf8(unicode))
        .build_many(ps)
        .map_err(|e| e.to_string())?;
    let mut cache = re.create_cache();
    let mut state = hybrid::dfa::OverlappingState::start();
    let input = Input::new(hay);
    let mut n = 0;
    loop {
        re.try_search_overlapping_fwd(&mut cache, &input, &mut state).map_err(|e| e.to_string())?;
        if state.get_match().is_none() {
            return Ok(n);
        }
        n += 1;
    }
}

fn answer(re: &dyn Engine, verb: &str, hay: &[u8]) -> Result<i64, String> {
    Ok(match verb {
        "is_match" => re.find(hay, 0)?.is_some() as i64,
        "fullmatch" => re.full(hay)? as i64,
        "search" => match re.find(hay, 0)? {
            Some(s) => (s[0].unwrap().0 * 1000003 + s[0].unwrap().1) as i64,
            None => -1,
        },
        "captures" => match re.find(hay, 0)? {
            Some(s) => s[1..].iter().flatten().map(|g| ((g.0 + 1) * 31 + g.1) as i64).sum(),
            None => -1,
        },
        _ => {
            let all = re.all(hay, verb == "count_captures")?;
            let bytes: usize = all.iter().map(|m| m.1 - m.0).sum();
            match verb {
                "count" => all.len() as i64,
                "spans" => bytes as i64,
                "count_captures" => all.iter().map(|m| m.2 as i64).sum(),
                "replace" => (hay.len() - bytes + 2 * all.len()) as i64,
                "split" => all.len() as i64 + 1,
                _ => return Err(format!("no such verb: {verb}")),
            }
        }
    })
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let (engine, root) = (args[1].as_str(), &args[2]);
    let mut res: HashMap<(String, bool), Rc<dyn Engine>> = HashMap::new();
    for line in std::io::stdin().lock().lines() {
        let c: Value = serde_json::from_str(&line.unwrap()).unwrap();
        let verb = c["verb"].as_str().unwrap();
        let unicode = c["unicode"].as_bool().unwrap();
        let hay = std::fs::read(format!("{root}/{}", c["hay"].as_str().unwrap())).unwrap();
        let r = if let Some(ps) = c["patterns"].as_array() {
            let ps: Vec<String> = ps.iter().map(|p| p.as_str().unwrap().to_string()).collect();
            set_answer(engine, verb, &ps, unicode, &hay)
        } else {
            let p = c["patterns_for"][engine].as_str().or(c["pattern"].as_str()).unwrap().to_string();
            let key = (p, unicode);
            let re = match res.get(&key) {
                Some(re) => Ok(re.clone()),
                None => compile(engine, &key.0, unicode).map(|re| {
                    res.insert(key, re.clone());
                    re
                }),
            };
            re.and_then(|re| answer(&*re, verb, &hay))
        };
        match r {
            Ok(n) => println!("{}\t{n}", c["name"].as_str().unwrap()),
            Err(e) => println!("{}\terror: {e}", c["name"].as_str().unwrap()),
        }
    }
}
