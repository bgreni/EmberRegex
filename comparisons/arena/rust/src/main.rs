//! Arena runner for the Rust engines. See ../README or `--help`.
//!
//!   arena-rust cases.jsonl --engine NAME [--filter S] [--min-ms 200] [--reps 7]
//!
//! One TSV line per case: engine, case, ns/call, result, note.
//! Haystack paths are relative to the directory of cases.jsonl.
mod engines;

use std::arch::asm;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::PathBuf;
use std::time::Instant;

pub struct Case {
    pub name: String,
    pub verb: String,
    pub pattern: String,
    pub patterns: Vec<String>,
    pub unicode: bool,
    /// The pattern came from `patterns_for`: used as written, no rewriting.
    pub custom: bool,
}

/// A file at a 64-byte boundary with 64 zero bytes behind it, as in the C++
/// and Mojo runners: how many vector loads cross a cache line must not differ
/// between engines.
struct Hay {
    buf: Vec<u8>,
    at: usize,
    len: usize,
}

impl Hay {
    fn new(text: &[u8]) -> Hay {
        let mut buf = vec![0u8; text.len() + 128];
        let at = buf.as_ptr().align_offset(64);
        buf[at..at + text.len()].copy_from_slice(text);
        Hay { buf, at, len: text.len() }
    }
    fn get(&self) -> &[u8] {
        &self.buf[self.at..self.at + self.len]
    }
}

/// Hide a value from the optimizer in a register (no store, no reload).
#[inline(always)]
fn opaque_slice(h: &[u8]) -> &[u8] {
    let (mut p, mut n) = (h.as_ptr(), h.len());
    unsafe {
        asm!("/* {0} {1} */", inout(reg) p, inout(reg) n, options(nostack, preserves_flags));
        std::slice::from_raw_parts(p, n)
    }
}

/// Force `v` to be computed. Clobbers memory, so a call cannot be hoisted.
#[inline(always)]
fn consume(v: i64) {
    unsafe { asm!("/* {0} */", in(reg) v, options(nostack, preserves_flags)) }
}

pub struct Bench {
    min_ns: f64,
    reps: u32,
}

pub type Out = Result<(f64, i64), String>;

impl Bench {
    /// Time `f` on `hay`: warm up, calibrate the inner count so that one rep
    /// lasts min-ms/reps, report the minimum over the reps.
    pub fn go<F: FnMut(&[u8]) -> i64>(&self, hay: &[u8], mut f: F) -> Out {
        self.go_loop(hay, #[inline(never)] |h, n| {
            let mut r = 0;
            for _ in 0..n {
                r = f(opaque_slice(h));
                consume(r);
            }
            r
        })
    }

    /// `run(hay, n)` is the whole timed loop and returns the last result.
    pub fn go_loop<F: FnMut(&[u8], u64) -> i64>(&self, hay: &[u8], mut run: F) -> Out {
        let mut batch = |n: u64| {
            let t = Instant::now();
            let r = run(hay, n);
            (t.elapsed().as_nanos() as f64, r)
        };
        let (_, result) = batch(1);
        let per_rep = self.min_ns / self.reps as f64;
        let mut n = 1u64;
        let mut t = batch(1).0;
        while t < per_rep * 0.25 {
            let grow = if t < 1000.0 { 8.0 } else { (per_rep * 0.5 / t).clamp(2.0, 8.0) };
            n = (n as f64 * grow).ceil() as u64;
            t = batch(n).0;
        }
        n = ((n as f64) * per_rep / t).ceil().max(1.0) as u64;
        // A single call longer than 3 s is measured once more, not `reps` times.
        let reps = if t / n as f64 > 3e9 { 1 } else { self.reps };
        let mut best = f64::INFINITY;
        for _ in 0..reps {
            best = best.min(batch(n).0 / n as f64);
        }
        if batch(1).1 != result {
            return Err("nondeterministic result".into());
        }
        Ok((best, result))
    }
}

fn main() {
    let mut args = std::env::args().skip(1);
    let (mut path, mut engine, mut filter) = (None, String::from("rust"), String::new());
    let mut after = String::new();
    let (mut min_ms, mut reps) = (200.0f64, 7u32);
    while let Some(a) = args.next() {
        let mut val = || args.next().unwrap_or_else(|| panic!("{a} needs a value"));
        match a.as_str() {
            "--engine" => engine = val(),
            "--filter" => filter = val(),
            // Resume behind this case (run.py, after a timeout).
            "--after" => after = val(),
            "--min-ms" => min_ms = val().parse().unwrap(),
            "--reps" => reps = val().parse().unwrap(),
            "--list" => {
                println!("{}", engines::NAMES.join("\n"));
                return;
            }
            _ => path = Some(PathBuf::from(a)),
        }
    }
    let path = path.expect("usage: arena-rust cases.jsonl --engine NAME");
    if engine != "null" && !engines::NAMES.contains(&engine.as_str()) {
        eprintln!("unknown engine {engine}; one of {}", engines::NAMES.join(" "));
        std::process::exit(2);
    }
    let respell: serde_json::Value = serde_json::from_str(include_str!("../respell.json")).unwrap();
    let root = path.parent().unwrap().to_path_buf();
    let text = std::fs::read_to_string(&path).unwrap();
    let bench = Bench { min_ns: min_ms * 1e6, reps };
    std::panic::set_hook(Box::new(|_| {}));
    let keys = engines::keys(&engine);
    let mut waiting = !after.is_empty();
    let mut cache = (String::new(), Hay::new(b""));
    for line in text.lines().filter(|l| !l.trim().is_empty()) {
        let j: serde_json::Value = serde_json::from_str(line).unwrap();
        let s = |k: &str| j[k].as_str().unwrap_or("").to_string();
        let name = s("name");
        if !name.contains(&filter) {
            continue;
        }
        if waiting {
            waiting = name != after;
            continue;
        }
        // An entry for the exact engine name wins over one for its family.
        let look = |k: &str| keys.iter().find_map(|e| j[k].get(*e)).cloned();
        if let Some(why) = look("skip") {
            println!("{engine}\t{name}\t\t\tskip: {}", why.as_str().unwrap_or(""));
            continue;
        }
        let list = |v: &serde_json::Value| -> Vec<String> {
            v.as_array().map(|a| a.iter().map(|x| x.as_str().unwrap().into()).collect()).unwrap_or_default()
        };
        let mut c = Case {
            verb: s("verb"),
            pattern: s("pattern"),
            patterns: list(&j["patterns"]),
            unicode: j["unicode"].as_bool().unwrap_or(false),
            custom: false,
            name,
        };
        if let Some(p) = look("patterns_for") {
            c.custom = true;
            match p.as_str() {
                Some(p) => c.pattern = p.into(),
                None => c.patterns = list(&p),
            }
        }
        // Equal spellings for engines without some syntax (RE# has no lazy
        // quantifiers); an entry of the cases file goes first.
        if !c.custom {
            if let Some(p) = keys.iter().find_map(|e| respell[*e][&c.name].as_str()) {
                c.pattern = p.into();
                c.custom = true;
            }
        }
        let hp = s("hay");
        if cache.0 != hp {
            let text = std::fs::read(root.join(&hp)).unwrap_or_else(|e| panic!("{hp}: {e}"));
            cache = (hp.clone(), Hay::new(&text));
        }
        let hay = cache.1.get();
        let out = catch_unwind(AssertUnwindSafe(|| engines::run(&engine, &c, hay, &bench)))
            .unwrap_or_else(|e| {
                let m = e.downcast_ref::<String>().cloned().or(e.downcast_ref::<&str>().map(|s| s.to_string()));
                Err(format!("panic: {}", m.unwrap_or_default()))
            });
        match out {
            Ok((ns, r)) => {
                let note = match j["expect"].as_i64() {
                    Some(e) if e != r => format!("MISMATCH: expected {e}"),
                    _ => String::new(),
                };
                println!("{engine}\t{}\t{ns:.3}\t{r}\t{note}", c.name);
            }
            Err(e) => {
                let e: String = e.split_whitespace().collect::<Vec<_>>().join(" ").chars().take(200).collect();
                println!("{engine}\t{}\t\t\tunsupported: {e}", c.name);
            }
        }
    }
}
