//! `ezi_gex`, a Zig engine (../../vm/zig), from the shared library that
//! build_rust_vm.py makes; ARENA_EZI is its path (run.py sets it). The timed
//! loop is on the Zig side.
use super::*;
use std::ffi::{c_char, c_int, c_void, CStr, CString};

extern "C" {
    fn dlopen(path: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(lib: *mut c_void, name: *const c_char) -> *mut c_void;
}

type Open = unsafe extern "C" fn(*const u8, usize, bool, *mut u8, usize) -> *mut c_void;
type Nullable = unsafe extern "C" fn(*mut c_void, *const u8, usize) -> bool;
type Loop = unsafe extern "C" fn(*mut c_void, c_int, *const u8, usize, u64) -> i64;

pub fn run(c: &Case, hay: &[u8], b: &Bench) -> Out {
    let verb = match c.verb.as_str() {
        "is_match" | "fullmatch" => 0,
        "search" => 1,
        "captures" => 2,
        "count" => 3,
        "spans" => 4,
        "count_captures" => 5,
        "replace" => 6,
        "split" => 7,
        _ => return Err("no pattern sets".into()),
    };
    let path = CString::new(std::env::var("ARENA_EZI").map_err(|_| "ARENA_EZI is not set")?).unwrap();
    let (open, nullable, run): (Open, Nullable, Loop) = unsafe {
        let lib = dlopen(path.as_ptr(), 2);
        if lib.is_null() {
            return Err("ARENA_EZI does not load".into());
        }
        let sym = |n: &CStr| dlsym(lib, n.as_ptr());
        use std::mem::transmute as t;
        (t(sym(c"arena_open")), t(sym(c"arena_nullable")), t(sym(c"arena_loop")))
    };
    let p = if c.verb == "fullmatch" { full(&c.pattern) } else { c.pattern.clone() };
    let mut err = [0u8; 200];
    let h = unsafe { open(p.as_ptr(), p.len(), c.unicode, err.as_mut_ptr(), err.len()) };
    if h.is_null() {
        return Err(CStr::from_bytes_until_nul(&err).unwrap().to_string_lossy().into());
    }
    if verb >= 3 && unsafe { nullable(h, hay.as_ptr(), hay.len()) } && verb >= 6 {
        return Err("its replace and split keep the empty match right behind a match".into());
    }
    b.go_loop(hay, |h_, n| unsafe { run(h, verb, h_.as_ptr(), h_.len(), n) })
}
