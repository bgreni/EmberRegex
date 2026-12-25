#!/usr/bin/env python3
"""Fetch (pinned) and build the C/C++ engines of the arena, then the runners.

    python3 comparisons/arena/cpp/build_cpp.py                 # everything
    python3 comparisons/arena/cpp/build_cpp.py fetch pcre2     # named steps
    python3 comparisons/arena/cpp/build_cpp.py runners         # only the runners
    python3 comparisons/arena/cpp/build_cpp.py ctre [cases.jsonl]

`smoke_cases.py DIR` writes a small cases file with every verb. A first full
build takes about two hours at one job: Vectorscan 15 minutes, CTRE the rest
(300 s for each case that does not compile, ARENA_CTRE_COMPILE_S).

Sources go to ../vendor/<name>, build trees and binaries to ../build/cpp.
Nothing here is ever committed. One compiler process at a time (JOBS=1; set
ARENA_JOBS to use more), and every command runs under `nice -n 19`.
Needs clang 18, gcc 13, cmake, ninja, git; ragel comes from conda-forge
through pixi if it is not installed.
"""
import hashlib
import json
import os
import re
import resource
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARENA = HERE.parent
VENDOR = ARENA / "vendor"
BUILD = ARENA / "build" / "cpp"
PREFIX = BUILD / "prefix"
JOBS = os.environ.get("ARENA_JOBS", "1")
ARCH = os.environ.get("ARENA_ARCH", "-march=native")

# name -> (GitHub repo, tag, commit the tag must resolve to)
SOURCES = {
    "pcre2": ("PCRE2Project/pcre2", "pcre2-10.50", "0553d50c83f3862d5100518110f83ff7f7fe3e49"),
    "abseil": ("abseil/abseil-cpp", "20260817.0", "2065f4ded0558c6f89fee67c8e5228feb4eb960e"),
    "re2": ("google/re2", "2026-12-08", "bacc11854a14cb9dc628f95a489c611a15268431"),
    "ctre": ("hanickadot/compile-time-regular-expressions", "v3.11.0", "4ab18abfd88ccfc867734bf5d31b13285854577e"),
    "vectorscan": ("VectorCamp/vectorscan", "vectorscan/5.4.14", "57b313cfe740395ccfeb902951d3805592be115f"),
    "oniguruma": ("kkos/oniguruma", "v6.9.10", "4ef89209a239c1aea328cf13c05a2807e5c146d1"),
    "reflex": ("Genivia/RE-flex", "v6.5.0", "c06bb16a49e79f4f123f4b31b6f53e5bfa884624"),
    "stringzilla": ("ashvardanian/StringZilla", "v5.3.2", "3cd0f9bcab97912dd36ca4ca4253f1f46b33ef8e"),
    # PCRE1 (8.45 and later fixes, no tags): only for Chimera, which embeds it.
    "pcre1": ("PCRE2Project/pcre1", "trunk", "c52be808155d837c54fd1bfde3d2b21e4d8900f7"),
}


def run(cmd, cwd=None, env=None, quiet=True):
    cmd = [str(c) for c in cmd]
    print("+", " ".join(cmd), flush=True)
    log = BUILD / "log.txt"
    log.parent.mkdir(parents=True, exist_ok=True)
    e = dict(os.environ, **(env or {}))
    with open(log, "a") as f:
        f.write("\n+ " + " ".join(cmd) + "\n")
        f.flush()
        r = subprocess.run(["nice", "-n", "19"] + cmd, cwd=cwd, env=e,
                           stdout=f if quiet else None,
                           stderr=subprocess.STDOUT if quiet else None)
    if r.returncode:
        if quiet:
            print("\n".join(log.read_text(errors="replace").splitlines()[-40:]))
        raise SystemExit(f"failed: {' '.join(cmd)} (log: {log})")


def fetch(names=None):
    VENDOR.mkdir(parents=True, exist_ok=True)
    for name in names or SOURCES:
        repo, tag, commit = SOURCES[name]
        d = VENDOR / name
        if not (d / ".git").exists():
            run(["git", "-c", "advice.detachedHead=false", "clone", "--quiet", "--depth", "1",
                 "--branch", tag, f"https://github.com/{repo}", d])
            if name == "pcre2":
                run(["git", "submodule", "update", "--quiet", "--init", "--depth", "1", "deps/sljit"], cwd=d)
            if name == "vectorscan":
                run(["git", "submodule", "update", "--quiet", "--init", "--depth", "1"], cwd=d)
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=d, capture_output=True, text=True).stdout.strip()
        print(f"{name}: {tag} {head}")
        if commit and head != commit:
            raise SystemExit(f"{name}: tag {tag} is {head}, expected {commit}")


def conda():
    """Two pinned conda-forge packages: ragel (Vectorscan's parser generator)
    and the Boost headers (Boost.Regex is header-only)."""
    d = BUILD / "conda"
    d.mkdir(parents=True, exist_ok=True)
    (d / "pixi.toml").write_text(
        '[workspace]\nname = "arena-cpp"\nchannels = ["conda-forge"]\nplatforms = ["linux-64"]\n\n'
        '[dependencies]\nragel = "==6.10"\nlibboost-headers = "==1.93.0"\n')
    pixi = shutil.which("pixi") or str(Path.home() / ".pixi/bin/pixi")
    run([pixi, "install", "--manifest-path", d / "pixi.toml"])


def conda_env():
    return BUILD / "conda" / ".pixi" / "envs" / "default"


def cmake(name, args, targets=(), cc="clang", cxx="clang++", src=None, install=True, flags=None, env=None):
    b = BUILD / name
    flags = f"-O3 {ARCH} -DNDEBUG" if flags is None else flags
    cfg = ["cmake", "-G", "Ninja", "-S", src or VENDOR / name, "-B", b,
           "-DCMAKE_BUILD_TYPE=Release", f"-DCMAKE_INSTALL_PREFIX={PREFIX}", "-DCMAKE_INSTALL_LIBDIR=lib",
           f"-DCMAKE_PREFIX_PATH={PREFIX}", f"-DCMAKE_C_COMPILER={cc}", f"-DCMAKE_CXX_COMPILER={cxx}"]
    if flags:
        cfg += [f"-DCMAKE_C_FLAGS_RELEASE={flags}", f"-DCMAKE_CXX_FLAGS_RELEASE={flags}"]
    run(cfg + list(args), env=env)
    run(["ninja", "-C", b, "-j", JOBS] + list(targets), env=env)
    if install:
        run(["ninja", "-C", b, "-j", "1", "install"], env=env)


def pcre2():
    cmake("pcre2", ["-DPCRE2_SUPPORT_JIT=ON", "-DPCRE2_SUPPORT_UNICODE=ON", "-DPCRE2_BUILD_TESTS=OFF",
                    "-DPCRE2_BUILD_PCRE2GREP=OFF", "-DPCRE2_STATIC_PIC=OFF",
                    # Offsets of 4 bytes instead of 2: patterns past 64 KB of
                    # code compile. Compile-time data only, the JIT code is
                    # the same.
                    "-DPCRE2_LINK_SIZE=4"])


def re2():
    cmake("abseil", ["-DCMAKE_CXX_STANDARD=20", "-DABSL_PROPAGATE_CXX_STD=ON", "-DABSL_BUILD_TESTING=OFF",
                     "-DABSL_ENABLE_INSTALL=ON"])
    cmake("re2", ["-DCMAKE_CXX_STANDARD=20", "-DRE2_BUILD_TESTING=OFF", "-DBUILD_SHARED_LIBS=OFF"])


def oniguruma():
    cmake("oniguruma", ["-DBUILD_SHARED_LIBS=OFF", "-DENABLE_POSIX_API=OFF", "-DBUILD_TEST=OFF",
                        "-DCMAKE_POLICY_VERSION_MINIMUM=3.5"])


def reflex():
    # Its own Makefile builds the lexer generator too; the matcher library is
    # these files (lib/*.cpp), each SIMD variant compiled for its own ISA.
    src = VENDOR / "reflex"
    out = BUILD / "reflex"
    out.mkdir(parents=True, exist_ok=True)
    objs = []
    for f in sorted((src / "lib").glob("*.cpp")) + sorted((src / "unicode").glob("*.cpp")):
        extra = ["-DHAVE_AVX512BW"]
        o = out / (f.stem + ".o")
        run(["clang++", "-std=c++17", "-O3", *ARCH.split(), "-DNDEBUG", *extra, f"-I{src}/include", "-c", f, "-o", o])
        objs.append(o)
    (out / "libreflex.a").unlink(missing_ok=True)
    run(["ar", "rcs", out / "libreflex.a", *objs])


def vectorscan():
    """Vectorscan for this CPU (AVX-512 VBMI code paths when it has them) and
    Chimera, the PCRE-semantics matcher that ships with it (needs PCRE1)."""
    cpu = Path("/proc/cpuinfo").read_text()
    # A git checkout of PCRE1 lacks the header that `make dist` generates and
    # that Vectorscan's version test reads.
    h = VENDOR / "pcre1" / "pcre.h.generic"
    if not h.exists():
        text = (VENDOR / "pcre1" / "pcre.h.in").read_text()
        for a, b in (("MAJOR", "8"), ("MINOR", "45"), ("PRERELEASE", ""), ("DATE", "2021-06-15")):
            text = text.replace(f"@PCRE_{a}@", b)
        h.write_text(text)
    args = ["-DBUILD_STATIC_LIBS=ON", "-DBUILD_SHARED_LIBS=OFF", "-DFAT_RUNTIME=OFF", "-DBUILD_UNIT=OFF",
            "-DBUILD_TOOLS=OFF", "-DBUILD_EXAMPLES=OFF", "-DBUILD_BENCHMARKS=OFF", "-DBUILD_DOC=OFF",
            f"-DPCRE_SOURCE={VENDOR / 'pcre1'}", "-DPCRE_SUPPORT_JIT=ON", "-DPCRE_SUPPORT_UTF=ON",
            "-DPCRE_BUILD_TESTS=OFF", "-DPCRE_BUILD_PCREGREP=OFF", "-DPCRE_BUILD_PCRECPP=OFF", "-DCMAKE_POLICY_VERSION_MINIMUM=3.5",
            f"-DBOOST_ROOT={conda_env()}", f"-DBoost_INCLUDE_DIR={conda_env()}/include"]
    if "avx512vbmi" in cpu:
        args.append("-DBUILD_AVX512VBMI=ON")
    elif "avx512bw" in cpu:
        args.append("-DBUILD_AVX512=ON")
    elif "avx2" in cpu:
        args.append("-DBUILD_AVX2=ON")
    env = {"PATH": f"{conda_env()}/bin:{os.environ['PATH']}"}
    cmake("vectorscan", args, targets=["hs", "hs_runtime", "chimera", "pcre"], cc="gcc", cxx="g++", flags="", env=env,
          install=False)


def cxx_flags():
    return ["-std=c++20", "-O3", *ARCH.split(), "-DNDEBUG", f"-I{HERE}"]


def newest(paths):
    return max(p.stat().st_mtime for p in paths)


def runners():
    """arena_cpp: every library engine in one binary."""
    inc = {
        "engine_pcre2": [f"-I{PREFIX}/include", "-DPCRE2_STATIC"],
        "engine_re2": [f"-I{PREFIX}/include", f'-DARENA_RE2_TAG="{SOURCES["re2"][1]}"',
                       f'-DARENA_ABSEIL_TAG="{SOURCES["abseil"][1]}"'],
        "engine_onig": [f"-I{PREFIX}/include", "-DONIG_STATIC"],
        "engine_hs": [f"-I{BUILD}/vectorscan", f"-I{VENDOR}/vectorscan/src", f"-I{VENDOR}/vectorscan/chimera"],
        "engine_boost": [f"-isystem{conda_env()}/include"],
        "engine_std": [],
        "engine_reflex": [f"-I{VENDOR}/reflex/include", f'-DARENA_REFLEX_TAG="{SOURCES["reflex"][1]}"'],
        "engine_literal": [f"-I{VENDOR}/stringzilla/include"],
        "harness": [],
        "main": [],
    }
    out = BUILD / "runners"
    out.mkdir(parents=True, exist_ok=True)
    objs = []
    for name, flags in inc.items():
        o = out / f"{name}.o"
        src = HERE / f"{name}.cpp"
        objs.append(o)
        if o.exists() and o.stat().st_mtime > newest([src, HERE / "harness.hpp", Path(__file__)]):
            continue
        run(["clang++", *cxx_flags(), *flags, "-c", src, "-o", o])
    env = dict(os.environ, PKG_CONFIG_PATH=f"{PREFIX}/lib/pkgconfig")
    re2_libs = subprocess.run(["pkg-config", "--static", "--libs", "re2"], env=env, capture_output=True, text=True,
                              check=True).stdout.split()
    run(["clang++", *ARCH.split(), *objs, "-o", BUILD / "arena_cpp.new", f"-L{PREFIX}/lib",
         f"-L{BUILD}/vectorscan/lib", "-lchimera", "-lpcre", "-lhs", "-lpcre2-8", "-lonig", BUILD / "reflex" / "libreflex.a", *re2_libs,
         "-lpthread", "-lm"])
    os.replace(BUILD / "arena_cpp.new", BUILD / "arena_cpp")
    run([BUILD / "arena_cpp", "--list"], quiet=False)


CTRE_LIMIT_S = int(os.environ.get("ARENA_CTRE_COMPILE_S", "300"))


def compile_unit(cmd):
    """Runs one compiler; returns why it failed, or an empty string."""
    # A session of its own: the compiler driver's child has to die with it at
    # the time limit.
    r = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, errors="replace",
                         start_new_session=True,
                         preexec_fn=lambda: resource.setrlimit(resource.RLIMIT_AS, (6 << 30, 6 << 30)))
    try:
        _, text = r.communicate(timeout=CTRE_LIMIT_S)
    except subprocess.TimeoutExpired:
        os.killpg(r.pid, signal.SIGKILL)
        r.communicate()
        return f"does not compile within {CTRE_LIMIT_S} s"
    if not r.returncode:
        return ""
    lines = [x for x in text.splitlines() if "error:" in x or "terminated" in x]
    return "does not compile: " + (lines[0].split("error:")[-1].strip() if lines else "compiler failed")


def ctre(cases=None):
    """arena_ctre_clang and arena_ctre_gcc: one generated unit per case, so one
    pattern CTRE cannot compile costs that case only. Objects are kept by
    content: a rebuild after an edit of cases.jsonl compiles what changed. With
    another cases file the binaries are for that one until the next build."""
    sys.path.insert(0, str(HERE))
    import gen_ctre
    cases = Path(cases or "cases.jsonl")
    cases = (cases if cases.exists() else ARENA / cases).resolve()
    rows = [json.loads(x) for x in cases.read_text().splitlines() if x.strip()]
    deps = [HERE / "ctre_prelude.hpp", HERE / "harness.hpp"]
    tag = SOURCES["ctre"][1]
    for cc in ("clang", "gcc"):
        cxx = {"clang": "clang++", "gcc": "g++"}[cc]
        out = BUILD / "ctre" / cc
        out.mkdir(parents=True, exist_ok=True)
        flags = [f"-I{out}", "-std=c++20", "-O3", *ARCH.split(), "-DNDEBUG", f"-I{VENDOR}/ctre/include", f'-DARENA_CTRE_ENGINE="ctre-{cc}"',
                 f'-DARENA_CTRE_LABEL="{cc}, "', f'-DARENA_CTRE_TAG="{tag}"', "-ftemplate-depth=4096"]
        flags += ["-fbracket-depth=2048", "-fconstexpr-steps=100000000", "-Wno-deprecated-declarations"] if cc == "clang" else [
            "-fconstexpr-ops-limit=1000000000", "-fconstexpr-depth=4096", "-fconstexpr-loop-limit=1000000"]
        pch = out / ("prelude.pch" if cc == "clang" else "prelude.hpp.gch")
        stamp = hashlib.sha256((" ".join(flags) + "".join(re.sub(r"//.*", "", d.read_text()) for d in deps)).encode()).hexdigest()
        if not pch.exists() or (out / "prelude.stamp").read_text() != stamp:
            # Its own copies: an edit of the harness cannot break a running build.
            shutil.copy(HERE / "ctre_prelude.hpp", out / "prelude.hpp")
            shutil.copy(HERE / "harness.hpp", out / "harness.hpp")
            run([cxx, *flags, "-x", "c++-header", out / "prelude.hpp", "-o", pch])
            (out / "prelude.stamp").write_text(stamp)
        use = ["-include-pch", pch] if cc == "clang" else ["-include", out / "prelude.hpp"]
        objs, errors, used = [], [], set()
        for k, c in enumerate(rows):
            reason = c.get("skip", {}).get("ctre")
            if reason:
                continue
            try:
                src = gen_ctre.unit(c)
            except gen_ctre.Unsupported as e:
                errors.append((c["name"], str(e)))
                continue
            h = hashlib.sha256((stamp + src).encode()).hexdigest()[:20]
            used.add(h)
            cpp, o, err = out / f"{h}.cpp", out / f"{h}.o", out / f"{h}.err"
            if not o.exists() and not err.exists():
                # The prelude is already in; its #include line is for readers.
                cpp.write_text(src)
                print(f"[{cc} {k + 1}/{len(rows)}] {c['name']}", end="", flush=True)
                t0 = time.monotonic()
                for more in ([], ["-fbracket-depth=200000"]):
                    msg = compile_unit(["nice", "-n", "19", cxx, *flags, *more, *use, "-c", str(cpp), "-o", str(o) + ".tmp"])
                    if "nesting limit" not in msg:
                        break
                print(f"  {time.monotonic() - t0:.1f} s {msg[:60]}", flush=True)
                if msg:
                    err.write_text(msg[:300])
                else:
                    os.replace(str(o) + ".tmp", o)
            if o.exists():
                objs.append(o)
            else:
                errors.append((c["name"], err.read_text()))
        for f in out.iterdir():  # what earlier versions of cases.jsonl left behind
            if cases == ARENA / "cases.jsonl" and re.fullmatch(r"[0-9a-f]{20}", f.stem) and f.stem not in used:
                f.unlink()
        table = out / "errors.cpp"
        table.write_text("namespace arena { struct CtreError { const char *name, *message; };\n"
                         "extern const CtreError ctre_errors[];\nconst CtreError ctre_errors[] = {\n" +
                         "".join(f"{{{gen_ctre.c_string(a)}, {gen_ctre.c_string(b)}}},\n" for a, b in errors) +
                         "{nullptr, nullptr}}; }\n")
        (out / "objects.txt").write_text("\n".join(map(str, objs)))
        for src in ("harness", "main", "engine_ctre"):
            run([cxx, *flags, f"-I{HERE}", "-c", HERE / f"{src}.cpp", "-o", out / f"{src}.o"])
        run([cxx, *flags, "-c", table, "-o", out / "errors.o"])
        run([cxx, *(out / f"{x}.o" for x in ("harness", "main", "engine_ctre", "errors")), f"@{out / 'objects.txt'}",
             "-o", BUILD / f"arena_ctre_{cc}.new"])
        os.replace(BUILD / f"arena_ctre_{cc}.new", BUILD / f"arena_ctre_{cc}")
        print(f"ctre {cc}: {len(objs)} cases built, {len(errors)} not")
        for a, b in errors:
            print(f"  {a}: {b}")


STEPS = {"fetch": fetch, "conda": conda, "pcre2": pcre2, "re2": re2, "oniguruma": oniguruma,
         "reflex": reflex, "vectorscan": vectorscan, "runners": runners, "ctre": ctre}


if __name__ == "__main__":
    BUILD.mkdir(parents=True, exist_ok=True)
    args = sys.argv[1:] or list(STEPS)
    if args and args[0] == "ctre" and len(args) == 2:
        ctre(args[1])
    else:
        for a in args:
            STEPS[a]()
