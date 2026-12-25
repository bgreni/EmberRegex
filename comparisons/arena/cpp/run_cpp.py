#!/usr/bin/env python3
"""The C/C++ runner of the arena.

    run_cpp.py cases.jsonl --engine <name> [--filter s] [--min-ms 200] [--reps 7]
               [--timeout 40] [--reuse-output]
    run_cpp.py --list

Prints `engine \\t case \\t ns_per_call \\t result \\t note` per case. Engine
`ctre` runs the clang and the gcc build and prints the faster row of each case
(the note says which); `ctre-clang` and `ctre-gcc` print one build.
A case that takes longer than --timeout seconds (compiling the pattern, warming
up and all repeats) has no time and says so.
Every binary runs under `ulimit -v 4000000` and a 1 GB stack: the recursive
engines (std::regex, CTRE, Boost) then lose rows to their speed, not to the
default 8 MB stack.
"""
import resource
import subprocess
import sys
from pathlib import Path

BUILD = Path(__file__).resolve().parent.parent / "build" / "cpp"


def limits():
    resource.setrlimit(resource.RLIMIT_AS, (4_000_000 * 1024, 4_000_000 * 1024))
    _, hard = resource.getrlimit(resource.RLIMIT_STACK)
    want = 1 << 30
    resource.setrlimit(resource.RLIMIT_STACK, (want if hard == resource.RLIM_INFINITY else min(want, hard), hard))


def start(binary, args):
    path = BUILD / binary
    if not path.exists():
        sys.exit(f"{path} is missing: run build_cpp.py")
    return subprocess.Popen([str(path), *args], stdout=subprocess.PIPE, text=True, errors="replace", preexec_fn=limits)


def stream(binary, args):
    p = start(binary, args)
    for line in p.stdout:
        yield line.rstrip("\n")
    if p.wait():
        sys.exit(p.returncode)


def key(row):
    """Right answers first, then the time."""
    f = row.split("\t")
    return (f[2] == "", f[4].startswith("MISMATCH"), float(f[2] or 0))


def main():
    args = sys.argv[1:]
    if args == ["--list"]:
        for b in ("arena_cpp", "arena_ctre_clang", "arena_ctre_gcc"):
            if (BUILD / b).exists():
                print("\n".join(stream(b, args)))
        if (BUILD / "arena_ctre_clang").exists() and (BUILD / "arena_ctre_gcc").exists():
            print("ctre\tthe faster of ctre-clang and ctre-gcc, case by case")
        return
    engine = args[args.index("--engine") + 1] if "--engine" in args[:-1] else ""
    if engine == "ctre":
        k = args.index("--engine") + 1
        rows = []
        for cc in ("clang", "gcc"):
            args[k] = f"ctre-{cc}"
            rows.append(list(stream(f"arena_ctre_{cc}", args)))
        for pair in zip(*rows):
            print("ctre\t" + min(pair, key=key).split("\t", 1)[1], flush=True)
    elif engine in ("ctre-clang", "ctre-gcc"):
        for line in stream("arena_ctre_" + engine[5:], args):
            print(line, flush=True)
    else:
        for line in stream("arena_cpp", args):
            print(line, flush=True)


if __name__ == "__main__":
    main()
