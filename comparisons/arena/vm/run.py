#!/usr/bin/env python3
"""The one entry point for the engines of build_rust_vm.py.

    python3 -I vm/run.py cases.jsonl --engine NAME [--filter S] [--min-ms 200] [--reps 7] [--timeout 60]
    python3 -I vm/run.py --list

Starts the right runner with the right limits and passes its TSV through. A
case that takes longer than --timeout seconds is reported as `timeout`, its
runner is killed, and a new one resumes behind it; a runner that dies (memory
limit, stack overflow) is reported as `crash` the same way.
"""
import argparse
import json
import os
import resource
import select
import subprocess
import sys
from pathlib import Path

ARENA = Path(__file__).resolve().parent.parent
B = ARENA / "build"
RUST = "rust rust-meta rust-meta-dfa rust-dense ac fancy resharp regexr ferroni irgx ezi".split()
GO = "go go-std".split()
NET = "dotnet dotnet-compiled dotnet-gen dotnet-nb resharp-net".split()
# target-cpu=native or `generic`: the crates pick their SIMD at run time, so the
# two are close; native was 3-15 % faster in the geometric mean of holdout/.
KIND = os.environ.get("ARENA_RUST_KIND", "native")

ap = argparse.ArgumentParser()
ap.add_argument("cases", nargs="?")
ap.add_argument("--engine", default="rust")
ap.add_argument("--filter", default="")
ap.add_argument("--min-ms", default="200")
ap.add_argument("--reps", default="7")
ap.add_argument("--timeout", type=float, default=60)
ap.add_argument("--list", action="store_true")
a = ap.parse_args()
if a.list:
    print("\n".join(RUST + ["v8"] + GO + NET))
    sys.exit()

env, limit = dict(os.environ), None
if a.engine in RUST:
    cmd = [B / f"rust-{KIND}" / "release" / "arena-rust"]
    limit = 4_000_000 << 10  # ulimit -v 4000000
    env["ARENA_EZI"] = str(B / "vm/zig/lib/libarena_ezi.so")
elif a.engine == "v8":
    # node's own defaults; only the heap is bounded.
    cmd = [ARENA / "vendor/node/node-v26.15.1-linux-x64/bin/node", "--max-old-space-size=3000", ARENA / "vm/js/main.js"]
elif a.engine in GO:
    cmd = [B / "vm/go/arena-go"]
    env["GOMEMLIMIT"] = "3GiB"
elif a.engine in NET:
    cmd = [ARENA / "vendor/dotnet/dotnet", B / "vm/dotnet/bin/arena-dotnet.dll"]
    env["DOTNET_ROOT"] = str(ARENA / "vendor/dotnet")
    env["ARENA_RESPELL"] = str(ARENA / "rust/respell.json")
    env["DOTNET_GCHeapHardLimit"] = hex(3 << 30)
else:
    sys.exit(f"unknown engine {a.engine}; --list")

names = [n for l in open(a.cases) if l.strip() and a.filter in (n := json.loads(l)["name"])]
base = [*map(str, cmd), a.cases, "--engine", a.engine, "--filter", a.filter, "--min-ms", a.min_ms, "--reps", a.reps]
at = 0
while at < len(names):
    extra = ["--after", names[at - 1]] if at else []
    p = subprocess.Popen(
        base + extra, stdout=subprocess.PIPE, env=env,
        preexec_fn=(lambda: resource.setrlimit(resource.RLIMIT_AS, (limit, limit))) if limit else None)
    buf, start, why = b"", at, ""
    while True:
        if not select.select([p.stdout], [], [], a.timeout)[0]:
            p.kill()
            why = f"timeout: more than {a.timeout:g} s"
            break
        chunk = os.read(p.stdout.fileno(), 1 << 16)
        if not chunk:
            break
        *lines, buf = (buf + chunk).split(b"\n")
        for l in lines:
            sys.stdout.write(l.decode() + "\n")
            at += 1
        sys.stdout.flush()
    rc = p.wait()
    if at < len(names):
        print(a.engine, names[at], "", "", why or f"crash: exit code {rc}", sep="\t", flush=True)
        at += 1
