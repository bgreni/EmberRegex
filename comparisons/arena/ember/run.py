#!/usr/bin/env python3
"""The EmberRegex runner of the arena.

    run.py cases.jsonl --engine ember [--filter S] [--min-ms 200] [--reps 7]
           [--tag default] [--timeout 120]

Prints `engine \\t case \\t ns_per_call \\t result \\t note` per case, from the
binaries build.py left in build/ember/TAG. `--engine ember@TAG` is the same as
`--tag TAG`. A case that prints nothing for --timeout seconds is given up; the
binary then goes on with the next one. `--list` prints the engine's name.
"""

import argparse
import json
import os
import selectors
import subprocess
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ARENA = os.path.dirname(HERE)


def run_binary(exe, names, cases, root, args, emit):
    """Runs `names` in one binary; restarts it behind a case that hangs or
    crashes. The binary runs them in the order of its source."""
    left = list(names)
    while left:
        with tempfile.NamedTemporaryFile("w", suffix=".tsv") as sel:
            for n in left:
                sel.write(f"{n}\t{os.path.join(root, cases[n]['hay'])}\n")
            sel.flush()
            p = subprocess.Popen([exe, sel.name, str(args.min_ms), str(args.reps)],
                                 stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            why = None
            with selectors.DefaultSelector() as s:
                s.register(p.stdout, selectors.EVENT_READ)
                while True:
                    if not s.select(args.timeout):
                        p.kill()
                        why = f"no answer in {args.timeout:.0f} s"
                        break
                    line = p.stdout.readline()
                    if not line:
                        break
                    _, n, ns, result, note = line.rstrip("\n").split("\t")
                    left.remove(n)
                    want = cases[n]["expect"]
                    if want is not None and int(result) != want:
                        note = f"MISMATCH: expected {want}"
                    emit(n, f"{float(ns):.3f}", result, note)
            err = p.stderr.read().strip()
            p.wait()
        if why is None and p.returncode == 0:
            if left:
                raise SystemExit(f"{exe} does not know {left}; run build.py")
            return
        emit(left.pop(0), "", "", "unsupported: "
             + (why or f"crashed with {p.returncode}: {err[-200:]}".replace("\n", " ")))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cases", nargs="?")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--engine", default="ember")
    ap.add_argument("--filter", default="")
    ap.add_argument("--min-ms", type=int, default=200)
    ap.add_argument("--reps", type=int, default=7)
    ap.add_argument("--tag", default="default")
    ap.add_argument("--timeout", type=float, default=120)
    args = ap.parse_args()
    if args.list:
        print("ember")
        return
    if "@" in args.engine:
        args.tag = args.engine.split("@", 1)[1]
    out = os.path.join(ARENA, "build", "ember", args.tag)
    with open(os.path.join(out, "manifest.json")) as f:
        manifest = json.load(f)
    with open(args.cases) as f:
        cases = {c["name"]: c for c in map(json.loads, filter(str.strip, f))}
    root = os.path.dirname(os.path.abspath(args.cases))

    def emit(name, ns, result, note):
        print(args.engine, name, ns, result, note, sep="\t", flush=True)

    by_key: dict[str, list[str]] = {}
    for n, c in cases.items():
        if args.filter not in n:
            continue
        if "ember" in c["skip"] and n not in manifest["current"]:
            emit(n, "", "", "skip: " + c["skip"]["ember"])
        elif n in manifest["failed"]:
            emit(n, "", "", "unsupported: " + manifest["failed"][n])
        elif n not in manifest["current"]:
            emit(n, "", "", "unsupported: not built, run ember/build.py")
        else:
            by_key.setdefault(manifest["current"][n], []).append(n)
    for key, names in by_key.items():
        order = manifest["chunks"][key]["cases"]
        run_binary(os.path.join(out, "bin", key), sorted(names, key=order.index),
                   cases, root, args, emit)


if __name__ == "__main__":
    main()
