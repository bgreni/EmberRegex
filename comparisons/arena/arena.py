#!/usr/bin/env python3
"""The arena: EmberRegex and every other engine over the same cases.

    arena.py build [ember|rust|cpp|vm ...]     build the runners
    arena.py engines                           what can run, by runner
    arena.py run [--engines a,b] [--filter S] [--quick] [--rounds N] [--near X]
                 [--core N] [--label NAME]     time them -> build/results/NAME.json
    arena.py report [--label NAME]             where EmberRegex wins and loses
                    [--write NAME]             the same as results/NAME.md and .json
    arena.py compare NEW OLD                   two versions of the library

Engines run one after the other on one core, then all of them again (--rounds);
a cell is the smallest value of all rounds. From the second round on an engine
runs only the cases where it was within --near of the fastest. A result that is
not the expected one is reported and never counts as a time. See README.md.
"""

import argparse
import contextlib
import io
import json
import math
import os
import platform
import signal
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "build", "results")
CASES = os.path.join(HERE, "cases.jsonl")

# Runner -> (how it is built, how it is called). Every command gets
# `cases.jsonl --engine NAME [--filter S] [--min-ms N] [--reps N]`; with
# `--list` it prints its engines, one per line.
RUNNERS = {
    "ember": (["python3", "ember/build.py"], ["python3", "ember/run.py"]),
    "vm": (["python3", "build_rust_vm.py"], ["python3", "-I", "vm/run.py"]),
    "cpp": (["python3", "cpp/build_cpp.py"], ["python3", "cpp/run_cpp.py"]),
}
# `ctre` is the faster of the first two, `dotnet` the fastest of the other three;
# naming them runs them.
NOT_BY_DEFAULT = {"ctre-clang", "ctre-gcc", "dotnet-compiled", "dotnet-gen", "dotnet-nb"}
# These compile and collect garbage on threads of their own: they get a second
# core, or the code under the clock waits for them (10-20 % on short rows).
TWO_CORES = {"v8", "go", "go-std", "dotnet", "dotnet-compiled", "dotnet-gen", "dotnet-nb", "resharp-net"}
# What a later round runs of cases.jsonl; beside it, because it names data/.
SUBSET = os.path.join(HERE, "cases.round.jsonl")
TIE = 0.05      # closer than this is no win and no loss


def engines_of(call: list[str]) -> list[str]:
    p = subprocess.run(call + ["--list"], cwd=HERE, capture_output=True, text=True)
    return [l.split("\t")[0] for l in p.stdout.splitlines() if l.strip()] if p.returncode == 0 else []


def all_engines() -> dict[str, list[str]]:
    """engine -> the command that runs it, for the runners that are built."""
    return {e: call for _, call in RUNNERS.values() for e in engines_of(call)}


def load_cases(path=CASES) -> list[dict]:
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def results_path(label: str) -> str:
    return label if label.endswith(".json") else os.path.join(RESULTS, label + ".json")


def load(label: str) -> dict:
    with open(results_path(label)) as f:
        return json.load(f)


# --- build ----------------------------------------------------------------


def cmd_build(args):
    if not os.path.exists(CASES):
        subprocess.run(["python3", "gen_cases.py"], cwd=HERE, check=True)
    failed = []
    for name in args.what or RUNNERS:
        command = RUNNERS[name][0]
        print(f"== {name}: {' '.join(command)}", flush=True)
        if subprocess.run(command, cwd=HERE).returncode:
            failed.append(name)
    if failed:
        sys.exit(f"did not build: {', '.join(failed)}")


def cmd_engines(_args):
    for name, (_, call) in RUNNERS.items():
        print(f"{name:8} {' '.join(engines_of(call)) or '(not built)'}")


# --- run ------------------------------------------------------------------


def cmd_run(args):
    known = all_engines()
    names = args.engines.split(",") if args.engines else [
        e for e in known if e not in NOT_BY_DEFAULT]
    for e in names:
        if e.split("@")[0] not in known:
            sys.exit(f"no runner has the engine {e}; `arena.py engines` lists them")
    rounds = args.rounds or (1 if args.quick else 3)
    min_ms = args.min_ms or (30 if args.quick else 200)
    reps = 3 if args.quick else 7
    os.makedirs(RESULTS, exist_ok=True)
    path = results_path(args.label)
    db = {"cells": {}, "meta": {}}
    if (args.append or args.more) and os.path.exists(path):
        db = load(path)
    cases = {c["name"]: c for c in load_cases() if args.filter in c["name"]}
    first = db["meta"]["rounds"] if args.more else 0
    rounds += first
    db["meta"].update(date=time.strftime("%Y-%m-%d %H:%M"), core=args.core, rounds=rounds,
                      min_ms=min_ms, reps=reps, cpu=cpu_name(),
                      engines=sorted(set(db["meta"].get("engines", [])) | set(names)))
    for n in cases if not args.more else ():     # what is timed again replaces the old cells
        for e in names:
            db["cells"].get(n, {}).pop(e, None)
    for r in range(first, rounds):
        for e in names:
            todo = cases if r == 0 else {
                n: c for n, c in cases.items() if near_the_best(db["cells"][n], e, c["expect"], args.near)}
            if not todo:
                continue
            with open(SUBSET, "w") as out:
                out.writelines(json.dumps(c, ensure_ascii=False) + "\n" for c in todo.values())
            db["meta"].setdefault("load", []).append(round(os.getloadavg()[0], 1))
            db["meta"].setdefault("speed", []).append(core_speed(args.core))
            pin = f"{args.core},{args.core - 1 if args.core else 1}" if e in TWO_CORES else str(args.core)
            cmd = ["taskset", "-c", pin] + known[e.split("@")[0]] + [SUBSET, "--engine", e, "--min-ms", str(min_ms),
                                                  "--reps", str(reps)]
            t0 = time.monotonic()
            seen = 0
            p = subprocess.Popen(cmd, cwd=HERE, stdout=subprocess.PIPE, text=True, errors="replace")
            for line in p.stdout:
                f = line.rstrip("\n").split("\t")
                if len(f) != 5 or f[1] not in todo:
                    continue
                seen += 1
                record(db["cells"].setdefault(f[1], {}), e, f, cases[f[1]])
            code = p.wait()
            print(f"round {r + 1}/{rounds} {e:16} {seen:4} cases  {time.monotonic() - t0:6.0f} s"
                  + (f"  EXIT {code}" if code else "")
                  + ("" if seen == len(todo) else f"  ({len(todo) - seen} without an answer)"),
                  flush=True)
            for n in todo:      # a runner that died half way
                db["cells"].setdefault(n, {}).setdefault(
                    e, {"ns": None, "result": None, "note": "no output from the runner", "all": []})
            with open(path + ".new", "w") as out:
                json.dump(db, out)
            os.replace(path + ".new", path)
    print(f"-> {path}")


def core_speed(core: int) -> float:
    """ms of a fixed scalar loop: a virtual machine's core has slow minutes."""
    mine = os.sched_getaffinity(0)
    os.sched_setaffinity(0, {core})
    times = []
    for _ in range(5):
        t0 = time.perf_counter()
        sum(range(1_000_000))
        times.append(time.perf_counter() - t0)
    os.sched_setaffinity(0, mine)
    return round(min(times) * 1e3, 2)


def near_the_best(cell: dict, engine: str, expect: int, near: float) -> bool:
    """Whether another round can change what the report says about this cell."""
    if engine.split("@")[0] == "ember":
        return cell[engine]["ns"] is not None
    times = good(cell, expect)
    rivals = [t for e, t in times.items() if e.split("@")[0] != "ember"]
    return engine in times and times[engine] <= near * min(rivals)


def record(cell: dict, engine: str, f: list[str], case: dict):
    ns = float(f[2]) if f[2] else None
    result = int(f[3]) if f[3] else None
    old = cell.get(engine)
    if old is None or old["note"] == "no output from the runner":
        old = cell[engine] = {"ns": None, "result": result, "note": f[4], "all": []}
    if result != case["expect"]:
        # One wrong answer in any round is a wrong answer.
        old.update(result=result, note=f[4])
        if result is not None:
            old["wrong"] = True
    if ns is not None:
        old["all"].append(ns)
        old["ns"] = ns if old["ns"] is None else min(old["ns"], ns)
        if result == case["expect"] and ns == old["ns"]:
            old["note"] = f[4]


def cpu_name() -> str:
    try:
        with open("/proc/cpuinfo") as f:
            return next(l.split(":", 1)[1].strip() for l in f if l.startswith("model name"))
    except (OSError, StopIteration):
        return platform.processor()


# --- report ---------------------------------------------------------------


def human(ns: float) -> str:
    for unit, div in (("ns", 1), ("us", 1e3), ("ms", 1e6)):
        if ns < 1000 * div or unit == "ms":
            v = ns / div
            return f"{v:.2f} {unit}" if v < 100 else f"{v:.0f} {unit}"
    return ""


def good(cell: dict, expect):
    """engine -> ns, for the right answers only."""
    return {e: c["ns"] for e, c in cell.items()
            if c["ns"] is not None and not c.get("wrong") and c["result"] == expect}


def geomean(xs: list[float]) -> float:
    return math.exp(sum(map(math.log, xs)) / len(xs)) if xs else float("nan")


def spread(cells: dict) -> str:
    """How far the rounds of one cell lie apart: the honest error bar."""
    xs = sorted(max(c["all"]) / min(c["all"]) for cell in cells.values() for c in cell.values()
                if len(c.get("all", [])) > 1)
    if not xs:
        return "one round: no error bar"
    return (f"slowest over fastest round of a cell: median {xs[len(xs) // 2]:.2f}, "
            f"90 % below {xs[len(xs) * 9 // 10]:.2f}, 99 % below {xs[len(xs) * 99 // 100]:.2f}")


def write_report(name, args):
    """results/NAME.md, the report as text, and results/NAME.json, the cells."""
    out = os.path.join(HERE, "results", name)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    text = io.StringIO()
    with contextlib.redirect_stdout(text):
        args.write = None
        cmd_report(args)
    with open(out + ".md", "w") as f:
        f.write(f"# Arena: {name}\n\n```\n{text.getvalue()}```\n")
    with open(out + ".json", "w") as f:
        json.dump(load(args.label), f)
    print(f"-> {out}.md and .json")


def cmd_report(args):
    if args.write:
        return write_report(args.write, args)
    db = load(args.label)
    cases = {c["name"]: c for c in load_cases()}
    cells = {n: c for n, c in db["cells"].items() if n in cases and args.filter in n}
    drop = set(filter(None, args.exclude.split(",")))
    me = args.engine
    m = db["meta"]
    print(f"{m['cpu']}, core {m['core']}, {m['date']}; {m['rounds']} rounds of {m['reps']} x "
          f"{m['min_ms'] / m['reps']:.0f} ms, the smallest counts")
    if m.get("load"):
        print(f"load average while it ran: {min(m['load'])} to {max(m['load'])}")
    if m.get("speed"):
        v = sorted(m["speed"])
        print(f"a fixed scalar loop before each engine's run: {v[0]} to {v[-1]} ms, median {v[len(v) // 2]}")
    print(spread(cells) + "\n")

    wrong = [(n, e, c["result"], cases[n]["expect"], c["note"]) for n, cell in cells.items()
             for e, c in cell.items() if c.get("wrong") and e not in drop]
    print(f"WRONG ANSWERS: {len(wrong)} (not timed)")
    for n, e, got, want, note in sorted(wrong, key=lambda w: (w[1].split("@")[0] != "ember", w[1], w[0])):
        print(f"  {e:14} {n:46} {got}, expected {want}  {note}")

    rows, silent = [], []
    for n, cell in cells.items():
        times = good({e: c for e, c in cell.items() if e not in drop}, cases[n]["expect"])
        mine = times.pop(me, None)
        for e in list(times):       # another version of the library is no rival
            if e.split("@")[0] == "ember":
                del times[e]
        order = sorted(times.items(), key=lambda t: t[1])
        if mine is None:
            silent.append((n, cell.get(me, {}).get("note", "not run"), order))
        elif order:
            rows.append((mine / order[0][1], n, mine, order))
    rows.sort(reverse=True)

    print(f"\nNO TIME FOR {me}: {len(silent)} (each is a loss where somebody else answers)")
    for n, note, order in silent:
        best = f"{order[0][0]} {human(order[0][1])}" if order else "nobody else either"
        print(f"  {n:46} {best:28} {note[:110]}")

    print(f"\n{'case':46} {me:>10} {'best other':>26} {'ratio':>7}  the others")
    for ratio, n, mine, order in rows:
        rest = "  ".join(f"{e} {human(t)}" for e, t in order[1:args.others + 1])
        print(f"{n:46} {human(mine):>10} {order[0][0]:>15} {human(order[0][1]):>10} "
              f"{ratio:7.2f}  {rest}")

    print(f"\nratio = {me} / best other; above 1 is a loss, within {TIE:.0%} a tie")
    print(f"{'group':16} {'cases':>5} {'wins':>5} {'ties':>5} {'losses':>6} {'no time':>7} "
          f"{'geomean':>8} {'worst':>7}")
    groups = list(dict.fromkeys(cases[n]["group"] for n in cells))
    for g in groups + ["all"]:
        mine = [r for r in rows if g == "all" or cases[r[1]]["group"] == g]
        quiet = [s for s in silent if s[2] and (g == "all" or cases[s[0]]["group"] == g)]
        ratios = [r[0] for r in mine]
        wins = sum(r < 1 - TIE for r in ratios)
        losses = sum(r > 1 + TIE for r in ratios)
        print(f"{g:16} {len(mine) + len(quiet):5} {wins:5} {len(ratios) - wins - losses:5} "
              f"{losses:6} {len(quiet):7} {geomean(ratios):8.2f} {max(ratios, default=0):7.2f}")

    print(f"\nagainst each engine, over the cases both answer: {'':3}geomean of {me} / engine")
    by: dict[str, list[float]] = {}
    for _, _, mine, order in rows:
        for e, t in order:
            by.setdefault(e, []).append(mine / t)
    best = [r[3][0][0] for r in rows]
    for e, xs in sorted(by.items(), key=lambda kv: -geomean(kv[1])):
        print(f"  {e:16} {len(xs):4} cases  geomean {geomean(xs):6.3f}  faster than {me} in "
              f"{sum(x > 1 + TIE for x in xs):3}, best other in {best.count(e):3}")


def cmd_compare(args):
    """NEW and OLD are `label` or `label:engine` (engine defaults to ember)."""
    def side(s):
        label, _, engine = s.partition(":")
        cells = load(label)["cells"]
        engine = engine or "ember"
        return {n: c[engine] for n, c in cells.items() if engine in c}
    expect = {c["name"]: c["expect"] for c in load_cases()}
    new, old = side(args.new), side(args.old)
    rows = []
    for n in new:
        if n in old and args.filter in n:
            a, b = (good({"x": s[n]}, expect.get(n)).get("x") for s in (new, old))
            if a and b:
                rows.append((a / b, n, a, b))
            elif bool(a) != bool(b):
                print(f"{n}: {'only NEW' if a else 'only OLD'} has a right answer "
                      f"({(old if a else new)[n]['note'][:90]})")
    rows.sort(reverse=True)
    for r, n, a, b in rows:
        if abs(r - 1) > args.min_change:
            print(f"{n:46} {human(b):>10} -> {human(a):>10}  {r:6.2f}")
    print(f"{len(rows)} cases, geomean new/old {geomean([r[0] for r in rows]):.3f}, "
          f"{sum(r[0] > 1 + args.min_change for r in rows)} slower and "
          f"{sum(r[0] < 1 - args.min_change for r in rows)} faster by more than {args.min_change:.0%}")


def main():
    signal.signal(signal.SIGPIPE, signal.SIG_DFL)      # report | head
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("build")
    p.add_argument("what", nargs="*", choices=[[], *RUNNERS])
    p.set_defaults(run=cmd_build)
    p = sub.add_parser("engines")
    p.set_defaults(run=cmd_engines)
    p = sub.add_parser("run")
    p.add_argument("--engines", default="", help="comma-separated; ember@TAG for a build of that tag")
    p.add_argument("--filter", default="")
    p.add_argument("--quick", action="store_true", help="one round of 3 x 10 ms")
    p.add_argument("--rounds", type=int)
    p.add_argument("--min-ms", type=int)
    p.add_argument("--more", action="store_true",
                   help="further rounds on top of the label's: the smallest value of all counts")
    p.add_argument("--near", type=float, default=3.0,
                   help="later rounds: only the cases where the engine was within this factor of the best")
    p.add_argument("--core", type=int, default=(os.cpu_count() or 1) - 1)
    p.add_argument("--label", default="latest")
    p.add_argument("--append", action="store_true", help="add to (or replace in) the results of that label")
    p.set_defaults(run=cmd_run)
    p = sub.add_parser("report")
    p.add_argument("--label", default="latest")
    p.add_argument("--engine", default="ember")
    p.add_argument("--filter", default="")
    p.add_argument("--exclude", default="", help="engines to leave out")
    p.add_argument("--others", type=int, default=99, help="how many others to print per row")
    p.add_argument("--write", metavar="NAME", help="to results/NAME.md and .json instead of the screen")
    p.set_defaults(run=cmd_report)
    p = sub.add_parser("compare")
    p.add_argument("new")
    p.add_argument("old")
    p.add_argument("--filter", default="")
    p.add_argument("--min-change", type=float, default=0.05)
    p.set_defaults(run=cmd_compare)
    args = ap.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
