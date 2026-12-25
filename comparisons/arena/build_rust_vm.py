#!/usr/bin/env python3
"""Build the Rust and VM engines of the arena: rust/ and vm/.

    python3 -I build_rust_vm.py [rust] [zig] [go] [js] [dotnet]     (default: all)

Everything lands in build/ and vendor/; nothing is installed. Versions are
pinned here, in rust/Cargo.toml + Cargo.lock, vm/go/go.mod + go.sum and
vm/dotnet/arena.csproj. The .NET source generator compiles the patterns of
cases.jsonl into the runner, so `dotnet` must be rebuilt when that file changes.
One compiler process at a time, at nice 19.
"""
import hashlib
import os
import shutil
import subprocess
import sys
import tarfile
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
BUILD, VENDOR = HERE / "build", HERE / "vendor"

# url, digest name, digest (published by nodejs.org and Microsoft)
NODE = ("https://nodejs.org/dist/v26.15.1/node-v26.15.1-linux-x64.tar.xz", "sha256",
        "382e7f8a496c242fcfa2063d23d7904cb5b0629a6cb059e26548f047511e41ae")
DOTNET = ("https://builds.dotnet.microsoft.com/dotnet/Sdk/11.0.101/dotnet-sdk-11.0.101-linux-x64.tar.gz", "sha512",
          "295c0ef8402bc44557afca3ec502aae5cff0fd3b0311e3aa617b15b04d5346be"
          "c039012c109fc27f116ab4db2b96f3af0846d72b38dfc5fd7d1aa2c0fc2d6c06")


# The Zig engine: commits of its tags v0.8.0 and (its Unicode tables) v0.6.0.
EZI = {"ezi-gex": "45cfd8ce02207ecc31a75d70b36d62c7f0d57ef3", "ezi-code": "fe7299751597c5bc167e4d9a716f1c2b1a91d70b"}
ZIG = """[workspace]
name = "arena-zig"
channels = ["conda-forge"]
platforms = ["linux-64"]
[dependencies]
zig = "==0.17.1"
"""


def sh(*cmd, cwd=HERE, **env):
    print("+", *cmd, flush=True)
    subprocess.run(["nice", "-n", "19", *map(str, cmd)], cwd=cwd, env={**os.environ, **env}, check=True)


def fetch(spec, name):
    """Download and unpack a pinned archive into its own directory of vendor/."""
    url, algo, digest = spec
    out = VENDOR / name
    if (out / ".ok").exists():
        return out
    VENDOR.mkdir(exist_ok=True)
    arc = VENDOR / url.rsplit("/", 1)[1]
    if not arc.exists():
        print("fetch", url, flush=True)
        part = arc.with_suffix(".part")
        with urllib.request.urlopen(url) as r, open(part, "wb") as f:
            while b := r.read(1 << 20):
                f.write(b)
        part.rename(arc)
    h = hashlib.new(algo)
    with open(arc, "rb") as f:
        while b := f.read(1 << 20):
            h.update(b)
    if h.hexdigest() != digest:
        sys.exit(f"{arc}: {algo} is {h.hexdigest()}, expected {digest}")
    out.mkdir(exist_ok=True)
    with tarfile.open(arc) as t:
        t.extractall(out, filter="tar")
    (out / ".ok").touch()
    return out


def rust():
    # Both kinds of the same program: the crates choose their SIMD at run time,
    # so `native` is a question of measurement (see README of the arena).
    for kind, flags in (("native", "-C target-cpu=native"), ("generic", "")):
        sh("cargo", "build", "--release", "--locked", "-j1", cwd=HERE / "rust",
           CARGO_TARGET_DIR=str(BUILD / f"rust-{kind}"), RUSTFLAGS=flags)


def zig():
    env = VENDOR / "zig-env"
    env.mkdir(parents=True, exist_ok=True)
    (env / "pixi.toml").write_text(ZIG)
    pixi = shutil.which("pixi") or Path.home() / ".pixi" / "bin" / "pixi"
    sh(pixi, "install", "--manifest-path", env / "pixi.toml")
    exe = env / ".pixi" / "envs" / "default" / "bin" / "zig"
    for name, commit in EZI.items():
        d = VENDOR / name
        if not (d / ".git").exists():
            sh("git", "init", "-q", d)
        sh("git", "-C", d, "fetch", "-q", "--depth", "1", f"https://github.com/shaik-abdul-thouhid/{name}.git", commit)
        sh("git", "-C", d, "checkout", "-q", "--detach", commit)
    # zig unpacks packages next to build.zig, so it works on a copy.
    src, cache = BUILD / "zig", BUILD / "vm" / "zig"
    src.mkdir(parents=True, exist_ok=True)
    for f in (HERE / "vm" / "zig").iterdir():
        shutil.copy(f, src / f.name)
    env = dict(ZIG_GLOBAL_CACHE_DIR=str(cache / "global"))
    sh(exe, "fetch", "--cache-dir", cache / "cache", VENDOR / "ezi-code", cwd=src, **env)
    sh(exe, "build", "-j1", "--release=fast", "--cache-dir", cache / "cache", "-p", cache, cwd=src, **env)


def go():
    (BUILD / "vm" / "go").mkdir(parents=True, exist_ok=True)
    sh("go", "build", "-p", "1", "-o", BUILD / "vm" / "go" / "arena-go", ".", cwd=HERE / "vm" / "go",
       GOTOOLCHAIN="auto", GOAMD64="v4", GOFLAGS="-mod=readonly")


def js():
    root = fetch(NODE, "node") / "node-v26.15.1-linux-x64"
    sh(root / "bin" / "node", "-p", "process.versions.v8")


def dotnet():
    root = fetch(DOTNET, "dotnet")
    out = BUILD / "vm" / "dotnet"
    out.mkdir(parents=True, exist_ok=True)
    gen = out / "Patterns.g.cs"
    env = dict(DOTNET_ROOT=str(root), DOTNET_CLI_TELEMETRY_OPTOUT="1", DOTNET_NOLOGO="1", DOTNET_CLI_HOME=str(out),
               NUGET_PACKAGES=str(out / "nuget"), MSBUILDDISABLENODEREUSE="1")

    def build():
        sh(root / "dotnet", "build", "arena.csproj", "-c", "Release", "-o", out / "bin", "-m:1", "-v:q", "--nologo",
           f"-p:PatternsFile={gen}", f"-p:BaseIntermediateOutputPath={out}/obj/", "-p:UseSharedCompilation=false",
           cwd=HERE / "vm" / "dotnet", **env)

    # The translator lives in the runner: build it without patterns, let it
    # write them, build again.
    gen.write_text("namespace Arena;\n")
    build()
    files = [f for f in (HERE / "cases.jsonl", BUILD / "vm" / "selftest" / "cases.jsonl") if f.exists()]
    if files:
        sh(root / "dotnet", out / "bin" / "arena-dotnet.dll", *files, "--emit", gen, **env)
        build()


if __name__ == "__main__":
    steps = {"rust": rust, "zig": zig, "go": go, "js": js, "dotnet": dotnet}
    for name in sys.argv[1:] or steps:
        steps[name]()
