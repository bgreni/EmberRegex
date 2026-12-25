"""Which public form of a verb is the fast one: the measurement behind the
choices in arena_bench.mojo. Not part of the arena.

    mojo build -I PKG -I . probe_forms.mojo -o /tmp/probe
    python3 -c 'import json
    for l in open("../cases.jsonl"):
        c = json.loads(l); print(c["name"], "../" + c["hay"], sep="\\t")' > /tmp/sel
    /tmp/probe /tmp/sel 200 7

A name occurs once per form, in the order of the calls below.
"""

from arena_bench import *

comptime KV = '([A-Za-z_]\\w*)=("[^"\\n]*"|\\S+)'
comptime TAG = "</?([a-zA-Z][a-zA-Z0-9]*)(?:\\s+[^<>]*)?>"
comptime NOSUFFIX = "\\w+\\s+Holmes"


def main() raises:
    var ctx = Ctx()
    print("the loop around a call, which every row contains")
    bench_one["[0-9]+", NOTHING](ctx, "bench/static_findall_numbers")
    print("spans, no groups: spans(), iter()")
    bench_one["[0-9]+", SPANS_LIST](ctx, "bench/static_findall_numbers")
    bench_one["[0-9]+", SPANS](ctx, "bench/static_findall_numbers")
    bench_one["<.*?>", SPANS_LIST](ctx, "bench/lf_dfa_lazy_findall_64KB")
    bench_one["<.*?>", SPANS](ctx, "bench/lf_dfa_lazy_findall_64KB")
    bench_one["\\w+", SPANS_LIST](ctx, "rebar-imported/sherlock-words")
    bench_one["\\w+", SPANS](ctx, "rebar-imported/sherlock-words")
    bench_one[NOSUFFIX, SPANS_LIST](ctx, "rebar-imported/sherlock-before-holmes")
    bench_one[NOSUFFIX, SPANS](ctx, "rebar-imported/sherlock-before-holmes")
    print("spans, with groups: spans(), iter()")
    bench_one[KV, SPANS_LIST](ctx, "holdout/logfmt-one-line")
    bench_one[KV, SPANS](ctx, "holdout/logfmt-one-line")
    bench_one[KV, SPANS_LIST](ctx, "holdout/logfmt-256k")
    bench_one[KV, SPANS](ctx, "holdout/logfmt-256k")
    bench_one[TAG, SPANS_LIST](ctx, "holdout/html-tags-256k")
    bench_one[TAG, SPANS](ctx, "holdout/html-tags-256k")
    print("count_captures: finditer(), iter()")
    bench_one[KV, COUNT_CAPTURES_LIST](ctx, "holdout/logfmt-one-line")
    bench_one[KV, COUNT_CAPTURES](ctx, "holdout/logfmt-one-line")
    bench_one[KV, COUNT_CAPTURES_LIST](ctx, "holdout/logfmt-256k")
    bench_one[KV, COUNT_CAPTURES](ctx, "holdout/logfmt-256k")
    bench_one[TAG, COUNT_CAPTURES_LIST](ctx, "holdout/html-tags-256k")
    bench_one[TAG, COUNT_CAPTURES](ctx, "holdout/html-tags-256k")
    print('replace: replace(s, "<>"), replace["<>"](s)')
    bench_one["[0-9]+", REPLACE_RUNTIME](ctx, "bench/static_replace_numbers")
    bench_one["[0-9]+", REPLACE](ctx, "bench/static_replace_numbers")
    bench_one["\\s+", REPLACE_RUNTIME](ctx, "holdout/split-ws-256k")
    bench_one["\\s+", REPLACE](ctx, "holdout/split-ws-256k")
