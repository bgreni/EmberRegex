// Vectorscan (`vectorscan`) and Chimera (`chimera`, the PCRE-semantics
// matcher that ships with it: Vectorscan as a filter in front of PCRE1).
//
// Vectorscan reports every end of every match. What each verb gets from that:
//   is_match, fullmatch, set_ids   exact: SINGLEMATCH, stop at the first report
//   set_count                      exact: this is the definition of the verb
//   search, count, spans, replace, split
//       a literal that cannot overlap itself: exact, ends minus the length
//       anything else: SOM_LEFTMOST, and the non-overlapping leftmost-LONGEST
//       matches picked out of the (start, end) reports. That is the
//       leftmost-first answer for many patterns and not for others, which no
//       flag can tell: the row counts only when the answer is the expected
//       one, and says "unsupported" otherwise.
//   captures, count_captures       impossible
#include <ch.h>
#include <hs.h>

#include <memory>

#include "harness.hpp"

using namespace arena;

namespace {

const char *kAllEnds = "reports every end, and the leftmost-longest matches in its reports are not the leftmost-first ones";

struct Db {
    hs_database_t *db = nullptr;
    hs_scratch_t *scratch = nullptr;

    void finish(hs_error_t r, hs_compile_error_t *err) {
        if (r != HS_SUCCESS) {
            std::string m = err && err->message ? err->message : "compile error";
            hs_free_compile_error(err);
            throw Unsupported(m);
        }
        if (hs_alloc_scratch(db, &scratch) != HS_SUCCESS) throw Unsupported("no scratch");
    }
    static hs_platform_info_t *platform() {
        static hs_platform_info_t info;
        hs_populate_platform(&info);
        return &info;
    }
    Db(const std::vector<std::string> &pats, unsigned flags) {
        std::vector<const char *> e;
        std::vector<unsigned> f, id;
        for (auto &p : pats) {
            if (p.find('\0') != std::string::npos) throw Unsupported("NUL in the pattern");
            id.push_back(unsigned(e.size()));
            e.push_back(p.c_str());
            f.push_back(flags);
        }
        hs_compile_error_t *err = nullptr;
        finish(hs_compile_multi(e.data(), f.data(), id.data(), unsigned(e.size()), HS_MODE_BLOCK, platform(), &db, &err), err);
    }
    // The pure literal API.
    Db(const std::vector<std::string> &lits, unsigned flags, int) {
        std::vector<const char *> e;
        std::vector<unsigned> f, id;
        std::vector<size_t> len;
        for (auto &p : lits) {
            id.push_back(unsigned(e.size()));
            e.push_back(p.data());
            len.push_back(p.size());
            f.push_back(flags);
        }
        hs_compile_error_t *err = nullptr;
        finish(hs_compile_lit_multi(e.data(), f.data(), id.data(), len.data(), unsigned(e.size()), HS_MODE_BLOCK,
                                    platform(), &db, &err), err);
    }
    ARENA_INLINE void scan(const char *p, size_t n, match_event_handler h, void *ctx) {
        hs_error_t r = hs_scan(db, p, unsigned(n), 0, scratch, h, ctx);
        if (__builtin_expect(r != HS_SUCCESS && r != HS_SCAN_TERMINATED, 0)) throw Unsupported("scan error " + std::to_string(r));
    }
};

int on_any(unsigned, unsigned long long, unsigned long long, unsigned, void *ctx) {
    *static_cast<int64_t *>(ctx) = 1;
    return 1;
}
int on_count(unsigned, unsigned long long, unsigned long long, unsigned, void *ctx) {
    ++*static_cast<int64_t *>(ctx);
    return 0;
}
struct IdSink {
    int64_t k, all;
};
int on_id(unsigned, unsigned long long, unsigned long long, unsigned, void *ctx) {
    auto *s = static_cast<IdSink *>(ctx);
    return ++s->k == s->all;
}

// Turns reports into matches and hands each to `Sink::match(s, e)`, which
// returns whether to go on.
template <class Sink> struct Literal {
    Sink sink;
    size_t len;
    static int on(unsigned, unsigned long long, unsigned long long to, unsigned, void *ctx) {
        auto *t = static_cast<Literal *>(ctx);
        return !t->sink.match(size_t(to) - t->len, size_t(to));
    }
    void finish() {}
};
template <class Sink> struct Longest {
    Sink sink;
    size_t s = 0, e = 0, floor = 0;
    bool have = false, stopped = false;
    static int on(unsigned, unsigned long long from, unsigned long long to, unsigned, void *ctx) {
        auto *t = static_cast<Longest *>(ctx);
        const size_t f = size_t(from), g = size_t(to);
        if (t->have) {
            if (f == t->s) { t->e = g; return 0; }
            if (f >= t->e) {
                if (!t->sink.match(t->s, t->e)) { t->stopped = true; return 1; }
                t->floor = t->e;
                if (f == g && f == t->floor) { t->have = false; return 0; }
                t->s = f; t->e = g;
                return 0;
            }
            if (f < t->s && f >= t->floor) { t->s = f; t->e = g; }
            return 0;
        }
        if (f < t->floor) return 0;
        t->have = true;
        t->s = f; t->e = g;
        return 0;
    }
    void finish() {
        if (have && !stopped) sink.match(s, e);
    }
};

struct First {
    int64_t r = -1;
    bool match(size_t s, size_t e) { r = int64_t(s) * kStart + int64_t(e); return false; }
};
struct Count {
    int64_t k = 0;
    bool match(size_t, size_t) { ++k; return true; }
};
struct Spans {
    int64_t k = 0;
    bool match(size_t s, size_t e) { k += int64_t(e - s); return true; }
};
struct Replace {
    std::string *out;
    const char *p;
    size_t from = 0;
    bool match(size_t s, size_t e) {
        out->append(p + from, s - from);
        out->append("<>", 2);
        from = e;
        return true;
    }
    int64_t end(size_t n) {
        out->append(p + from, n - from);
        consume(*out);
        return int64_t(out->size());
    }
};
struct Split {
    const char *p;
    size_t from = 0;
    int64_t k = 0;
    bool match(size_t s, size_t e) {
        const char *d = p + from;
        size_t m = s - from;
        asm volatile("" : : "r"(d), "r"(m));
        ++k;
        from = e;
        return true;
    }
};

template <template <class> class Pick> void spans_verb(Bench &b, Db &db, size_t len, const char *lab) {
    auto with = [&](auto sink) {
        Pick<decltype(sink)> x{};
        x.sink = sink;
        if constexpr (requires { x.len; }) x.len = len;
        return x;
    };
    const std::string &v = b.c.verb;
    if (v == "search") {
        b.run([&](const char *p, size_t n) { auto x = with(First{}); db.scan(p, n, x.on, &x); x.finish(); return x.sink.r; }, lab);
    } else if (v == "count") {
        b.run([&](const char *p, size_t n) { auto x = with(Count{}); db.scan(p, n, x.on, &x); x.finish(); return x.sink.k; }, lab);
    } else if (v == "spans") {
        b.run([&](const char *p, size_t n) { auto x = with(Spans{}); db.scan(p, n, x.on, &x); x.finish(); return x.sink.k; }, lab);
    } else if (v == "replace") {
        std::string keep;
        b.run([&](const char *p, size_t n) {
            std::string fresh;
            std::string *out = options.reuse_output ? &keep : &fresh;
            out->clear();
            out->reserve(n + 16);
            auto x = with(Replace{out, p});
            db.scan(p, n, x.on, &x);
            x.finish();
            return x.sink.end(n);
        }, lab);
    } else if (v == "split") {
        b.run([&](const char *p, size_t n) { auto x = with(Split{p}); db.scan(p, n, x.on, &x); x.finish(); return x.sink.k + 1; }, lab);
    } else {
        throw Unsupported("verb " + v);
    }
}

// Runs a variant that may not exist for this pattern once another one has an
// answer.
template <class F> void also(Bench &b, F f) {
    try {
        f();
    } catch (const Unsupported &) {
        if (!b.done) throw;
    }
}

bool self_overlaps(const std::string &s) {
    for (size_t k = 1; k < s.size(); ++k)
        if (!s.compare(0, k, s, s.size() - k, k)) return true;
    return false;
}

unsigned base_flags(const Case &c) {
    unsigned f = HS_FLAG_ALLOWEMPTY;
    if (c.unicode) f |= HS_FLAG_UTF8;
    if (wants_ucp(c)) f |= HS_FLAG_UCP;
    return f;
}

void run_hs(Bench &b) {
    const Case &c = b.c;
    const std::string &v = c.verb;
    const unsigned f = base_flags(c);
    if (v == "set_ids" || v == "set_count") {
        std::vector<std::string> pats, lits;
        for (auto &p : c.patterns) {
            pats.push_back(dollar_to_z(p));
            std::string l;
            if (literal_of(p, l)) lits.push_back(l);
        }
        const bool ids = v == "set_ids";
        const unsigned g = f | (ids ? HS_FLAG_SINGLEMATCH : 0);
        const int64_t all = int64_t(pats.size());
        auto go = [&](Db &db, const char *lab) {
            if (ids)
                b.run([&](const char *p, size_t n) { IdSink s{0, all}; db.scan(p, n, on_id, &s); return s.k; }, lab);
            else
                b.run([&](const char *p, size_t n) { int64_t k = 0; db.scan(p, n, on_count, &k); return k; }, lab);
        };
        Db db(pats, g);
        go(db, "hs_compile_multi");
        if (lits.size() == pats.size())
            also(b, [&] { Db lit(lits, ids ? HS_FLAG_SINGLEMATCH : 0, 0); go(lit, "hs_compile_lit_multi"); });
        return;
    }
    if (v == "captures" || v == "count_captures") throw Unsupported("no capture groups");
    const std::string pat = c.patterns_for.count("vectorscan") ? c.pattern_of("vectorscan") : dollar_to_z(c.pattern);
    if (v == "fullmatch") {
        Db db({"\\A(?:" + pat + ")\\z"}, f | HS_FLAG_SINGLEMATCH);
        b.run([&](const char *p, size_t n) { int64_t k = 0; db.scan(p, n, on_any, &k); return k; });
        return;
    }
    std::string lit;
    const bool is_lit = literal_of(c.pattern, lit);
    if (v == "is_match") {
        Db db({pat}, f | HS_FLAG_SINGLEMATCH);
        b.run([&](const char *p, size_t n) { int64_t k = 0; db.scan(p, n, on_any, &k); return k; });
        if (is_lit)
            also(b, [&] {
                Db l({lit}, HS_FLAG_SINGLEMATCH, 0);
                b.run([&](const char *p, size_t n) { int64_t k = 0; l.scan(p, n, on_any, &k); return k; }, "hs_compile_lit");
            });
        return;
    }
    if (is_lit && !self_overlaps(lit)) {
        Db db({pat}, f);
        spans_verb<Literal>(b, db, lit.size(), "literal");
        also(b, [&] { Db l({lit}, 0, 0); spans_verb<Literal>(b, l, lit.size(), "hs_compile_lit"); });
        return;
    }
    b.semantics = kAllEnds;
    Db db({pat}, f | HS_FLAG_SOM_LEFTMOST);
    spans_verb<Longest>(b, db, 0, c.has_expect ? "SOM_LEFTMOST, longest picked" : "SOM_LEFTMOST, longest picked, unchecked");
}

std::string version_hs() {
    char *info = nullptr;
    Db db({"arena"}, 0);
    hs_database_info(db.db, &info);  // "Version: .. Features: AVX512VBMI Mode: BLOCK"
    return std::string("Vectorscan ") + hs_version() + "; " + info;
}

// ---------------------------------------------------------------- Chimera

struct Ch {
    ch_database_t *db = nullptr;
    ch_scratch_t *scratch = nullptr;

    Ch(const std::vector<std::string> &pats, unsigned flags, unsigned mode) {
        std::vector<const char *> e;
        std::vector<unsigned> f, id;
        for (auto &p : pats) {
            if (p.find('\0') != std::string::npos) throw Unsupported("NUL in the pattern");
            id.push_back(unsigned(e.size()));
            e.push_back(p.c_str());
            f.push_back(flags);
        }
        ch_compile_error_t *err = nullptr;
        hs_platform_info_t *pl = Db::platform();
        if (ch_compile_ext_multi(e.data(), f.data(), id.data(), unsigned(e.size()), mode, 0xFFFFFFFFul, 0xFFFFFFFFul, pl,
                                 &db, &err) != CH_SUCCESS) {
            std::string m = err && err->message ? err->message : "compile error";
            ch_free_compile_error(err);
            throw Unsupported(m);
        }
        if (ch_alloc_scratch(db, &scratch) != CH_SUCCESS) throw Unsupported("no scratch");
    }
    static ch_callback_t on_error(ch_error_event_t, unsigned, void *, void *) { return CH_CALLBACK_TERMINATE; }
    template <class S> ARENA_INLINE void scan(const char *p, size_t n, S &sink) {
        ch_error_t r = ch_scan(db, p, unsigned(n), 0, scratch, on<S>, on_error, &sink);
        if (__builtin_expect(r != CH_SUCCESS && r != CH_SCAN_TERMINATED, 0)) throw Unsupported("scan error " + std::to_string(r));
    }
    template <class S>
    static ch_callback_t on(unsigned, unsigned long long from, unsigned long long to, unsigned, unsigned size,
                            const ch_capture_t *cap, void *ctx) {
        auto *s = static_cast<S *>(ctx);
        if constexpr (requires { s->groups(size, cap); }) return s->groups(size, cap) ? CH_CALLBACK_CONTINUE : CH_CALLBACK_TERMINATE;
        else return s->match(size_t(from), size_t(to)) ? CH_CALLBACK_CONTINUE : CH_CALLBACK_TERMINATE;
    }
};

struct Any {
    int64_t k = 0;
    bool match(size_t, size_t) { k = 1; return false; }
};
struct Groups1 {
    int64_t sum = -1, count = 0;
    bool groups(unsigned n, const ch_capture_t *cap) {
        sum = 0;
        for (unsigned g = 1; g < n; ++g)
            if (cap[g].flags & CH_CAPTURE_FLAG_ACTIVE) slot(size_t(cap[g].from), size_t(cap[g].to), sum, count);
        return false;
    }
};
struct GroupsAll {
    int64_t sum = 0, count = 0;
    bool groups(unsigned n, const ch_capture_t *cap) {
        ++count;
        for (unsigned g = 1; g < n; ++g)
            if (cap[g].flags & CH_CAPTURE_FLAG_ACTIVE) slot(size_t(cap[g].from), size_t(cap[g].to), sum, count);
        return true;
    }
};

void run_ch(Bench &b) {
    const Case &c = b.c;
    const std::string &v = c.verb;
    unsigned f = 0;
    if (c.unicode) f |= CH_FLAG_UTF8;
    if (wants_ucp(c)) f |= CH_FLAG_UCP;
    b.semantics = "PCRE1's global iteration treats empty matches differently";
    if (v == "set_ids") {
        std::vector<std::string> pats;
        for (auto &p : c.patterns) pats.push_back(dollar_to_z(p));
        Ch db(pats, f | CH_FLAG_SINGLEMATCH, CH_MODE_NOGROUPS);
        b.run([&](const char *p, size_t n) { Count s; db.scan(p, n, s); return s.k; });
        return;
    }
    if (v == "set_count") throw Unsupported("reports non-overlapping matches, not every end");
    std::string pat = c.patterns_for.count("chimera") ? c.pattern_of("chimera") : dollar_to_z(c.pattern);
    if (v == "fullmatch") pat = "\\A(?:" + pat + ")\\z";
    const bool groups = v == "captures" || v == "count_captures";
    if (v == "is_match" || v == "fullmatch" || v == "search" || v == "captures") f |= CH_FLAG_SINGLEMATCH;
    Ch db({pat}, f, groups ? CH_MODE_GROUPS : CH_MODE_NOGROUPS);
    if (v == "is_match" || v == "fullmatch") {
        b.run([&](const char *p, size_t n) { Any s; db.scan(p, n, s); return s.k; });
    } else if (v == "search") {
        b.run([&](const char *p, size_t n) { First s; db.scan(p, n, s); return s.r; });
    } else if (v == "captures") {
        b.run([&](const char *p, size_t n) { Groups1 s; db.scan(p, n, s); return s.sum; });
    } else if (v == "count_captures") {
        b.run([&](const char *p, size_t n) { GroupsAll s; db.scan(p, n, s); asm volatile("" : : "r"(s.sum)); return s.count; });
    } else if (v == "count") {
        b.run([&](const char *p, size_t n) { Count s; db.scan(p, n, s); return s.k; });
    } else if (v == "spans") {
        b.run([&](const char *p, size_t n) { Spans s; db.scan(p, n, s); return s.k; });
    } else if (v == "replace") {
        std::string keep;
        b.run([&](const char *p, size_t n) {
            std::string fresh;
            std::string *out = options.reuse_output ? &keep : &fresh;
            out->clear();
            out->reserve(n + 16);
            Replace s{out, p};
            db.scan(p, n, s);
            return s.end(n);
        });
    } else if (v == "split") {
        b.run([&](const char *p, size_t n) { Split s{p}; db.scan(p, n, s); return s.k + 1; });
    } else {
        throw Unsupported("verb " + v);
    }
}

std::string version_ch() { return std::string("Chimera ") + ch_version(); }

Register r1("vectorscan", run_hs, version_hs);
Register r2("chimera", run_ch, version_ch);

}  // namespace
