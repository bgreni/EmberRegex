// The part every C++ runner of the arena shares: cases, clock, verbs.
//
// An engine is a class with
//     bool find(const char *p, size_t n, size_t pos, size_t &s, size_t &e)
// and optionally better versions of is_match / fullmatch / captures; the
// verbs are templates over it, so a header-only engine (CTRE) is inlined into
// the timing loop and a library engine costs its own call and nothing else.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <time.h>
#include <vector>

#define ARENA_INLINE __attribute__((always_inline))

namespace arena {

struct Case {
    std::string name, group, verb, pattern, hay, note;
    std::vector<std::string> patterns;
    bool unicode = false;
    bool has_expect = false;
    int64_t expect = 0;
    std::map<std::string, std::string> patterns_for, skip;

    // The spelling for an engine: its own entry, or the shared pattern.
    const std::string &pattern_of(const char *engine) const {
        auto it = patterns_for.find(engine);
        return it == patterns_for.end() ? pattern : it->second;
    }
};

struct Unsupported : std::runtime_error {
    using std::runtime_error::runtime_error;
};

std::vector<Case> load_cases(const std::string &path);

struct Options {
    double min_ms = 200;
    int reps = 7;
    int timeout_s = 40;
    bool reuse_output = false;  // `replace` writes into one kept buffer
};
extern Options options;

inline double now_ns() {
    timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return double(ts.tv_sec) * 1e9 + double(ts.tv_nsec);
}

// One case being timed. An engine may offer several ways to answer (`label`):
// the fastest one whose answer is the expected one is reported.
struct Bench {
    const Case &c;
    const char *p;
    size_t n;
    bool done = false;
    double best_ns = 0;
    int64_t result = 0;
    std::string label;
    bool ok = false;
    // For an engine whose semantics differ from leftmost-first: what a wrong
    // answer means. The row then says "unsupported: <this>" and has no time.
    std::string semantics;

    Bench(const Case &c_, const char *p_, size_t n_) : c(c_), p(p_), n(n_) {}

    // The timing loop. Pointer and length are laundered for each call and the
    // result is consumed, so no call can be hoisted, merged or dropped.
    template <class F> ARENA_INLINE static inline int64_t loop(F &f, const char *p, size_t n, uint64_t iters) {
        int64_t r = 0;
        for (uint64_t i = 0; i < iters; ++i) {
            const char *q = p;
            size_t m = n;
            asm volatile("" : "+r"(q), "+r"(m));
            r = f(q, m);
            asm volatile("" : : "r"(r));
        }
        return r;
    }

    template <class F> void run(F &&f, const char *lab = "") {
        const double rep_ns = options.min_ms * 1e6 / options.reps;
        uint64_t iters = 1;
        double t0 = now_ns();
        int64_t r = loop(f, p, n, 1);
        double dt = now_ns() - t0;
        double best = dt;
        double spent = dt;
        const bool right = !c.has_expect || r == c.expect;
        // Grow until a batch is long enough to extrapolate from.
        while (dt < rep_ns / 8 && iters < (uint64_t(1) << 40)) {
            iters *= dt < rep_ns / 1000 ? 16 : 2;
            t0 = now_ns();
            loop(f, p, n, iters);
            dt = now_ns() - t0;
        }
        double per = dt / double(iters);
        iters = uint64_t(rep_ns / (per > 0.01 ? per : 0.01));
        if (iters < 1) iters = 1;
        for (int k = 0; k < options.reps; ++k) {
            t0 = now_ns();
            loop(f, p, n, iters);
            dt = now_ns() - t0;
            if (k == 0 || dt / double(iters) < best) best = dt / double(iters);
            spent += dt;
            if (spent > 20 * options.min_ms * 1e6 && spent > 5e9) break;
        }
        if (!done || (right && !ok) || (right == ok && best < best_ns)) {
            done = true;
            ok = right;
            best_ns = best;
            result = r;
            label = lab;
        }
    }
};

using EngineFn = void (*)(Bench &);
struct Engine {
    const char *name;
    EngineFn fn;
    std::string (*version)();
};
std::vector<Engine> &engines();
struct Register {
    Register(const char *name, EngineFn fn, std::string (*version)()) { engines().push_back({name, fn, version}); }
};

int main_loop(int argc, char **argv);

// ---------------------------------------------------------------- verbs

constexpr int64_t kStart = 1000003;

ARENA_INLINE inline size_t next_pos(const char *p, size_t n, size_t pos, bool utf8) {
    ++pos;
    if (utf8)
        while (pos < n && (static_cast<unsigned char>(p[pos]) & 0xC0) == 0x80) ++pos;
    return pos;
}

// Rust's iteration: an empty match right behind a match is dropped, and
// behind an empty match at `s` the search goes on at the next position.
template <class E, class Sink>
ARENA_INLINE inline void each(E &e, const char *p, size_t n, bool utf8, Sink &&sink) {
    size_t pos = 0, last = size_t(-1), s = 0, t = 0;
    while (pos <= n && e.find(p, n, pos, s, t)) {
        if (s == t) {
            if (s != last) sink(s, t);
            pos = next_pos(p, n, t, utf8);
            last = t;
        } else {
            sink(s, t);
            pos = last = t;
        }
    }
}

template <class E, class = void> struct has_is_match : std::false_type {};
template <class E>
struct has_is_match<E, std::void_t<decltype(std::declval<E &>().is_match((const char *)0, size_t(0)))>> : std::true_type {};
template <class E, class = void> struct has_fullmatch : std::false_type {};
template <class E>
struct has_fullmatch<E, std::void_t<decltype(std::declval<E &>().fullmatch((const char *)0, size_t(0)))>> : std::true_type {};
template <class E, class = void> struct has_groups : std::false_type {};
template <class E>
struct has_groups<E, std::void_t<decltype(std::declval<E &>().find_groups(
                         (const char *)0, size_t(0), size_t(0), std::declval<size_t &>(), std::declval<size_t &>(),
                         std::declval<int64_t &>(), std::declval<int64_t &>()))>> : std::true_type {};

ARENA_INLINE inline void slot(size_t s, size_t e, int64_t &sum, int64_t &count) {
    sum += (int64_t(s) + 1) * 31 + int64_t(e);
    ++count;
}

inline void consume(const std::string &out) {
    const char *d = out.data();
    asm volatile("" : : "r"(d) : "memory");
}

// The verbs by number: a compile-time engine instantiates the one it needs
// (run_verb<V>), a library engine takes them all and picks at run time.
enum Verb { ANY = -1, IS_MATCH, SEARCH, FULLMATCH, CAPTURES, COUNT_CAPTURES, COUNT, SPANS, REPLACE, SPLIT };
#define ARENA_VERB(id, name) if constexpr (V == ANY || V == id) if (v == name)

template <int V = ANY, class E> void run_verb(Bench &b, E &e, bool utf8, const char *lab = "") {
    const std::string &v = b.c.verb;
    ARENA_VERB(IS_MATCH, "is_match") {
        if constexpr (has_is_match<E>::value) {
            return b.run([&](const char *p, size_t n) ARENA_INLINE { return int64_t(e.is_match(p, n)); }, lab);
        } else {
            return b.run([&](const char *p, size_t n) ARENA_INLINE {
                size_t s, t;
                return int64_t(e.find(p, n, 0, s, t));
            }, lab);
        }
    }
    ARENA_VERB(SEARCH, "search") {
        return b.run([&](const char *p, size_t n) ARENA_INLINE {
            size_t s = 0, t = 0;
            return e.find(p, n, 0, s, t) ? int64_t(s) * kStart + int64_t(t) : int64_t(-1);
        }, lab);
    }
    ARENA_VERB(FULLMATCH, "fullmatch") {
        if constexpr (has_fullmatch<E>::value)
            return b.run([&](const char *p, size_t n) ARENA_INLINE { return int64_t(e.fullmatch(p, n)); }, lab);
        else
            throw Unsupported("no whole-input match");
    }
    if constexpr (has_groups<E>::value) {
        ARENA_VERB(CAPTURES, "captures") {
            return b.run([&](const char *p, size_t n) ARENA_INLINE {
                size_t s = 0, t = 0;
                int64_t sum = 0, count = 0;
                return e.find_groups(p, n, 0, s, t, sum, count) ? sum : int64_t(-1);
            }, lab);
        }
        ARENA_VERB(COUNT_CAPTURES, "count_captures") {
            return b.run([&](const char *p, size_t n) ARENA_INLINE {
                int64_t total = 0;
                size_t pos = 0, last = size_t(-1), s = 0, t = 0;
                int64_t sum = 0, count = 0;
                while (pos <= n && (count = 0, e.find_groups(p, n, pos, s, t, sum, count))) {
                    if (s != t || s != last) total += count + 1;
                    pos = s == t ? next_pos(p, n, t, utf8) : t;
                    last = t;
                }
                asm volatile("" : : "r"(sum));
                return total;
            }, lab);
        }
    } else if (v == "captures" || v == "count_captures") {
        throw Unsupported("no capture groups");
    }
    ARENA_VERB(COUNT, "count") {
        return b.run([&](const char *p, size_t n) ARENA_INLINE {
            int64_t k = 0;
            each(e, p, n, utf8, [&](size_t, size_t) ARENA_INLINE { ++k; });
            return k;
        }, lab);
    }
    ARENA_VERB(SPANS, "spans") {
        return b.run([&](const char *p, size_t n) ARENA_INLINE {
            int64_t k = 0;
            each(e, p, n, utf8, [&](size_t s, size_t t) ARENA_INLINE { k += int64_t(t - s); });
            return k;
        }, lab);
    }
    ARENA_VERB(REPLACE, "replace") {
        // The result is a new string for each call, as the libraries' own
        // `replace` functions return one; --reuse-output keeps one buffer.
        std::string keep;
        return b.run([&](const char *p, size_t n) ARENA_INLINE {
            std::string fresh;
            std::string &out = options.reuse_output ? keep : fresh;
            out.clear();
            out.reserve(n + 16);
            size_t from = 0;
            each(e, p, n, utf8, [&](size_t s, size_t t) ARENA_INLINE {
                out.append(p + from, s - from);
                out.append("<>", 2);
                from = t;
            });
            out.append(p + from, n - from);
            consume(out);
            return int64_t(out.size());
        }, lab);
    }
    ARENA_VERB(SPLIT, "split") {
        return b.run([&](const char *p, size_t n) ARENA_INLINE {
            int64_t k = 0;
            size_t from = 0;
            auto piece = [&](size_t s, size_t t) ARENA_INLINE {
                std::string_view sv(p + s, t - s);
                const char *d = sv.data();
                size_t m = sv.size();
                asm volatile("" : : "r"(d), "r"(m));
                ++k;
            };
            each(e, p, n, utf8, [&](size_t s, size_t t) ARENA_INLINE { piece(from, s); from = t; });
            piece(from, n);
            return k;
        }, lab);
    }
    throw Unsupported("verb " + v);
}

// ---------------------------------------------------------------- pattern questions
// All of them read the shared syntax only as far as escapes, classes and
// flag groups; a pattern they do not understand gets the careful answer.

// Whether the case needs Unicode \w \d \s \b: a UTF-8 case that uses one.
bool wants_ucp(const Case &c);
// Whether the pattern has \w \d \s \b (or their negations) or a POSIX class.
bool has_perl_class(const std::string &p);
// The bytes of a pattern that is one case-sensitive literal.
bool literal_of(const std::string &p, std::string &out);
// Whether a pattern over valid UTF-8 may be run over bytes with the same
// answers: no `.`, negated class, property, or non-ASCII outside plain
// literals.
bool byte_safe(const std::string &p);
// `$` outside classes -> `\z` when the pattern never turns (?m) on: for
// engines whose `$` also holds before a final newline.
std::string dollar_to_z(const std::string &p);
// `.` outside classes -> [^\n] when the pattern never turns (?s) on: for
// engines whose `.` stops at other line ends too.
std::string dot_to_class(const std::string &p);
// (?P<name>...) -> (?<name>...)
std::string plain_names(const std::string &p);
// \pL -> \p{L}
std::string braced_props(const std::string &p);
// Leading (?ims) flags split off: returns the rest.
std::string split_flags(const std::string &p, bool &i, bool &m, bool &s, bool &x);

}  // namespace arena
