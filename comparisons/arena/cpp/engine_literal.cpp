// The honest lower bound for a pure literal: glibc's memmem and StringZilla's
// AVX-512 substring search. Only for patterns that are one literal.
#include <string.h>
#include <stringzilla/stringzilla.h>

#include "harness.hpp"

using namespace arena;

namespace {

template <bool sz> struct Literal {
    std::string lit;
    ARENA_INLINE bool find(const char *p, size_t n, size_t pos, size_t &s, size_t &e) {
        const char *q = sz ? static_cast<const char *>(sz_find(p + pos, n - pos, lit.data(), lit.size()))
                           : static_cast<const char *>(memmem(p + pos, n - pos, lit.data(), lit.size()));
        if (!q) return false;
        s = size_t(q - p);
        e = s + lit.size();
        return true;
    }
    ARENA_INLINE bool fullmatch(const char *p, size_t n) { return n == lit.size() && !memcmp(p, lit.data(), n); }
};

template <bool sz> void run(Bench &b) {
    Literal<sz> e;
    if (b.c.verb.compare(0, 4, "set_") == 0 || !literal_of(b.c.pattern, e.lit)) throw Unsupported("not one literal");
    run_verb(b, e, b.c.unicode);
}

std::string v1() { return "glibc memmem"; }
std::string v2() {
    return "StringZilla " + std::to_string(STRINGZILLA_H_VERSION_MAJOR) + "." + std::to_string(STRINGZILLA_H_VERSION_MINOR) +
           "." + std::to_string(STRINGZILLA_H_VERSION_PATCH);
}

// Not an engine: what the timing loop itself costs per call.
void run_null(Bench &b) {
    b.semantics = "not an engine";
    const int64_t want = b.c.expect;
    b.run([&](const char *, size_t n) { return want + int64_t(n >> 63); }, "loop overhead");
}
std::string v0() { return "the empty call: overhead of the timing loop"; }

Register r0("null", run_null, v0);
Register r1("memmem", run<false>, v1);
Register r2("stringzilla", run<true>, v2);

}  // namespace
