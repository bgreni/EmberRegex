// PCRE2: `pcre2jit` (pcre2_jit_match with a match context and a JIT stack)
// and `pcre2` (the interpreter).
#define PCRE2_CODE_UNIT_WIDTH 8
#include <pcre2.h>

#include <memory>

#include "harness.hpp"

using namespace arena;

namespace {

struct Code {
    pcre2_code *re = nullptr;
    pcre2_match_data *md = nullptr;
    pcre2_match_context *mc = nullptr;
    pcre2_jit_stack *stack = nullptr;
    uint32_t groups = 0;

    Code(const std::string &pat, uint32_t opts, bool jit, bool slots) {
        int err;
        PCRE2_SIZE at;
        re = pcre2_compile(reinterpret_cast<PCRE2_SPTR>(pat.data()), pat.size(), opts, &err, &at, nullptr);
        if (!re) {
            PCRE2_UCHAR msg[256];
            pcre2_get_error_message(err, msg, sizeof msg);
            throw Unsupported(reinterpret_cast<char *>(msg));
        }
        mc = pcre2_match_context_create(nullptr);
        if (jit) {
            int rc = pcre2_jit_compile(re, PCRE2_JIT_COMPLETE);
            if (rc) throw Unsupported("no JIT for this pattern (" + std::to_string(rc) + ")");
            stack = pcre2_jit_stack_create(64 * 1024, 64 * 1024 * 1024, nullptr);
            pcre2_jit_stack_assign(mc, nullptr, stack);
        }
        pcre2_set_match_limit(mc, 0xFFFFFFFFu);
        pcre2_set_depth_limit(mc, 0xFFFFFFFFu);
        pcre2_set_heap_limit(mc, 2u * 1024 * 1024);
        pcre2_pattern_info(re, PCRE2_INFO_CAPTURECOUNT, &groups);
        // Room for the span only when no verb asks for a group: the JIT code
        // then copies nothing else.
        md = slots ? pcre2_match_data_create_from_pattern(re, nullptr) : pcre2_match_data_create(1, nullptr);
    }
};

template <bool jit> struct Pcre2 {
    std::unique_ptr<Code> search, full;
    uint32_t opts;

    Pcre2(const std::string &pat, uint32_t o, const std::string &verb) : opts(o) {
        if (verb == "fullmatch")
            full = std::make_unique<Code>(pat, opts | PCRE2_ANCHORED | PCRE2_ENDANCHORED, jit, false);
        else
            search = std::make_unique<Code>(pat, opts, jit, verb == "captures" || verb == "count_captures");
    }
    ARENA_INLINE static inline int exec(Code &c, const char *p, size_t n, size_t pos) {
        int rc = jit ? pcre2_jit_match(c.re, reinterpret_cast<PCRE2_SPTR>(p), n, pos, 0, c.md, c.mc)
                     : pcre2_match(c.re, reinterpret_cast<PCRE2_SPTR>(p), n, pos, PCRE2_NO_UTF_CHECK, c.md, c.mc);
        if (__builtin_expect(rc == PCRE2_ERROR_MATCHLIMIT, 0)) throw Unsupported("backtracks past its largest match limit, 2^32 steps");
        if (__builtin_expect(rc < PCRE2_ERROR_NOMATCH, 0)) throw Unsupported("match error " + std::to_string(rc));
        return rc;
    }
    ARENA_INLINE bool find(const char *p, size_t n, size_t pos, size_t &s, size_t &e) {
        if (exec(*search, p, n, pos) < 0) return false;
        PCRE2_SIZE *ov = pcre2_get_ovector_pointer(search->md);
        s = ov[0];
        e = ov[1];
        return true;
    }
    ARENA_INLINE bool is_match(const char *p, size_t n) { return exec(*search, p, n, 0) >= 0; }
    ARENA_INLINE bool fullmatch(const char *p, size_t n) { return exec(*full, p, n, 0) >= 0; }
    ARENA_INLINE bool find_groups(const char *p, size_t n, size_t pos, size_t &s, size_t &e, int64_t &sum, int64_t &count) {
        int rc = exec(*search, p, n, pos);
        if (rc < 0) return false;
        PCRE2_SIZE *ov = pcre2_get_ovector_pointer(search->md);
        s = ov[0];
        e = ov[1];
        for (int g = 1; g < rc; ++g)
            if (ov[2 * g] != PCRE2_UNSET) slot(ov[2 * g], ov[2 * g + 1], sum, count);
        return true;
    }
};

template <bool jit> void run(Bench &b) {
    const Case &c = b.c;
    const char *name = jit ? "pcre2jit" : "pcre2";
    uint32_t opts = PCRE2_DOLLAR_ENDONLY;
    if (c.unicode) opts |= PCRE2_UTF | PCRE2_NO_UTF_CHECK;
    if (wants_ucp(c)) opts |= PCRE2_UCP;
    if (c.verb == "set_ids") {
        std::vector<std::unique_ptr<Code>> set;
        for (auto &p : c.patterns) set.push_back(std::make_unique<Code>(p, opts, jit, false));
        b.run([&](const char *p, size_t n) {
            int64_t k = 0;
            for (auto &x : set) k += Pcre2<jit>::exec(*x, p, n, 0) >= 0;
            return k;
        }, "one regex after another");
        return;
    }
    if (c.verb == "set_count") throw Unsupported("no set matching");
    Pcre2<jit> e(c.patterns_for.count(name) ? c.pattern_of(name) : c.pattern_of("pcre2"), opts, c.verb);
    run_verb(b, e, c.unicode);
}

std::string version() {
    char v[64];
    pcre2_config(PCRE2_CONFIG_VERSION, v);
    char t[64];
    pcre2_config(PCRE2_CONFIG_JITTARGET, t);
    return std::string("PCRE2 ") + v + ", JIT " + t;
}

Register r1("pcre2jit", run<true>, version);
Register r2("pcre2", run<false>, version);

}  // namespace
