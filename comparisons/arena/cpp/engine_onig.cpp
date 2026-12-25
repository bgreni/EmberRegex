// Oniguruma, Perl syntax.
#include <oniguruma.h>

#include "harness.hpp"

using namespace arena;

namespace {

struct Onig {
    regex_t *re = nullptr;
    OnigRegion *region = nullptr;

    Onig(const Case &c, const std::string &pat) {
        OnigEncoding enc = c.unicode ? ONIG_ENCODING_UTF8 : ONIG_ENCODING_ASCII;
        static bool init = false;
        if (!init) onig_initialize(&enc, 1), init = true;
        OnigOptionType o = ONIG_OPTION_CAPTURE_GROUP;
        if (c.unicode && !wants_ucp(c))
            o |= ONIG_OPTION_WORD_IS_ASCII | ONIG_OPTION_DIGIT_IS_ASCII | ONIG_OPTION_SPACE_IS_ASCII | ONIG_OPTION_POSIX_IS_ASCII;
        const UChar *s = reinterpret_cast<const UChar *>(pat.data());
        OnigErrorInfo info;
        int r = onig_new(&re, s, s + pat.size(), o, enc, ONIG_SYNTAX_PERL_NG, &info);
        if (r != ONIG_NORMAL) {
            UChar msg[ONIG_MAX_ERROR_MESSAGE_LEN];
            onig_error_code_to_str(msg, r, &info);
            throw Unsupported(reinterpret_cast<char *>(msg));
        }
        region = onig_region_new();
        onig_set_retry_limit_in_match(0);
        onig_set_retry_limit_in_search(0);
    }
    ARENA_INLINE bool search(const char *p, size_t n, size_t pos, OnigRegion *rg) {
        const UChar *s = reinterpret_cast<const UChar *>(p);
        int r = onig_search(re, s, s + n, s + pos, s + n, rg, ONIG_OPTION_NONE);
        if (__builtin_expect(r < ONIG_MISMATCH, 0)) throw Unsupported("match error " + std::to_string(r));
        return r >= 0;
    }
    ARENA_INLINE bool find(const char *p, size_t n, size_t pos, size_t &s, size_t &e) {
        if (!search(p, n, pos, region)) return false;
        s = size_t(region->beg[0]);
        e = size_t(region->end[0]);
        return true;
    }
    ARENA_INLINE bool is_match(const char *p, size_t n) { return search(p, n, 0, nullptr); }
    ARENA_INLINE bool fullmatch(const char *p, size_t n) {
        const UChar *s = reinterpret_cast<const UChar *>(p);
        return onig_match(re, s, s + n, s, nullptr, ONIG_OPTION_MATCH_WHOLE_STRING) >= 0;
    }
    ARENA_INLINE bool find_groups(const char *p, size_t n, size_t pos, size_t &s, size_t &e, int64_t &sum, int64_t &count) {
        if (!search(p, n, pos, region)) return false;
        s = size_t(region->beg[0]);
        e = size_t(region->end[0]);
        for (int g = 1; g < region->num_regs; ++g)
            if (region->beg[g] != ONIG_REGION_NOTPOS) slot(size_t(region->beg[g]), size_t(region->end[g]), sum, count);
        return true;
    }
};

void run(Bench &b) {
    const Case &c = b.c;
    if (c.verb.compare(0, 4, "set_") == 0) throw Unsupported("no set matching with this verb");
    Onig e(c, c.patterns_for.count("oniguruma") ? c.pattern_of("oniguruma") : braced_props(plain_names(dollar_to_z(c.pattern))));
    run_verb(b, e, c.unicode);
}

std::string version() { return std::string("Oniguruma ") + onig_version(); }

Register r("oniguruma", run, version);

}  // namespace
