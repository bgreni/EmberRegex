// std::regex of libstdc++, ECMAScript grammar, over bytes.
#include <regex>

#include "harness.hpp"

using namespace arena;

namespace {

struct Std {
    std::regex re;
    std::cmatch m;

    Std(const std::string &p, bool icase, bool multi) {
        auto f = std::regex::ECMAScript | std::regex::optimize;
        if (icase) f |= std::regex::icase;
        if (multi) f |= std::regex::multiline;
        try {
            re.assign(p, f);
        } catch (const std::exception &e) {
            throw Unsupported(e.what());
        }
    }
    ARENA_INLINE bool find(const char *p, size_t n, size_t pos, size_t &s, size_t &e) {
        auto f = pos ? std::regex_constants::match_prev_avail : std::regex_constants::match_default;
        if (!std::regex_search(p + pos, p + n, m, re, f)) return false;
        s = size_t(m[0].first - p);
        e = size_t(m[0].second - p);
        return true;
    }
    ARENA_INLINE bool is_match(const char *p, size_t n) {
        return std::regex_search(p, p + n, re, std::regex_constants::match_any);
    }
    ARENA_INLINE bool fullmatch(const char *p, size_t n) { return std::regex_match(p, p + n, re); }
    ARENA_INLINE bool find_groups(const char *p, size_t n, size_t pos, size_t &s, size_t &e, int64_t &sum, int64_t &count) {
        if (!find(p, n, pos, s, e)) return false;
        for (size_t g = 1; g < m.size(); ++g)
            if (m[g].matched) slot(size_t(m[g].first - p), size_t(m[g].second - p), sum, count);
        return true;
    }
};

void run(Bench &b) {
    const Case &c = b.c;
    if (c.verb.compare(0, 4, "set_") == 0) throw Unsupported("no set matching");
    if (c.unicode && !byte_safe(c.pattern)) throw Unsupported("no UTF-8");
    bool i = false, m = false, s = false, x = false;
    std::string p = split_flags(c.pattern_of("std"), i, m, s, x);
    if (s || x) throw Unsupported("no (?s) or (?x)");
    b.semantics = "ECMAScript syntax reads this pattern differently";
    Std e(dot_to_class(p), i, m);
    run_verb(b, e, c.unicode);
}

std::string version() { return "std::regex of libstdc++ " + std::to_string(__GLIBCXX__); }

Register r("std", run, version);

}  // namespace
