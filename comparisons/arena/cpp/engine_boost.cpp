// Boost.Regex (header-only, Perl syntax) over bytes. Its UTF-8 support is an
// ICU iterator adapter; a UTF-8 case runs here only when the pattern gives
// the same answers over bytes.
#include <boost/regex.hpp>
#include <boost/version.hpp>

#include "harness.hpp"

using namespace arena;

namespace {

struct Boost {
    boost::regex re;
    boost::cmatch m;

    explicit Boost(const std::string &p) {
        try {
            re.assign(p, boost::regex::perl | boost::regex::optimize | boost::regex::no_mod_m | boost::regex::no_mod_s);
        } catch (const std::exception &e) {
            throw Unsupported(e.what());
        }
    }
    ARENA_INLINE bool search(const char *p, size_t n, size_t pos) {
        auto f = boost::match_default;
        if (pos) f |= boost::match_prev_avail | boost::match_not_bob;
        return boost::regex_search(p + pos, p + n, m, re, f, p);
    }
    ARENA_INLINE bool find(const char *p, size_t n, size_t pos, size_t &s, size_t &e) {
        if (!search(p, n, pos)) return false;
        s = size_t(m[0].first - p);
        e = size_t(m[0].second - p);
        return true;
    }
    ARENA_INLINE bool is_match(const char *p, size_t n) {
        return boost::regex_search(p, p + n, m, re, boost::match_default | boost::match_any);
    }
    ARENA_INLINE bool fullmatch(const char *p, size_t n) { return boost::regex_match(p, p + n, m, re); }
    ARENA_INLINE bool find_groups(const char *p, size_t n, size_t pos, size_t &s, size_t &e, int64_t &sum, int64_t &count) {
        if (!find(p, n, pos, s, e)) return false;
        for (size_t g = 1; g < m.size(); ++g)
            if (m[int(g)].matched) slot(size_t(m[int(g)].first - p), size_t(m[int(g)].second - p), sum, count);
        return true;
    }
};

void run(Bench &b) {
    const Case &c = b.c;
    if (c.verb.compare(0, 4, "set_") == 0) throw Unsupported("no set matching with this verb");
    if (c.unicode && !c.patterns_for.count("boost") && (wants_ucp(c) || !byte_safe(c.pattern)))
        throw Unsupported("UTF-8 needs the ICU adapter, not built");
    Boost e(c.patterns_for.count("boost") ? c.pattern_of("boost") : plain_names(dot_to_class(dollar_to_z(c.pattern))));
    if (c.pattern.find("(?m") != std::string::npos) b.semantics = "^ and $ under (?m) also hold at \\r";
    run_verb(b, e, c.unicode);
}

std::string version() {
    return "Boost.Regex " + std::to_string(BOOST_VERSION / 100000) + "." + std::to_string(BOOST_VERSION / 100 % 1000);
}

Register r("boost", run, version);

}  // namespace
