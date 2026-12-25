// RE/flex (reflex::Pattern + reflex::Matcher, the library under ugrep): a DFA
// with SIMD skipping. Its matches are leftmost-LONGEST, so a pattern whose
// leftmost-first answer differs is reported as unsupported; `find` keeps no
// inner groups.
#include <reflex/input.h>
#include <reflex/matcher.h>
#include <reflex/pattern.h>

#include "harness.hpp"

using namespace arena;

namespace {

void run(Bench &b) {
    const Case &c = b.c;
    const std::string &v = c.verb;
    if (v.compare(0, 4, "set_") == 0) throw Unsupported("no set matching with this verb");
    if (v == "captures" || v == "count_captures") throw Unsupported("no inner capture groups");
    if (wants_ucp(c) && has_perl_class(c.pattern)) throw Unsupported("other sets for Unicode \\w \\d \\s \\b");
    if (c.unicode && has_perl_class(c.pattern) && !c.patterns_for.count("reflex") && !byte_safe(c.pattern))
        throw Unsupported("cannot mix ASCII \\w \\d \\s \\b with UTF-8 classes");
    std::string pat = c.patterns_for.count("reflex") ? c.pattern_of("reflex") : plain_names(dollar_to_z(c.pattern));
    bool i = false, m = false, s = false, x = false;
    pat = split_flags(pat, i, m, s, x);
    // Names mean nothing to a matcher without groups.
    for (size_t k; (k = pat.find("(?<")) != std::string::npos && pat[k + 3] != '=' && pat[k + 3] != '!';) {
        size_t q = pat.find('>', k);
        if (q == std::string::npos) break;
        pat.erase(k + 1, q - k);
    }
    reflex::convert_flag_type f = reflex::convert_flag::none;
    if (c.unicode && !byte_safe(c.pattern)) f |= reflex::convert_flag::unicode;
    if (i) f |= reflex::convert_flag::anycase;
    if (m) f |= reflex::convert_flag::multiline;
    if (s) f |= reflex::convert_flag::dotall;
    if (x) f |= reflex::convert_flag::freespace;
    b.semantics = "matches leftmost-longest, or reads this syntax differently";
    // find() of 6.5.0 never matches behind \\A or a (?m)-less ^; its scan(),
    // the match at the start of the input, does the same work.
    if (!m && (v == "search" || v == "is_match") && pat.size() > 1 && pat[0] == '^' && pat.find('|') == std::string::npos) {
        reflex::Pattern head(reflex::Matcher::convert(pat.substr(1), f, nullptr), "r");
        reflex::Matcher at(&head);
        const bool span = v == "search";
        b.run([&](const char *p, size_t n) {
            at.buffer(const_cast<char *>(p), n + 1);
            const bool hit = at.scan() != 0;
            return span ? (hit ? int64_t(at.size()) : int64_t(-1)) : int64_t(hit);
        }, "scan()");
        return;
    }
    reflex::Pattern pattern(reflex::Matcher::convert(pat, f, nullptr), "r");
    reflex::Matcher mt(&pattern);
    auto start = [&](const char *p, size_t n) ARENA_INLINE { mt.buffer(const_cast<char *>(p), n + 1); };
    if (v == "is_match") {
        b.run([&](const char *p, size_t n) { start(p, n); return int64_t(mt.find() != 0); });
    } else if (v == "fullmatch") {
        b.run([&](const char *p, size_t n) { start(p, n); return int64_t(mt.matches() != 0); });
    } else if (v == "search") {
        b.run([&](const char *p, size_t n) {
            start(p, n);
            return mt.find() ? int64_t(mt.first()) * kStart + int64_t(mt.first() + mt.size()) : int64_t(-1);
        });
    } else if (v == "count") {
        b.run([&](const char *p, size_t n) { start(p, n); int64_t k = 0; while (mt.find()) ++k; return k; });
    } else if (v == "spans") {
        b.run([&](const char *p, size_t n) { start(p, n); int64_t k = 0; while (mt.find()) k += int64_t(mt.size()); return k; });
    } else if (v == "replace") {
        std::string keep;
        b.run([&](const char *p, size_t n) {
            std::string fresh;
            std::string &out = options.reuse_output ? keep : fresh;
            out.clear();
            out.reserve(n + 16);
            size_t from = 0;
            start(p, n);
            while (mt.find()) {
                out.append(p + from, mt.first() - from);
                out.append("<>", 2);
                from = mt.first() + mt.size();
            }
            out.append(p + from, n - from);
            consume(out);
            return int64_t(out.size());
        });
    } else if (v == "split") {
        b.run([&](const char *p, size_t n) {
            size_t from = 0;
            int64_t k = 0;
            start(p, n);
            auto piece = [&](size_t s, size_t t) ARENA_INLINE {
                const char *d = p + s;
                size_t len = t - s;
                asm volatile("" : : "r"(d), "r"(len));
                ++k;
            };
            while (mt.find()) {
                piece(from, mt.first());
                from = mt.first() + mt.size();
            }
            piece(from, n);
            return k;
        });
    } else {
        throw Unsupported("verb " + v);
    }
}

std::string version() { return "RE/flex " ARENA_REFLEX_TAG; }

Register r("reflex", run, version);

}  // namespace
