// RE2: single patterns, and RE2::Set for sets.
#include <re2/re2.h>
#include <re2/set.h>

#include <memory>

#include "harness.hpp"

using namespace arena;

namespace {

RE2::Options opts(const Case &c, int64_t mem) {
    RE2::Options o;
    o.set_log_errors(false);
    o.set_encoding(c.unicode ? RE2::Options::EncodingUTF8 : RE2::Options::EncodingLatin1);
    o.set_max_mem(mem);
    return o;
}

// RE2's \s has no \v (Perl 5.18, PCRE2 and Rust have it).
std::string with_vt(const std::string &p) {
    std::string out;
    bool cls = false;
    for (size_t i = 0; i < p.size(); ++i) {
        char ch = p[i];
        if (ch == '\\' && i + 1 < p.size()) {
            char k = p[++i];
            if (k == 's') out += cls ? "\\s\\v" : "[\\s\\v]";
            else if (k == 'S' && !cls) out += "[^\\s\\v]";
            else { out += ch; out += k; }
            continue;
        }
        if (ch == '[' && !cls) {
            cls = true;
            out += ch;
            if (i + 1 < p.size() && p[i + 1] == '^') out += p[++i];
            if (i + 1 < p.size() && p[i + 1] == ']') out += p[++i];
            continue;
        }
        if (ch == ']') cls = false;
        out += ch;
    }
    return out;
}

struct Re2 {
    RE2 re;
    int groups;
    std::vector<absl::string_view> sub;

    Re2(const std::string &p, const RE2::Options &o) : re(with_vt(p), o) {
        if (!re.ok()) throw Unsupported(re.error());
        groups = re.NumberOfCapturingGroups();
        sub.resize(size_t(groups) + 1);
    }
    ARENA_INLINE bool find(const char *p, size_t n, size_t pos, size_t &s, size_t &e) {
        absl::string_view m;
        if (!re.Match(absl::string_view(p, n), pos, n, RE2::UNANCHORED, &m, 1)) return false;
        s = size_t(m.data() - p);
        e = s + m.size();
        return true;
    }
    ARENA_INLINE bool is_match(const char *p, size_t n) {
        return re.Match(absl::string_view(p, n), 0, n, RE2::UNANCHORED, nullptr, 0);
    }
    ARENA_INLINE bool fullmatch(const char *p, size_t n) {
        return re.Match(absl::string_view(p, n), 0, n, RE2::ANCHOR_BOTH, nullptr, 0);
    }
    ARENA_INLINE bool find_groups(const char *p, size_t n, size_t pos, size_t &s, size_t &e, int64_t &sum, int64_t &count) {
        if (!re.Match(absl::string_view(p, n), pos, n, RE2::UNANCHORED, sub.data(), groups + 1)) return false;
        s = size_t(sub[0].data() - p);
        e = s + sub[0].size();
        for (int g = 1; g <= groups; ++g)
            if (sub[size_t(g)].data()) {
                size_t a = size_t(sub[size_t(g)].data() - p);
                slot(a, a + sub[size_t(g)].size(), sum, count);
            }
        return true;
    }
};

void run(Bench &b) {
    const Case &c = b.c;
    // The default budget (8 MB), and a large one: a big DFA stops flushing its
    // cache with it, while a hopeless one gives up on the DFA later. The
    // faster of the two is reported.
    const RE2::Options o = opts(c, RE2::Options::kDefaultMaxMem), wide = opts(c, int64_t(512) << 20);
    if (c.verb == "set_ids") {
        if (wants_ucp(c)) throw Unsupported("no Unicode \\w \\d \\s \\b");
        // 8 MB is too little for most sets ("out of memory" at run time).
        RE2::Set set(wide, RE2::UNANCHORED);
        for (auto &p : c.patterns) {
            std::string err;
            if (set.Add(with_vt(p), &err) < 0) throw Unsupported(err);
        }
        if (!set.Compile()) throw Unsupported("RE2::Set does not compile");
        std::vector<int> ids;
        b.run([&](const char *p, size_t n) {
            RE2::Set::ErrorInfo ei;
            bool any = set.Match(absl::string_view(p, n), &ids, &ei);
            if (!any && ei.kind != RE2::Set::kNoError) throw Unsupported("RE2::Set gave up");
            return any ? int64_t(ids.size()) : int64_t(0);
        }, "RE2::Set");
        std::vector<std::unique_ptr<RE2>> each;
        for (auto &p : c.patterns) each.push_back(std::make_unique<RE2>(with_vt(p), o));
        b.run([&](const char *p, size_t n) {
            int64_t k = 0;
            for (auto &x : each) k += x->Match(absl::string_view(p, n), 0, n, RE2::UNANCHORED, nullptr, 0);
            return k;
        }, "one RE2 after another");
        return;
    }
    if (c.verb == "set_count") throw Unsupported("RE2::Set reports ids, not ends");
    const std::string &pat = c.pattern_of("re2");
    if (wants_ucp(c) && !c.patterns_for.count("re2") && has_perl_class(pat))
        throw Unsupported("no Unicode \\w \\d \\s \\b");
    Re2 e(pat, o);
    run_verb(b, e, c.unicode);
    Re2 w(pat, wide);
    run_verb(b, w, c.unicode, "max_mem 512 MB");
}

std::string version() { return "RE2 " ARENA_RE2_TAG ", Abseil " ARENA_ABSEIL_TAG; }

Register r("re2", run, version);

}  // namespace
