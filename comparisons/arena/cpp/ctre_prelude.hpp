// What every generated CTRE unit includes (as a precompiled header).
#pragma once
#include <ctre-unicode.hpp>

#include "harness.hpp"

namespace arena {

struct CtreCase {
    const char *name, *verb, *pattern;
    EngineFn fn;
};
std::vector<CtreCase> &ctre_cases();
struct CtreRegister {
    CtreRegister(CtreCase c) { ctre_cases().push_back(c); }
};

// How a subject is walked: plain bytes, unsigned bytes (a pattern that names
// bytes from 0x80 on) or CTRE's UTF-8 iterator over char8_t.
struct Bytes {
    using ptr = const char *;
    ARENA_INLINE static ptr at(const char *p, const char *) { return p; }
    ARENA_INLINE static ptr end(const char *e) { return e; }
    ARENA_INLINE static size_t off(ptr q, const char *p) { return size_t(q - p); }
};
struct UBytes {
    using ptr = const unsigned char *;
    ARENA_INLINE static ptr at(const char *p, const char *) { return reinterpret_cast<ptr>(p); }
    ARENA_INLINE static ptr end(const char *e) { return reinterpret_cast<ptr>(e); }
    ARENA_INLINE static size_t off(ptr q, const char *p) { return size_t(q - reinterpret_cast<ptr>(p)); }
};
struct Utf8 {
    using ptr = const char8_t *;
    ARENA_INLINE static ctre::utf8_iterator at(const char *p, const char *e) {
        return ctre::utf8_iterator{reinterpret_cast<ptr>(p), reinterpret_cast<ptr>(e)};
    }
    ARENA_INLINE static ctre::utf8_iterator::sentinel end(const char *) { return {}; }
    ARENA_INLINE static size_t off(ptr q, const char *p) { return size_t(q - reinterpret_cast<ptr>(p)); }
};

// `Search` is the type of ctre::search<...> (or ctre::multiline_search<...>)
// and `Match` that of ctre::match<...>. find() is what CTRE's own search_all
// iterator does for its next match: the same search with the subject's real
// beginning passed along.
template <class Search, class Match, class In> struct Ctre {
    ARENA_INLINE static auto exec(const char *p, size_t n, size_t pos) {
        return Search::template exec_with_result_iterator<typename In::ptr>(In::at(p, p + n), In::at(p + pos, p + n), In::end(p + n));
    }
    ARENA_INLINE bool find(const char *p, size_t n, size_t pos, size_t &s, size_t &e) {
        auto m = exec(p, n, pos);
        if (!m) return false;
        s = In::off(m.template get<0>().begin(), p);
        e = In::off(m.template get<0>().end(), p);
        return true;
    }
    ARENA_INLINE bool is_match(const char *p, size_t n) { return bool(exec(p, n, 0)); }
    ARENA_INLINE bool fullmatch(const char *p, size_t n) {
        return bool(Match::template exec_with_result_iterator<typename In::ptr>(In::at(p, p + n), In::end(p + n)));
    }
    template <size_t... G>
    ARENA_INLINE static void slots(const auto &m, const char *p, int64_t &sum, int64_t &count, std::index_sequence<G...>) {
        ((m.template get<G + 1>() ? slot(In::off(m.template get<G + 1>().begin(), p), In::off(m.template get<G + 1>().end(), p), sum, count)
                                  : void()), ...);
    }
    ARENA_INLINE bool find_groups(const char *p, size_t n, size_t pos, size_t &s, size_t &e, int64_t &sum, int64_t &count) {
        auto m = exec(p, n, pos);
        if (!m) return false;
        s = In::off(m.template get<0>().begin(), p);
        e = In::off(m.template get<0>().end(), p);
        slots(m, p, sum, count, std::make_index_sequence<decltype(m)::count() - 1>{});
        return true;
    }
};

}  // namespace arena
