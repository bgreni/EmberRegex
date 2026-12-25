// CTRE: the patterns are compiled into this binary by build_cpp.py, one
// generated unit per case; this engine looks the case up by name.
#include <string.h>

#include "ctre_prelude.hpp"

namespace arena {

std::vector<CtreCase> &ctre_cases() {
    static std::vector<CtreCase> v;
    return v;
}

struct CtreError {
    const char *name, *message;
};
extern const CtreError ctre_errors[];

static void run(Bench &b) {
    for (const CtreError *e = ctre_errors; e->name; ++e)
        if (b.c.name == e->name) throw Unsupported(e->message);
    for (auto &c : ctre_cases())
        if (b.c.name == c.name) {
            if (b.c.verb != c.verb || b.c.pattern_of("ctre") != c.pattern)
                throw Unsupported("STALE BUILD, the case changed: run build_cpp.py ctre");
            return c.fn(b);
        }
    throw Unsupported("STALE BUILD, no such case: run build_cpp.py ctre");
}

static std::string version() {
#ifdef __clang__
    return "CTRE " ARENA_CTRE_TAG ", clang " __clang_version__;
#else
    return "CTRE " ARENA_CTRE_TAG ", gcc " __VERSION__;
#endif
}

static Register r(ARENA_CTRE_ENGINE, run, version);

}  // namespace arena
