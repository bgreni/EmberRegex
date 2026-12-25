#include "harness.hpp"

#include <algorithm>
#include <fstream>
#include <sstream>
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>

namespace arena {

Options options;

std::vector<Engine> &engines() {
    static std::vector<Engine> v;
    return v;
}

// ---------------------------------------------------------------- JSON

namespace {

struct Json {
    enum Kind { null, boolean, number, string, array, object } kind = null;
    bool b = false;
    int64_t i = 0;
    std::string s;
    std::vector<Json> a;            // elements, or the values of an object
    std::vector<std::string> keys;  // of an object
    const Json *get(const char *key) const {
        for (size_t k = 0; k < keys.size(); ++k)
            if (keys[k] == key) return &a[k];
        return nullptr;
    }
};

struct Parser {
    const char *p, *end;
    [[noreturn]] void fail(const char *what) { throw std::runtime_error(std::string("bad JSON: ") + what); }
    void ws() {
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) ++p;
    }
    unsigned hex4() {
        if (end - p < 4) fail("\\u");
        unsigned v = unsigned(strtoul(std::string(p, 4).c_str(), nullptr, 16));
        p += 4;
        return v;
    }
    static void utf8(std::string &out, unsigned c) {
        if (c < 0x80) out += char(c);
        else if (c < 0x800) { out += char(0xC0 | c >> 6); out += char(0x80 | (c & 63)); }
        else if (c < 0x10000) { out += char(0xE0 | c >> 12); out += char(0x80 | (c >> 6 & 63)); out += char(0x80 | (c & 63)); }
        else { out += char(0xF0 | c >> 18); out += char(0x80 | (c >> 12 & 63)); out += char(0x80 | (c >> 6 & 63)); out += char(0x80 | (c & 63)); }
    }
    std::string str() {
        if (p >= end || *p != '"') fail("string");
        ++p;
        std::string out;
        while (p < end && *p != '"') {
            if (*p != '\\') { out += *p++; continue; }
            if (++p >= end) fail("escape");
            char c = *p++;
            switch (c) {
                case 'n': out += '\n'; break;
                case 't': out += '\t'; break;
                case 'r': out += '\r'; break;
                case 'b': out += '\b'; break;
                case 'f': out += '\f'; break;
                case 'u': {
                    unsigned v = hex4();
                    if (v >= 0xD800 && v < 0xDC00 && end - p >= 6 && p[0] == '\\' && p[1] == 'u') {
                        p += 2;
                        v = 0x10000 + ((v - 0xD800) << 10) + (hex4() - 0xDC00);
                    }
                    utf8(out, v);
                    break;
                }
                default: out += c;
            }
        }
        if (p >= end) fail("unterminated string");
        ++p;
        return out;
    }
    Json value() {
        ws();
        Json v;
        if (p >= end) fail("end of line");
        if (*p == '"') { v.kind = Json::string; v.s = str(); }
        else if (*p == '{') {
            v.kind = Json::object;
            ++p; ws();
            while (p < end && *p != '}') {
                ws();
                std::string k = str();
                ws();
                if (p >= end || *p++ != ':') fail("':'");
                v.keys.push_back(std::move(k));
                v.a.push_back(value());
                ws();
                if (p < end && *p == ',') ++p;
            }
            if (p >= end) fail("'}'");
            ++p;
        } else if (*p == '[') {
            v.kind = Json::array;
            ++p; ws();
            while (p < end && *p != ']') {
                v.a.push_back(value());
                ws();
                if (p < end && *p == ',') ++p;
                ws();
            }
            if (p >= end) fail("']'");
            ++p;
        } else if (!strncmp(p, "true", 4)) { v.kind = Json::boolean; v.b = true; p += 4; }
        else if (!strncmp(p, "false", 5)) { v.kind = Json::boolean; p += 5; }
        else if (!strncmp(p, "null", 4)) { p += 4; }
        else {
            char *q;
            v.kind = Json::number;
            v.i = strtoll(p, &q, 10);
            if (q == p) fail("value");
            p = q;
            while (p < end && strchr("0123456789.eE+-", *p)) ++p;
        }
        return v;
    }
};

std::string read_file(const std::string &path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot read " + path);
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

std::string one_line(std::string s) {
    for (char &c : s)
        if (c == '\n' || c == '\t' || c == '\r') c = ' ';
    if (s.size() > 300) s.resize(300);
    return s;
}

}  // namespace

std::vector<Case> load_cases(const std::string &path) {
    std::string text = read_file(path);
    std::vector<Case> out;
    size_t at = 0;
    while (at < text.size()) {
        size_t nl = text.find('\n', at);
        if (nl == std::string::npos) nl = text.size();
        std::string line = text.substr(at, nl - at);
        at = nl + 1;
        if (line.find_first_not_of(" \t\r") == std::string::npos) continue;
        Parser ps{line.data(), line.data() + line.size()};
        Json j = ps.value();
        Case c;
        auto text_of = [&](const char *k, std::string &to) {
            if (auto v = j.get(k); v && v->kind == Json::string) to = v->s;
        };
        text_of("name", c.name);
        text_of("group", c.group);
        text_of("verb", c.verb);
        text_of("pattern", c.pattern);
        text_of("hay", c.hay);
        text_of("note", c.note);
        if (auto v = j.get("unicode")) c.unicode = v->b;
        if (auto v = j.get("expect"); v && v->kind == Json::number) c.has_expect = true, c.expect = v->i;
        if (auto v = j.get("patterns"))
            for (auto &x : v->a) c.patterns.push_back(x.s);
        if (auto v = j.get("patterns_for"))
            for (size_t k = 0; k < v->keys.size(); ++k) c.patterns_for[v->keys[k]] = v->a[k].s;
        if (auto v = j.get("skip"))
            for (size_t k = 0; k < v->keys.size(); ++k) c.skip[v->keys[k]] = v->a[k].s;
        out.push_back(std::move(c));
    }
    return out;
}

// ---------------------------------------------------------------- main

namespace {

void print_row(const char *engine, const std::string &name, const std::string &ns, const std::string &result,
               const std::string &note) {
    printf("%s\t%s\t%s\t%s\t%s\n", engine, name.c_str(), ns.c_str(), result.c_str(), one_line(note).c_str());
    fflush(stdout);
}

void report(const Engine &e, const Bench &b, const std::string &more) {
    const Case &c = b.c;
    if (!b.ok && !b.semantics.empty())
        return print_row(e.name, c.name, "", "",
                         "unsupported: " + b.semantics + " (answers " + std::to_string(b.result) + ", expected " +
                             std::to_string(c.expect) + ")");
    char ns[64];
    snprintf(ns, sizeof ns, "%.3f", b.best_ns);
    std::string note = b.label + more;
    if (!b.ok) note = "MISMATCH expected " + std::to_string(c.expect) + (note.empty() ? "" : "; " + note);
    print_row(e.name, c.name, ns, std::to_string(b.result), note);
}

// The time is up while a second way to answer is tried: the first one counts.
const Engine *alarm_engine;
const Bench *alarm_bench;
void on_alarm(int) {
    if (alarm_bench && alarm_bench->done) {
        report(*alarm_engine, *alarm_bench, " (a second way timed out)");
        _exit(0);
    }
    signal(SIGALRM, SIG_DFL);
    raise(SIGALRM);
}

// Runs in a child process: a crash, a stack overflow or a timeout of one
// engine on one case costs that row only.
void one_case(const Engine &e, const Case &c, const std::string &dir) {
    std::string data;
    std::string path = c.hay.empty() || c.hay[0] == '/' ? c.hay : dir + c.hay;
    data = read_file(path);
    // 64-byte aligned, and zero bytes behind it for the engines that want a
    // terminator.
    char *buf = static_cast<char *>(aligned_alloc(64, (data.size() + 64 + 127) / 64 * 64));
    memcpy(buf, data.data(), data.size());
    memset(buf + data.size(), 0, 64);
    Bench b(c, buf, data.size());
    alarm_engine = &e;
    alarm_bench = &b;
    signal(SIGALRM, on_alarm);
    try {
        e.fn(b);
        if (!b.done) throw Unsupported("nothing ran");
    } catch (const Unsupported &u) {
        if (!b.done) return print_row(e.name, c.name, "", "", std::string("unsupported: ") + u.what());
    } catch (const std::exception &u) {
        if (!b.done) return print_row(e.name, c.name, "", "", std::string("unsupported: ") + u.what());
    }
    alarm_bench = nullptr;
    report(e, b, "");
}

}  // namespace

int main_loop(int argc, char **argv) {
    std::string file, engine;
    std::vector<std::string> filters;
    bool list = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> const char * {
            if (i + 1 >= argc) {
                fprintf(stderr, "%s needs a value\n", a.c_str());
                exit(2);
            }
            return argv[++i];
        };
        if (a == "--engine") engine = next();
        else if (a == "--filter") filters.push_back(next());
        else if (a == "--min-ms") options.min_ms = atof(next());
        else if (a == "--reps") options.reps = std::max(1, atoi(next()));
        else if (a == "--timeout") options.timeout_s = atoi(next());
        else if (a == "--reuse-output") options.reuse_output = true;
        else if (a == "--list") list = true;
        else if (a[0] == '-') { fprintf(stderr, "unknown option %s\n", a.c_str()); return 2; }
        else file = a;
    }
    if (list) {
        for (auto &e : engines())
            if (strcmp(e.name, "null")) printf("%s\t%s\n", e.name, e.version().c_str());
        return 0;
    }
    const Engine *eng = nullptr;
    for (auto &e : engines())
        if (engine == e.name) eng = &e;
    if (!eng || file.empty()) {
        fprintf(stderr, "usage: %s cases.jsonl --engine <name> [--filter s] [--min-ms 200] [--reps 7] [--timeout 40]"
                        " [--reuse-output] | --list\n", argv[0]);
        return 2;
    }
    std::string dir;
    if (size_t k = file.rfind('/'); k != std::string::npos) dir = file.substr(0, k + 1);
    std::string base = std::string(engine, 0, engine.find('-'));  // ctre-clang -> ctre
    for (auto &c : load_cases(file)) {
        if (!filters.empty() && std::none_of(filters.begin(), filters.end(), [&](auto &f) {
                return c.name.find(f) != std::string::npos;
            })) continue;
        auto sk = c.skip.find(engine);
        if (sk == c.skip.end()) sk = c.skip.find(base);
        if (sk != c.skip.end()) {
            print_row(eng->name, c.name, "", "", "unsupported: " + sk->second);
            continue;
        }
        fflush(stdout);
        pid_t pid = fork();
        if (pid == 0) {
            alarm(unsigned(options.timeout_s));
            try {
                one_case(*eng, c, dir);
            } catch (const std::exception &e) {
                print_row(eng->name, c.name, "", "", std::string("error: ") + e.what());
            }
            fflush(stdout);
            _exit(0);
        }
        int st = 0;
        waitpid(pid, &st, 0);
        if (WIFSIGNALED(st)) {
            int sig = WTERMSIG(st);
            print_row(eng->name, c.name, "", "",
                      sig == SIGALRM ? "error: timeout after " + std::to_string(options.timeout_s) + " s"
                                     : std::string("error: crashed (") + strsignal(sig) + ")");
        }
    }
    return 0;
}

// ---------------------------------------------------------------- pattern questions

namespace {

// Calls f(offset, length, in_class) for each token of the pattern: an escape
// (\x, \x{..}, \p{..}, \xHH), one UTF-8 character, or one ASCII byte.
template <class F> void tokens(const std::string &p, F f) {
    bool cls = false;
    size_t start = 0;
    for (size_t i = 0; i < p.size();) {
        size_t n = 1;
        unsigned char ch = static_cast<unsigned char>(p[i]);
        if (ch == '\\' && i + 1 < p.size()) {
            n = 2;
            char k = p[i + 1];
            if (strchr("pPxuUkgbB", k) && i + 2 < p.size() && p[i + 2] == '{') {
                size_t q = p.find('}', i);
                if (q != std::string::npos) n = q - i + 1;
            } else if (k == 'x') n = 4;
            else if (k == 'p' || k == 'P') n = 3;
        } else if (ch >= 0xC0) {
            while (i + n < p.size() && (static_cast<unsigned char>(p[i + n]) & 0xC0) == 0x80) ++n;
        }
        n = std::min(n, p.size() - i);
        bool was = cls;
        if (n == 1 && ch == '[') {
            if (!cls) { cls = true; start = i; }
            else if (i + 1 < p.size() && p[i + 1] == ':') {
                size_t q = p.find(":]", i + 2);
                if (q != std::string::npos) n = q + 2 - i;
            }
        } else if (n == 1 && ch == ']' && cls && i > start + 1 && !(i == start + 2 && p[start + 1] == '^')) {
            cls = false;
        }
        f(i, n, was);
        i += n;
    }
}

bool turns_on(const std::string &p, char flag) {
    bool on = false;
    tokens(p, [&](size_t i, size_t, bool cls) {
        if (cls || p[i] != '(' || i + 2 >= p.size() || p[i + 1] != '?') return;
        for (size_t k = i + 2; k < p.size() && isalpha(static_cast<unsigned char>(p[k])); ++k) {
            if (p[k] == 'P') break;
            if (p[k] == flag) on = true;
        }
    });
    return on;
}

}  // namespace

bool wants_ucp(const Case &c) {
    if (!c.unicode) return false;
    if (has_perl_class(c.pattern)) return true;
    for (auto &p : c.patterns)
        if (has_perl_class(p)) return true;
    return false;
}

bool has_perl_class(const std::string &p) {
    bool yes = false;
    tokens(p, [&](size_t i, size_t n, bool cls) {
        if (n == 2 && p[i] == '\\' && strchr("wWdDsSbB", p[i + 1])) yes = true;
        if (cls && n > 2 && p[i] == '[') yes = true;
    });
    return yes;
}

bool literal_of(const std::string &p, std::string &out) {
    out.clear();
    bool ok = !p.empty();
    tokens(p, [&](size_t i, size_t n, bool cls) {
        if (cls) { ok = false; return; }
        if (p[i] == '\\') {
            if (n == 4 && p[i + 1] == 'x') out += char(strtoul(p.substr(i + 2, 2).c_str(), nullptr, 16));
            else if (n == 2 && ispunct(static_cast<unsigned char>(p[i + 1]))) out += p[i + 1];
            else if (n == 2 && p[i + 1] == 'n') out += '\n';
            else if (n == 2 && p[i + 1] == 't') out += '\t';
            else if (n == 2 && p[i + 1] == 'r') out += '\r';
            else ok = false;
        } else if (n == 1 && strchr("[](){}.*+?^$|", p[i])) {
            ok = false;
        } else {
            out.append(p, i, n);
        }
    });
    return ok;
}

bool byte_safe(const std::string &p) {
    bool safe = true, prev_wide = false;
    const bool ci = turns_on(p, 'i');
    tokens(p, [&](size_t i, size_t n, bool cls) {
        unsigned char c = static_cast<unsigned char>(p[i]);
        bool wide = c >= 0x80;
        if (wide && (cls || ci)) safe = false;
        // Folding pairs k and s with U+212A and U+017F in UTF-8 mode.
        if (ci && n == 1 && strchr("kKsS", char(c))) safe = false;
        if (ci && cls) safe = false;
        if (!cls && n == 1 && prev_wide && strchr("*+?{", char(c))) safe = false;
        if (!cls && c == '.') safe = false;
        if (c == '^' && cls && p[i - 1] == '[') safe = false;
        if (c == '\\') {
            char k = p[i + 1];
            if (strchr("WDSBpPXRCNVHu", k)) safe = false;
            if (k == 'x' && (n > 4 || strtoul(p.substr(i + 2, 2).c_str(), nullptr, 16) >= 0x80)) safe = false;
        }
        if (cls && n > 2 && c == '[' && p[i + 2] == '^') safe = false;
        // A lookaround is as safe as its body; an empty alternative or loop
        // could stop inside a character, which `next_pos` prevents.
        prev_wide = wide;
    });
    return safe;
}

std::string dollar_to_z(const std::string &p) {
    if (turns_on(p, 'm')) return p;
    std::string out;
    tokens(p, [&](size_t i, size_t n, bool cls) {
        if (!cls && n == 1 && p[i] == '$') out += "\\z";
        else out.append(p, i, n);
    });
    return out;
}

std::string dot_to_class(const std::string &p) {
    if (turns_on(p, 's')) return p;
    std::string out;
    tokens(p, [&](size_t i, size_t n, bool cls) {
        if (!cls && n == 1 && p[i] == '.') out += "[^\\n]";
        else out.append(p, i, n);
    });
    return out;
}

std::string braced_props(const std::string &p) {
    std::string out;
    tokens(p, [&](size_t i, size_t n, bool) {
        if (n == 3 && p[i] == '\\' && (p[i + 1] == 'p' || p[i + 1] == 'P')) out += {'\\', p[i + 1], '{', p[i + 2], '}'};
        else out.append(p, i, n);
    });
    return out;
}

std::string plain_names(const std::string &p) {
    std::string out;
    size_t skip_at = std::string::npos;
    tokens(p, [&](size_t i, size_t n, bool cls) {
        if (i == skip_at) return;
        if (!cls && p[i] == '(' && p.compare(i, 4, "(?P<") == 0) skip_at = i + 2;
        out.append(p, i, n);
    });
    return out;
}

std::string split_flags(const std::string &p, bool &i, bool &m, bool &s, bool &x) {
    std::string r = p;
    while (r.compare(0, 2, "(?") == 0) {
        size_t k = 2;
        while (k < r.size() && strchr("imsxu", r[k])) ++k;
        if (k >= r.size() || r[k] != ')' || k == 2) break;
        for (size_t q = 2; q < k; ++q) {
            if (r[q] == 'i') i = true;
            if (r[q] == 'm') m = true;
            if (r[q] == 's') s = true;
            if (r[q] == 'x') x = true;
        }
        r.erase(0, k + 1);
    }
    return r;
}

}  // namespace arena
