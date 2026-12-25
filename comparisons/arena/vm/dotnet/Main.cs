// Arena runner for .NET: `dotnet` (the best of the next three), or one of
// `dotnet-compiled` (RegexOptions.Compiled), `dotnet-gen` (source generator),
// `dotnet-nb` (NonBacktracking); `resharp-net` = the Resharp package.
//
//   arena-dotnet cases.jsonl --engine dotnet [--filter S] [--min-ms 200] [--reps 7]
//   arena-dotnet cases.jsonl... --emit FILE   writes the [GeneratedRegex] source
//
// Haystacks are decoded to string before timing (Latin-1 for byte cases).
// Offsets become byte offsets in a separate, untimed run.
using System.Diagnostics;
using System.Globalization;
using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;

namespace Arena;

/// Run a verb n times, the last result.
delegate long Loop(string s, int n);

static partial class Program
{
    const long M = 1000003;
    const string Rep = "<>";
    static long sink;

    // Patterns.g.cs adds to this.
    static readonly Dictionary<string, Func<Regex>> Generated = new();
    static partial void AddGenerated();

    static bool Ordinary(ValueMatch m, ref int last)
    {
        // An empty match right behind the previous match is dropped (Rust).
        if (m.Length == 0 && m.Index == last) return false;
        last = m.Index + m.Length;
        return true;
    }

    static Loop Make(string verb, Regex re, string sample)
    {
        bool empty = false;
        foreach (var m in re.EnumerateMatches(sample)) if (m.Length == 0) { empty = true; break; }
        switch (verb)
        {
            case "is_match":
            case "fullmatch":
                return (s, n) => { long r = 0; for (int i = 0; i < n; i++) sink = r = re.IsMatch(s.AsSpan()) ? 1 : 0; return r; };
            case "search":
                return (s, n) =>
                {
                    long r = 0;
                    for (int i = 0; i < n; i++)
                    {
                        var e = re.EnumerateMatches(s.AsSpan());
                        sink = r = e.MoveNext() ? e.Current.Index * M + e.Current.Index + e.Current.Length : -1;
                    }
                    return r;
                };
            case "captures":
                return (s, n) =>
                {
                    long r = 0;
                    for (int i = 0; i < n; i++)
                    {
                        var m = re.Match(s);
                        r = -1;
                        if (m.Success)
                        {
                            r = 0;
                            var g = m.Groups;
                            for (int k = 1; k < g.Count; k++) { var x = g[k]; if (x.Success) r += (x.Index + 1L) * 31 + x.Index + x.Length; }
                        }
                        sink = r;
                    }
                    return r;
                };
            case "count":
                if (!empty) return (s, n) => { long r = 0; for (int i = 0; i < n; i++) sink = r = re.Count(s.AsSpan()); return r; };
                return (s, n) =>
                {
                    long r = 0;
                    for (int i = 0; i < n; i++) { r = 0; int last = -1; foreach (var m in re.EnumerateMatches(s.AsSpan())) if (Ordinary(m, ref last)) r++; sink = r; }
                    return r;
                };
            case "spans":
                return (s, n) =>
                {
                    long r = 0;
                    for (int i = 0; i < n; i++) { r = 0; foreach (var m in re.EnumerateMatches(s.AsSpan())) r += m.Length; sink = r; }
                    return r;
                };
            case "count_captures":
                return (s, n) =>
                {
                    long r = 0;
                    for (int i = 0; i < n; i++)
                    {
                        r = 0;
                        int last = -1;
                        for (var m = re.Match(s); m.Success; m = m.NextMatch())
                        {
                            if (m.Length == 0 && m.Index == last) continue;
                            last = m.Index + m.Length;
                            var g = m.Groups;
                            for (int k = 0; k < g.Count; k++) if (g[k].Success) r++;
                        }
                        sink = r;
                    }
                    return r;
                };
            case "replace":
                if (!empty) return (s, n) => { long r = 0; for (int i = 0; i < n; i++) sink = r = re.Replace(s, Rep).Length; return r; };
                return (s, n) =>
                {
                    long r = 0;
                    for (int i = 0; i < n; i++)
                    {
                        var o = new StringBuilder(s.Length);
                        int at = 0, last = -1;
                        foreach (var m in re.EnumerateMatches(s.AsSpan()))
                        {
                            if (!Ordinary(m, ref last)) continue;
                            o.Append(s, at, m.Index - at).Append(Rep);
                            at = m.Index + m.Length;
                        }
                        sink = r = o.Append(s, at, s.Length - at).ToString().Length;
                    }
                    return r;
                };
            case "split":
                return (s, n) =>
                {
                    long r = 0;
                    for (int i = 0; i < n; i++)
                    {
                        r = 1;
                        int at = 0, last = -1;
                        foreach (var m in re.EnumerateMatches(s.AsSpan()))
                        {
                            if (!Ordinary(m, ref last)) continue;
                            piece = s.AsSpan(at, m.Index - at).Length;
                            at = m.Index + m.Length;
                            r++;
                        }
                        piece = s.AsSpan(at).Length;
                        sink = r;
                    }
                    return r;
                };
        }
        throw new Exception(verb.StartsWith("set_") ? "no pattern sets" : "verb " + verb);
    }

    static int piece;

    static Loop MakeResharp(string verb, Resharp.Regex re) => verb switch
    {
        "is_match" or "fullmatch" => (s, n) => { long r = 0; for (int i = 0; i < n; i++) sink = r = re.IsMatch(s) ? 1 : 0; return r; },
        "count" => (s, n) => { long r = 0; for (int i = 0; i < n; i++) sink = r = re.Count(s); return r; },
        "search" => (s, n) =>
        {
            long r = 0;
            for (int i = 0; i < n; i++)
            {
                r = -1;
                using var v = re.ValueMatches(s);
                foreach (var m in v) { r = m.Index * M + m.Index + m.Length; break; }
                sink = r;
            }
            return r;
        },
        "spans" => (s, n) =>
        {
            long r = 0;
            for (int i = 0; i < n; i++) { r = 0; using var v = re.ValueMatches(s); foreach (var m in v) r += m.Length; sink = r; }
            return r;
        },
        "split" => (s, n) =>
        {
            long r = 0;
            for (int i = 0; i < n; i++)
            {
                r = 1;
                int at = 0;
                using var v = re.ValueMatches(s);
                foreach (var m in v) { piece = s.AsSpan(at, m.Index - at).Length; at = m.Index + m.Length; r++; }
                sink = r;
            }
            return r;
        },
        "replace" => (s, n) => { long r = 0; for (int i = 0; i < n; i++) sink = r = re.Replace(s, Rep).Length; return r; },
        _ => throw new Exception("RE# has no " + verb),
    };

    static double Batch(Loop f, string s, int n)
    {
        long t = Stopwatch.GetTimestamp();
        f(s, n);
        return Stopwatch.GetElapsedTime(t).TotalNanoseconds;
    }

    static (double, long) Measure(Loop f, string s, double minMs, int reps)
    {
        long res = f(s, 1);
        double per = minMs * 1e6 / reps;
        // Tiered JIT: a method is rebuilt after 30 calls and 100 ms.
        var w = Stopwatch.StartNew();
        for (int k = 0; k < 2000 && w.ElapsedMilliseconds < (k < 40 ? 700 : 250); k++) f(s, 1);
        int n = 1;
        double t = Batch(f, s, 1);
        while (t < per * 0.25)
        {
            n = (int)Math.Ceiling(n * (t < 1000 ? 8 : Math.Clamp(per * 0.5 / t, 2, 8)));
            t = Batch(f, s, n);
        }
        t = Batch(f, s, n);
        n = (int)Math.Max(1, Math.Ceiling(n * per / t));
        if (t / n > 3e9) reps = 1;
        double best = double.PositiveInfinity;
        for (int i = 0; i < reps; i++) best = Math.Min(best, Batch(f, s, n) / n);
        if (f(s, 1) != res) throw new Exception("nondeterministic result");
        return (best, res);
    }

    /// The checked answer in bytes, from the same regex.
    static long Checked(string verb, Regex re, string s, long raw)
    {
        int B(int a, int b) => Encoding.UTF8.GetByteCount(s.AsSpan(a, b - a));
        switch (verb)
        {
            case "search":
                foreach (var m in re.EnumerateMatches(s)) { long a = B(0, m.Index); return a * M + a + B(m.Index, m.Index + m.Length); }
                return -1;
            case "captures":
            {
                var m = re.Match(s);
                if (!m.Success) return -1;
                return m.Groups.Cast<Group>().Skip(1).Where(g => g.Success).Sum(g => (B(0, g.Index) + 1L) * 31 + B(0, g.Index + g.Length));
            }
            case "spans": { long r = 0; foreach (var m in re.EnumerateMatches(s)) r += B(m.Index, m.Index + m.Length); return r; }
            case "replace": { long r = B(0, s.Length); int last = -1; foreach (var m in re.EnumerateMatches(s)) if (Ordinary(m, ref last)) r += 2 - B(m.Index, m.Index + m.Length); return r; }
        }
        return raw;
    }

    static string Str(JsonElement c, string k) => c.TryGetProperty(k, out var v) && v.ValueKind == JsonValueKind.String ? v.GetString() : "";

    static string Lookup(JsonElement c, string k, params string[] names)
    {
        if (c.TryGetProperty(k, out var o) && o.ValueKind == JsonValueKind.Object)
            foreach (var n in names) if (o.TryGetProperty(n, out var v) && v.ValueKind == JsonValueKind.String) return v.GetString();
        return null;
    }

    // rust/respell.json: spellings without lazy quantifiers, which RE# lacks.
    static string Respell(string name) =>
        Environment.GetEnvironmentVariable("ARENA_RESPELL") is string f
        && JsonDocument.Parse(File.ReadAllText(f)).RootElement.GetProperty("resharp").TryGetProperty(name, out var v) ? v.GetString() : null;

    /// The spellings of a case's pattern worth timing.
    static List<string> Patterns(JsonElement c, byte[] raw, params string[] names)
    {
        bool uni = c.GetProperty("unicode").GetBoolean(), ascii = !raw.AsSpan().ContainsAnyExceptInRange((byte)0, (byte)127);
        string p = Lookup(c, "patterns_for", names) ?? Str(c, "pattern");
        var v = new List<string> { Translate.Run(p, uni, ascii, false) };
        if (!uni && ascii) v.Add(Translate.Run(p, uni, ascii, true));
        if (Str(c, "verb") == "fullmatch") v = v.ConvertAll(x => $@"\A(?:{x})\z");
        return v.Distinct().ToList();
    }

    static (double, long) RunCase(JsonElement c, string engine, string root, double minMs, int reps)
    {
        string verb = Str(c, "verb");
        if (verb.StartsWith("set_")) throw new Exception("no pattern sets");
        byte[] raw = File.ReadAllBytes(Path.Combine(root, Str(c, "hay")));
        bool uni = c.GetProperty("unicode").GetBoolean();
        string s = uni ? new UTF8Encoding(false, true).GetString(raw) : Encoding.Latin1.GetString(raw);
        if (engine == "resharp-net")
        {
            var o = Resharp.ResharpOptions.HighThroughputDefaults;
            string own = Lookup(c, "patterns_for", "resharp-net", "resharp") ?? Respell(Str(c, "name"));
            string q = own ?? Translate.Resharp(Patterns(c, raw)[0]);
            var x = new Resharp.Regex(q, o);
            var got = Measure(MakeResharp(verb, x), s, minMs, reps);
            if (!uni || verb is "is_match" or "fullmatch" or "count" or "split") return got;
            using var v = x.ValueMatches(s);
            long bytes = verb == "replace" ? raw.Length : 0;
            foreach (var m in v)
            {
                int len = Encoding.UTF8.GetByteCount(s.AsSpan(m.Index, m.Length));
                if (verb == "search") { long a = Encoding.UTF8.GetByteCount(s.AsSpan(0, m.Index)); return (got.Item1, a * M + a + len); }
                bytes += verb == "replace" ? 2 - len : len;
            }
            return (got.Item1, verb == "search" ? -1 : bytes);
        }
        var cand = new List<(Regex, Loop)>();
        Exception why = null;
        foreach (string p in Patterns(c, raw, engine, "dotnet"))
        {
            void Add(string kind, Func<Regex> make)
            {
                if (engine != "dotnet" && engine != kind) return;
                try
                {
                    var re = make();
                    if (re == null) return;
                    // One of the three may explode where another does not: a
                    // copy with a time limit goes first.
                    if (engine == "dotnet") Make(verb, new Regex(p, re.Options, TimeSpan.FromSeconds(2)), s)(s, 1);
                    cand.Add((re, Make(verb, re, s)));
                }
                catch (Exception e) { why ??= e; }
            }
            Add("dotnet-compiled", () => new Regex(p, RegexOptions.Compiled | RegexOptions.CultureInvariant));
            Add("dotnet-gen", () => Generated.TryGetValue(p, out var g) ? g() : null);
            Add("dotnet-nb", () => new Regex(p, RegexOptions.NonBacktracking | RegexOptions.CultureInvariant));
        }
        if (cand.Count == 0) throw why ?? new Exception("not generated: rerun build_rust_vm.py for this cases file");
        // A short run picks the form that is then measured.
        int best = 0;
        double bestNs = double.PositiveInfinity;
        long? first = null;
        for (int i = 0; cand.Count > 1 && i < cand.Count; i++)
        {
            // Out of the race: one long call at more than four times the best.
            double one = Batch(cand[i].Item2, s, 1);
            if (one > 5e7 && one > 4 * bestNs) continue;
            var (ns, r) = Measure(cand[i].Item2, s, Math.Min(20, minMs), 2);
            if ((first ??= r) != r) throw new Exception("the .NET engines disagree");
            if (ns < bestNs) (best, bestNs) = (i, ns);
        }
        var (re, f) = cand[best];
        var (t, res) = Measure(f, s, minMs, reps);
        return (Math.Min(t, bestNs), uni ? Checked(verb, re, s, res) : res);
    }

    static void Emit(List<string> files, string file)
    {
        var o = new StringBuilder("using System.Text.RegularExpressions;\nnamespace Arena;\nstatic partial class Program {\n");
        var add = new StringBuilder();
        var seen = new HashSet<string>();
        foreach (var (root, c) in files.SelectMany(f => Read(f).Select(c => (Root(f), c))))
        {
            if (Str(c, "verb").StartsWith("set_") || Lookup(c, "skip", "dotnet") != null) continue;
            List<string> ps;
            try { ps = Patterns(c, File.ReadAllBytes(Path.Combine(root, Str(c, "hay"))), "dotnet-gen", "dotnet"); }
            catch (Exception) { continue; }
            foreach (string p in ps)
            {
                try { _ = new Regex(p); } catch (ArgumentException) { continue; }
                if (!seen.Add(p)) continue;
                string lit = "\"" + string.Concat(p.Select(ch => ch is >= ' ' and <= '~' and not '"' and not '\\' ? ch.ToString() : $"\\u{(int)ch:X4}")) + "\"";
                o.Append($"[GeneratedRegex({lit}, RegexOptions.CultureInvariant)] private static partial Regex G{seen.Count}();\n");
                add.Append($"Generated[{lit}] = G{seen.Count};\n");
            }
        }
        o.Append("static partial void AddGenerated() {\n").Append(add).Append("}\n}\n");
        File.WriteAllText(file, o.ToString());
        Console.Error.WriteLine($"{seen.Count} patterns for the source generator");
    }

    static string Root(string file) => Path.GetDirectoryName(Path.GetFullPath(file));

    static IEnumerable<JsonElement> Read(string file) =>
        File.ReadLines(file).Where(l => l.Trim() != "").Select(l => JsonDocument.Parse(l).RootElement);

    static void Main(string[] a)
    {
        CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
        var files = new List<string>();
        string engine = "dotnet", filter = "", after = "", emit = null;
        double minMs = 200;
        int reps = 7;
        for (int i = 0; i < a.Length; i++)
            switch (a[i])
            {
                case "--engine": engine = a[++i]; break;
                case "--filter": filter = a[++i]; break;
                case "--after": after = a[++i]; break;
                case "--emit": emit = a[++i]; break;
                case "--min-ms": minMs = double.Parse(a[++i]); break;
                case "--reps": reps = int.Parse(a[++i]); break;
                default: files.Add(a[i]); break;
            }
        if (engine is not ("dotnet" or "dotnet-compiled" or "dotnet-gen" or "dotnet-nb" or "resharp-net")) throw new Exception("engine " + engine);
        if (emit != null) { Emit(files, emit); return; }
        string root = Root(files[0]);
        AddGenerated();
        var o = new StreamWriter(Console.OpenStandardOutput(), new UTF8Encoding(false)) { AutoFlush = true };
        bool waiting = after != "";
        foreach (var c in Read(files[0]))
        {
            string name = Str(c, "name");
            if (!name.Contains(filter)) continue;
            if (waiting) { waiting = name != after; continue; }
            string row, skip = engine == "resharp-net" ? Lookup(c, "skip", engine, "resharp") : Lookup(c, "skip", engine, "dotnet");
            if (skip != null) row = $"\t\tskip: {skip}";
            else
                try
                {
                    var (ns, r) = RunCase(c, engine, root, minMs, reps);
                    bool ok = !c.TryGetProperty("expect", out var x) || x.ValueKind != JsonValueKind.Number || x.GetInt64() == r;
                    row = $"{ns:F3}\t{r}\t{(ok ? "" : "MISMATCH: expected " + x.GetInt64())}";
                }
                catch (Exception e)
                {
                    string t = Regex.Replace(e.Message, @"\s+", " ");
                    if (e is RegexParseException) t = "syntax" + t[Math.Max(0, t.LastIndexOf(" at offset "))..];
                    row = "\t\tunsupported: " + t[..Math.Min(200, t.Length)];
                }
            o.WriteLine($"{engine}\t{name}\t{row}");
        }
    }
}
