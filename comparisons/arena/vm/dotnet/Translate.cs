using System.Text;
using System.Text.RegularExpressions;

namespace Arena;

/// Rust syntax -> .NET. In bytes mode the haystack is Latin-1, one char per
/// byte, and \w \d \s are spelled out as ASCII sets; `native` keeps the
/// engine's own (same answer on an ASCII haystack, other fast paths).
static class Translate
{
    static readonly Dictionary<string, string> Posix = new()
    {
        ["alpha"] = "A-Za-z", ["digit"] = "0-9", ["alnum"] = "0-9A-Za-z", ["upper"] = "A-Z", ["lower"] = "a-z",
        ["space"] = @"\t-\r ", ["blank"] = @"\t ", ["punct"] = @"!-/:-@\[-`{-~", ["xdigit"] = "0-9A-Fa-f",
        ["word"] = "0-9A-Za-z_", ["cntrl"] = @"\x00-\x1f\x7f", ["graph"] = "!-~", ["print"] = " -~",
    };

    static bool Try(string p) { try { _ = new Regex(p); return true; } catch (ArgumentException) { return false; } }

    public static string Run(string p, bool uni, bool ascii, bool native)
    {
        p = Regex.Replace(p, @"^(?:\(\?u\)|\(\*(?:UTF8?|UCP)\))+", "");
        bool multi = Regex.IsMatch(p, @"\(\?[a-z]*m");
        var o = new StringBuilder();
        bool cls = false;
        const string W = "0-9A-Za-z_";
        for (int i = 0; i < p.Length;)
        {
            char c = p[i];
            string r = p[i..];
            Match m;
            if (c == '\\' && i + 1 < p.Length)
            {
                char e = p[i + 1];
                if ((m = Regex.Match(r, @"^\\x\{([0-9A-Fa-f]+)\}")).Success)
                {
                    int cp = Convert.ToInt32(m.Groups[1].Value, 16);
                    if (cp > 0xFFFF && cls) throw new Exception("astral character in a class");
                    foreach (char u in char.ConvertFromUtf32(cp)) o.Append($"\\u{(int)u:X4}");
                    i += m.Length;
                    continue;
                }
                if ((m = Regex.Match(r, @"^\\([pP])(?:\{(\^?)([^}]*)\}|([A-Z]))")).Success)
                {
                    string n = m.Groups[3].Success && m.Groups[3].Length > 0 ? m.Groups[3].Value : m.Groups[4].Value;
                    bool neg = (m.Groups[1].Value == "P") != (m.Groups[2].Value == "^");
                    if (!Try($@"\p{{{n}}}") || n.StartsWith("Is")) throw new Exception($"property {n} (.NET has categories and blocks)");
                    o.Append($@"\{(neg ? 'P' : 'p')}{{{n}}}");
                    i += m.Length;
                    continue;
                }
                i += 2;
                string set = uni || native ? null : char.ToLowerInvariant(e) switch { 'w' => W, 'd' => "0-9", 's' => @"\t-\r ", _ => null };
                if (set != null)
                {
                    if (char.IsLower(e)) o.Append(cls ? set : $"[{set}]");
                    else if (!cls) o.Append($"[^{set}]");
                    else if (ascii) o.Append('\\').Append(e);
                    else o.Append(e switch { 'S' => @"\0-\x08\x0e-\x1f!-\uffff", 'D' => @"\0-/:-\uffff", _ => @"\0-/:-@\[-\^`{-\uffff" });
                }
                else if (!uni && !ascii && e is 'b' or 'B' && !cls && !uni && !ascii)
                    o.Append(e == 'b' ? $"(?:(?<=[{W}])(?![{W}])|(?<![{W}])(?=[{W}]))" : $"(?:(?<=[{W}])(?=[{W}])|(?<![{W}])(?![{W}]))");
                else o.Append('\\').Append(e);
                continue;
            }
            i++;
            if (cls)
            {
                if ((m = Regex.Match(r, @"^\[:(\w+):\]")).Success && Posix.TryGetValue(m.Groups[1].Value, out var ps))
                {
                    o.Append(ps);
                    i += m.Length - 1;
                    continue;
                }
                if (r.StartsWith("&&") || r.StartsWith("--") || r.StartsWith("~~")) throw new Exception("class set operation");
                if (c == ']') cls = false;
                o.Append(c == '[' ? @"\[" : c.ToString());
                continue;
            }
            if (c == '[')
            {
                cls = true;
                o.Append(c);
                if (i < p.Length && p[i] == '^') { o.Append('^'); i++; }
                if (i < p.Length && p[i] == ']') { o.Append(@"\]"); i++; }
            }
            else if (r.StartsWith("(?P<")) { o.Append("(?<"); i += 3; }
            // `$` also matches before a final newline.
            else if (c == '$' && !multi) o.Append(@"\z");
            else if (c is '*' or '+' or '?' or '}' && i < p.Length && p[i] == '+') throw new Exception("possessive quantifier");
            else o.Append(c);
        }
        return o.ToString();
    }

    /// `_ & ~` are operators in RE#.
    public static string Resharp(string p) => Regex.Replace(p, @"\\.|[_&~]", m => m.Length == 2 ? m.Value : "\\" + m.Value, RegexOptions.Singleline);
}
