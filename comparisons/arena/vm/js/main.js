// Arena runner for V8 (irregexp): `v8`.
//
//   node main.js cases.jsonl --engine v8 [--filter S] [--min-ms 200] [--reps 7]
//
// JS regexes search UTF-16 strings. The haystack is decoded before timing
// (bytes as Latin-1, so one byte = one unit; UTF-8 cases as UTF-8) and V8 keeps
// it one byte per unit when it can. Positions are turned into byte offsets by
// a separate, untimed run whose raw answer must equal the timed one.
'use strict';
const fs = require('fs');
const path = require('path');

const REP = '<>';
const M = 1000003;

// ---- pattern translation --------------------------------------------------

const POSIX = {
  alpha: 'A-Za-z', digit: '0-9', alnum: '0-9A-Za-z', upper: 'A-Z', lower: 'a-z', space: '\\t-\\r ', blank: '\\t ',
  punct: '!-\\/:-@\\[-`{-~', xdigit: '0-9A-Fa-f', word: '0-9A-Za-z_', cntrl: '\\x00-\\x1f\\x7f', graph: '!-~', print: ' -~',
};
const UW = '\\p{Alphabetic}\\p{M}\\p{Nd}\\p{Pc}\\u200c\\u200d';

// Is there a `|` in p[i:] before the end of the group that i is in?
function barBehind(p, i) {
  for (let depth = 0, cls = false; i < p.length; i++) {
    const c = p[i];
    if (c === '\\') i++;
    else if (cls) cls = c !== ']';
    else if (c === '[') cls = true;
    else if (c === '(') depth++;
    else if (c === ')' && --depth < 0) return false;
    else if (c === '|' && depth === 0) return true;
  }
  return false;
}

// Rust syntax -> JS source and flags. `hay` decides whether JS's extra line
// terminators (\r, U+2028, U+2029) need `.`, `^`, `$` spelled out.
function translate(p, uni, hay) {
  let flags = uni ? 'u' : '';
  const ascii = !/[^\x00-\x7f]/.test(hay);
  const crs = /[\r\u2028\u2029]/.test(hay);
  let m;
  while ((m = /^\(\?([a-zA-Z]+)\)/.exec(p)) || (m = /^\(\*(?:UTF8?|UCP)\)/.exec(p))) {
    for (const f of m[1] || '') {
      if ('ims'.includes(f)) flags += flags.includes(f) ? '' : f;
      else if (f !== 'u') throw new Error(`inline flag ${f}`);
    }
    p = p.slice(m[0].length);
  }
  let dotall = flags.includes('s');
  const multi = flags.includes('m');
  if (multi && crs) flags = flags.replace('m', '');
  const unicodeClasses = uni && !ascii;
  let out = '';
  let cls = false;
  const open = []; // per open group: [dotall before it, extra ')' at its end]
  let extra = '';
  for (let i = 0; i < p.length;) {
    const c = p[i];
    const r = p.slice(i);
    if (c === '\\') {
      const e = p[i + 1];
      if ((m = /^\\x\{([0-9A-Fa-f]+)\}/.exec(r))) {
        out += uni ? `\\u{${m[1]}}` : `\\u${m[1].padStart(4, '0')}`;
        i += m[0].length;
        continue;
      }
      if ((m = /^\\([pP])(?:\{(\^?)([^}]*)\}|([A-Z]))/.exec(r))) {
        if (!uni) throw new Error('\\p needs the u flag');
        let n = m[3] || m[4];
        const neg = (m[1] === 'P') !== (m[2] === '^');
        let k = null;
        for (const t of [n, `Script=${n}`, n.replace(/^(sc|script)=/i, 'Script=')]) {
          try { new RegExp(`\\p{${t}}`, 'u'); k = t; break; } catch (_) { /* next */ }
        }
        if (!k) throw new Error(`property ${n}`);
        out += `\\${neg ? 'P' : 'p'}{${k}}`;
        i += m[0].length;
        continue;
      }
      i += 2;
      if (e === 'A' && !cls) out += multi && !crs ? '(?<![^])' : '^';
      else if (e === 'z' && !cls) out += multi && !crs ? '(?![^])' : '$';
      else if (e === 'a') out += '\\x07';
      else if (unicodeClasses && 'wWdDbB'.includes(e)) {
        const set = e.toLowerCase() === 'd' ? '\\p{Nd}' : UW;
        if (e === 'b' && !cls) out += `(?:(?<=[${UW}])(?![${UW}])|(?<![${UW}])(?=[${UW}]))`;
        else if (e === 'B' && !cls) out += `(?:(?<=[${UW}])(?=[${UW}])|(?<![${UW}])(?![${UW}]))`;
        else if (e === e.toLowerCase()) out += cls ? set : `[${set}]`;
        else if (!cls) out += `[^${set}]`;
        else throw new Error(`\\${e} inside a class`);
      } else if (!uni && !ascii && (e === 's' || e === 'S')) {
        // JS \s has U+00A0 and more.
        if (e === 's') out += cls ? '\\t-\\r ' : '[\\t-\\r ]';
        else if (!cls) out += '[^\\t-\\r ]';
        else out += '\\0-\\x08\\x0e-\\x1f!-\\uffff';
      } else if (uni && !/[\^$\\.*+?()[\]{}|\/A-Za-z0-9]/.test(e) && !(cls && e === '-')) out += e; // identity escape
      else out += '\\' + e;
      continue;
    }
    if (cls) {
      if ((m = /^\[:(\^?)(\w+):\]/.exec(r)) && POSIX[m[2]] && !m[1]) {
        out += POSIX[m[2]];
        i += m[0].length;
        continue;
      }
      if (r.startsWith('&&') || r.startsWith('--') || r.startsWith('~~')) throw new Error('class set operation');
      if (c === '[') out += '\\[';
      else out += c;
      if (c === ']') cls = false;
      i++;
      continue;
    }
    if (c === '[') {
      cls = true;
      if ((m = /^\[(\^?)\]/.exec(r))) { // a leading ] is a member
        out += `[${m[1]}\\]`;
        i += m[0].length;
      } else {
        out += c;
        i++;
        if (p[i] === '^') { out += '^'; i++; }
      }
      continue;
    }
    if (r.startsWith('(?P<')) { open.push([dotall, extra]); extra = ''; out += '(?<'; i += 4; continue; }
    if (r.startsWith('(?>')) throw new Error('atomic group');
    if ((m = /^\(\?([a-z]*)(?:-([a-z]+))?([:)])/.exec(r)) && (m[1] || m[2])) {
      const f = m[1] + (m[2] || '');
      if (/[^ims]/.test(f) || (multi && crs && f.includes('m'))) throw new Error(`inline flag ${f}`);
      if (m[3] === ')') { // `(?i)rest` = `(?i:rest)`, up to the end of the group
        if (!/(^|[^\\](\||\(\?:|\())$/.test(out) && barBehind(p, i + m[0].length)) throw new Error('flags in the middle of a branch');
        extra += ')';
        out += m[0].slice(0, -1) + ':';
        if (f.includes('s')) dotall = m[1].includes('s');
      } else {
        open.push([dotall, extra]);
        extra = '';
        if (f.includes('s')) dotall = m[1].includes('s');
        out += m[0];
      }
      i += m[0].length;
      continue;
    }
    if (c === '(') { open.push([dotall, extra]); extra = ''; }
    if (c === ')') {
      out += extra + ')';
      [dotall, extra] = open.pop();
      i++;
      continue;
    }
    if (c === '.' && !dotall && crs) out += '[^\\n]';
    else if (c === '^' && multi && crs) out += '(?<![^\\n])';
    else if (c === '$' && multi && crs) out += '(?![^\\n])';
    else out += c;
    if ('*+?}'.includes(c) && p[i + 1] === '+') throw new Error('possessive quantifier');
    i++;
  }
  return [out + extra, flags];
}

// ---- verbs ----------------------------------------------------------------
// make(...) returns loop(s, n): run the verb n times. The loop sits next to
// the call; `sink` keeps the result alive.

let sink = 0;

function make(verb, src, flags, hay) {
  const g = new RegExp(src, flags + 'g');
  const one = new RegExp(src, flags);
  const u = flags.includes('u');
  // Behind an empty match lastIndex must move by a whole character.
  const bump = (s, i) => (u && (s.charCodeAt(i) & 0xfc00) === 0xd800 ? i + 2 : i + 1);
  // An empty match right behind the previous match is dropped (Rust).
  let empty = false;
  const each = (s, f) => {
    let last = -1;
    g.lastIndex = 0;
    for (let m; (m = g.exec(s)) !== null;) {
      const e = g.lastIndex;
      if (e === m.index) {
        empty = true;
        g.lastIndex = bump(s, e);
        if (e === last) continue;
      }
      last = e;
      f(m.index, e, m);
    }
  };
  // The shorter loops below assume that no match is empty: looked up on this
  // haystack, because `\b` or a lookahead is empty in context only.
  if (['count', 'spans', 'replace', 'split'].includes(verb)) each(hay, () => {});
  switch (verb) {
    case 'is_match':
    case 'fullmatch':
      return (s, n) => { let r; for (let i = 0; i < n; i++) sink = r = one.test(s) ? 1 : 0; return r; };
    case 'search': // exec builds the match array; there is no lighter way to both ends
      return (s, n) => {
        let r;
        for (let i = 0; i < n; i++) {
          const m = one.exec(s);
          sink = r = m === null ? -1 : m.index * M + m.index + m[0].length;
        }
        return r;
      };
    case 'captures': { // the `d` flag gives group positions
      const d = new RegExp(src, flags + 'd');
      return (s, n) => {
        let r;
        for (let i = 0; i < n; i++) {
          const m = d.exec(s);
          if (m === null) { sink = r = -1; continue; }
          r = 0;
          const x = m.indices;
          for (let k = 1; k < x.length; k++) if (x[k] !== undefined) r += (x[k][0] + 1) * 31 + x[k][1];
          sink = r;
        }
        return r;
      };
    }
    case 'count':
      if (!empty) {
        // Two ways that skip the match array; the faster one wins below.
        return [
          (s, n) => { let r; for (let i = 0; i < n; i++) { g.lastIndex = 0; r = 0; while (g.test(s)) r++; sink = r; } return r; },
          (s, n) => { let r; for (let i = 0; i < n; i++) { const m = s.match(g); sink = r = m === null ? 0 : m.length; } return r; },
        ];
      }
      return (s, n) => { let r; for (let i = 0; i < n; i++) { r = 0; each(s, () => { r++; }); sink = r; } return r; };
    case 'spans':
      if (!empty) {
        return [
          (s, n) => {
            let r;
            for (let i = 0; i < n; i++) {
              const m = s.match(g);
              r = 0;
              if (m !== null) for (let k = 0; k < m.length; k++) r += m[k].length;
              sink = r;
            }
            return r;
          },
          (s, n) => { let r; for (let i = 0; i < n; i++) { r = 0; each(s, (a, b) => { r += b - a; }); sink = r; } return r; },
        ];
      }
      return (s, n) => { let r; for (let i = 0; i < n; i++) { r = 0; each(s, (a, b) => { r += b - a; }); sink = r; } return r; };
    case 'count_captures':
      return (s, n) => {
        let r;
        for (let i = 0; i < n; i++) {
          r = 0;
          each(s, (a, b, m) => { for (let k = 0; k < m.length; k++) if (m[k] !== undefined) r++; });
          sink = r;
        }
        return r;
      };
    case 'replace':
      if (!empty) return (s, n) => { let r; for (let i = 0; i < n; i++) sink = r = s.replace(g, REP).length; return r; };
      return (s, n) => {
        let r;
        for (let i = 0; i < n; i++) {
          let o = '';
          let at = 0;
          each(s, (a, b) => { o += s.slice(at, a) + REP; at = b; });
          sink = r = (o + s.slice(at)).length;
        }
        return r;
      };
    case 'split':
      if (!empty) {
        // String.split adds the groups of the pattern to its result.
        const groups = new RegExp(src + '|', flags).exec('').length - 1;
        if (groups === 0) return (s, n) => { let r; for (let i = 0; i < n; i++) sink = r = s.split(one).length; return r; };
      }
      return (s, n) => {
        let r;
        for (let i = 0; i < n; i++) {
          const o = [];
          let at = 0;
          each(s, (a, b) => { o.push(s.slice(at, a)); at = b; });
          o.push(s.slice(at));
          sink = r = o.length;
        }
        return r;
      };
  }
  throw new Error(verb.startsWith('set_') ? 'no pattern sets' : `verb ${verb}`);
}

// The checked answer in bytes, from the same regex.
function checked(verb, src, flags, s, wide, raw) {
  if (!wide || ['is_match', 'fullmatch', 'count', 'count_captures', 'split'].includes(verb)) return raw;
  const len = (a, b) => Buffer.byteLength(s.slice(a, b), 'utf8');
  if (verb === 'search') {
    const m = new RegExp(src, flags).exec(s);
    if (m === null) return -1;
    const a = len(0, m.index);
    return a * M + a + Buffer.byteLength(m[0], 'utf8');
  }
  if (verb === 'captures') {
    const m = new RegExp(src, flags + 'd').exec(s);
    if (m === null) return -1;
    return m.indices.slice(1).reduce((r, x) => (x ? r + (len(0, x[0]) + 1) * 31 + len(0, x[1]) : r), 0);
  }
  if (verb === 'spans') return s.match(new RegExp(src, flags + 'g'))?.reduce((r, m) => r + Buffer.byteLength(m, 'utf8'), 0) ?? 0;
  if (verb === 'replace') return Buffer.byteLength(s.replace(new RegExp(src, flags + 'g'), REP), 'utf8');
  throw new Error(`verb ${verb}`);
}

// ---- timing ---------------------------------------------------------------

function batch(f, s, n) {
  const t = process.hrtime.bigint();
  f(s, n);
  return Number(process.hrtime.bigint() - t);
}

// Two copies of the haystack take turns, so that no result can be cached for
// one string object (V8 has a cache for global match and split results).
function measure(f, hays, minMs, reps) {
  const res = f(hays[0], 1);
  const per = (minMs * 1e6) / reps;
  let n = 1;
  let t = batch(f, hays[1], 1);
  // irregexp starts in bytecode and tiers up on the second run or on a long
  // subject; TurboFan needs some thousand loop turns. Both happen in here.
  let k = 0;
  while (t < per * 0.25) {
    n = Math.ceil(n * (t < 1000 ? 8 : Math.min(8, Math.max(2, (per * 0.5) / t))));
    t = batch(f, hays[k++ & 1], n);
  }
  t = batch(f, hays[0], n);
  n = Math.max(1, Math.ceil((n * per) / t));
  if (t / n > 3e9) reps = 1;
  let best = Infinity;
  for (let i = 0; i < reps; i++) best = Math.min(best, batch(f, hays[i & 1], n) / n);
  if (f(hays[1], 1) !== res) throw new Error('nondeterministic result');
  return [best, res];
}

function flat(buf, enc) {
  const s = buf.toString(enc);
  return s;
}

function run(c, root, minMs, reps) {
  if (c.verb.startsWith('set_')) throw new Error('no pattern sets');
  const buf = fs.readFileSync(path.join(root, c.hay));
  const enc = c.unicode ? 'utf8' : 'latin1';
  if (c.unicode && !require('buffer').isUtf8(buf)) throw new Error('haystack is not UTF-8');
  const hays = [flat(buf, enc), flat(Buffer.from(buf), enc)];
  let src;
  let flags;
  const own = c.patterns_for && (c.patterns_for.v8 ?? c.patterns_for.js);
  // An entry of patterns_for is still in the shared syntax (flags in front).
  [src, flags] = translate(own ?? c.pattern, c.unicode, hays[0]);
  if (c.verb === 'fullmatch') {
    if (flags.includes('m')) throw new Error('fullmatch under (?m)');
    src = `^(?:${src})$`;
  }
  const loops = [make(c.verb, src, flags, hays[0])].flat();
  let best = null;
  for (const f of loops) {
    const r = measure(f, hays, loops.length > 1 && !best ? minMs / 4 : minMs, reps);
    if (best && best[1] !== r[1]) throw new Error('two ways to count disagree');
    if (!best || r[0] < best[0]) best = r;
  }
  return [best[0], checked(c.verb, src, flags, hays[0], c.unicode, best[1])];
}

function main() {
  let file = null;
  let engine = 'v8';
  let filter = '';
  let after = '';
  let minMs = 200;
  let reps = 7;
  const a = process.argv.slice(2);
  for (let i = 0; i < a.length; i++) {
    if (a[i] === '--engine') engine = a[++i];
    else if (a[i] === '--filter') filter = a[++i];
    else if (a[i] === '--after') after = a[++i];
    else if (a[i] === '--min-ms') minMs = +a[++i];
    else if (a[i] === '--reps') reps = +a[++i];
    else file = a[i];
  }
  const root = path.dirname(file);
  let waiting = after !== '';
  for (const line of fs.readFileSync(file, 'utf8').split('\n')) {
    if (!line.trim()) continue;
    const c = JSON.parse(line);
    if (!c.name.includes(filter)) continue;
    if (waiting) {
      waiting = c.name !== after;
      continue;
    }
    const why = c.skip && (c.skip.v8 ?? c.skip.js);
    let row;
    if (why !== undefined && why !== null) row = ['', '', `skip: ${why}`];
    else {
      try {
        const [ns, r] = run(c, root, minMs, reps);
        row = [ns.toFixed(3), r, c.expect !== undefined && c.expect !== null && r !== c.expect ? `MISMATCH: expected ${c.expect}` : ''];
      } catch (e) {
        row = ['', '', `unsupported: ${String(e.message).replace(/\s+/g, ' ').slice(0, 200)}`];
      }
    }
    fs.writeSync(1, `${engine}\t${c.name}\t${row.join('\t')}\n`);
  }
}

main();
