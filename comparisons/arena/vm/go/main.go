// Arena runner for the Go engines: `go` = coregex, `go-std` = regexp.
//
//	arena-go cases.jsonl --engine go|go-std [--filter S] [--min-ms 200] [--reps 7]
package main

import (
	"bufio"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"regexp"
	"runtime"
	"strconv"
	"strings"
	"time"

	"github.com/coregx/coregex"
)

type kase struct {
	Name        string
	Verb        string
	Pattern     string
	Patterns    []string
	Unicode     bool
	Hay         string
	Expect      *int64
	PatternsFor map[string]json.RawMessage `json:"patterns_for"`
	Skip        map[string]string
}

// A loop runs the verb n times; the loop lives next to the call so that no
// indirect call is timed. sink keeps the results alive.
type loop func(h []byte, n int) int64

var sink int64

const m1 = 1000003

var rep = []byte("<>")

func b2i(b bool) int64 {
	if b {
		return 1
	}
	return 0
}

func slots(m []int) int64 {
	if m == nil {
		return -1
	}
	var r int64
	for i := 2; i < len(m); i += 2 {
		if m[i] >= 0 {
			r += int64(m[i]+1)*31 + int64(m[i+1])
		}
	}
	return r
}

func groups(ms [][]int) int64 {
	var r int64
	for _, m := range ms {
		for i := 0; i < len(m); i += 2 {
			if m[i] >= 0 {
				r++
			}
		}
	}
	return r
}

var piece []byte

func core(c *kase, p string) (loop, error) {
	re, err := coregex.Compile(p)
	if err != nil {
		return nil, err
	}
	var buf [][2]int
	switch c.Verb {
	case "is_match", "fullmatch":
		return func(h []byte, n int) (r int64) {
			for i := 0; i < n; i++ {
				r = b2i(re.Match(h))
				sink = r
			}
			return
		}, nil
	case "search":
		return func(h []byte, n int) (r int64) {
			for i := 0; i < n; i++ {
				r = -1
				if m := re.FindIndex(h); m != nil {
					r = int64(m[0])*m1 + int64(m[1])
				}
				sink = r
			}
			return
		}, nil
	case "captures":
		return func(h []byte, n int) (r int64) {
			for i := 0; i < n; i++ {
				r = slots(re.FindSubmatchIndex(h))
				sink = r
			}
			return
		}, nil
	case "count":
		return func(h []byte, n int) (r int64) {
			for i := 0; i < n; i++ {
				r = int64(re.Count(h, -1))
				sink = r
			}
			return
		}, nil
	case "spans":
		return func(h []byte, n int) (r int64) {
			for i := 0; i < n; i++ {
				r = 0
				buf = re.AppendAllIndex(buf[:0], h, -1)
				for _, m := range buf {
					r += int64(m[1] - m[0])
				}
				sink = r
			}
			return
		}, nil
	case "count_captures":
		return func(h []byte, n int) (r int64) {
			for i := 0; i < n; i++ {
				r = groups(re.FindAllSubmatchIndex(h, -1))
				sink = r
			}
			return
		}, nil
	case "replace":
		return func(h []byte, n int) (r int64) {
			for i := 0; i < n; i++ {
				r = int64(len(re.ReplaceAllLiteral(h, rep)))
				sink = r
			}
			return
		}, nil
	case "split":
		return func(h []byte, n int) (r int64) {
			for i := 0; i < n; i++ {
				buf = re.AppendAllIndex(buf[:0], h, -1)
				at := 0
				for _, m := range buf {
					piece = h[at:m[0]]
					at = m[1]
				}
				piece = h[at:]
				r = int64(len(buf)) + 1
				sink = r
			}
			return
		}, nil
	}
	return nil, fmt.Errorf("verb %s", c.Verb)
}

func std(c *kase, p string) (loop, error) {
	re, err := regexp.Compile(p)
	if err != nil {
		return nil, err
	}
	switch c.Verb {
	case "is_match", "fullmatch":
		return func(h []byte, n int) (r int64) {
			for i := 0; i < n; i++ {
				r = b2i(re.Match(h))
				sink = r
			}
			return
		}, nil
	case "search":
		return func(h []byte, n int) (r int64) {
			for i := 0; i < n; i++ {
				r = -1
				if m := re.FindIndex(h); m != nil {
					r = int64(m[0])*m1 + int64(m[1])
				}
				sink = r
			}
			return
		}, nil
	case "captures":
		return func(h []byte, n int) (r int64) {
			for i := 0; i < n; i++ {
				r = slots(re.FindSubmatchIndex(h))
				sink = r
			}
			return
		}, nil
	case "count":
		return func(h []byte, n int) (r int64) {
			for i := 0; i < n; i++ {
				r = int64(len(re.FindAllIndex(h, -1)))
				sink = r
			}
			return
		}, nil
	case "spans":
		return func(h []byte, n int) (r int64) {
			for i := 0; i < n; i++ {
				r = 0
				for _, m := range re.FindAllIndex(h, -1) {
					r += int64(m[1] - m[0])
				}
				sink = r
			}
			return
		}, nil
	case "count_captures":
		return func(h []byte, n int) (r int64) {
			for i := 0; i < n; i++ {
				r = groups(re.FindAllSubmatchIndex(h, -1))
				sink = r
			}
			return
		}, nil
	case "replace":
		return func(h []byte, n int) (r int64) {
			for i := 0; i < n; i++ {
				r = int64(len(re.ReplaceAllLiteral(h, rep)))
				sink = r
			}
			return
		}, nil
	case "split":
		return func(h []byte, n int) (r int64) {
			for i := 0; i < n; i++ {
				ms := re.FindAllIndex(h, -1)
				at := 0
				for _, m := range ms {
					piece = h[at:m[0]]
					at = m[1]
				}
				piece = h[at:]
				r = int64(len(ms)) + 1
				sink = r
			}
			return
		}, nil
	}
	return nil, fmt.Errorf("verb %s", c.Verb)
}

func measure(f loop, h []byte, minMs float64, reps int) (float64, int64, error) {
	res := f(h, 1)
	per := minMs * 1e6 / float64(reps)
	batch := func(n int) float64 {
		t := time.Now()
		f(h, n)
		return float64(time.Since(t).Nanoseconds())
	}
	n := 1
	t := batch(1)
	for t < per*0.25 {
		grow := 8.0
		if t >= 1000 {
			grow = math.Min(8, math.Max(2, per*0.5/t))
		}
		n = int(math.Ceil(float64(n) * grow))
		t = batch(n)
	}
	n = int(math.Max(1, math.Ceil(float64(n)*per/t)))
	if t/float64(n) > 3e9 {
		reps = 1
	}
	best := math.Inf(1)
	for i := 0; i < reps; i++ {
		best = math.Min(best, batch(n)/float64(n))
	}
	if f(h, 1) != res {
		return 0, 0, fmt.Errorf("nondeterministic result")
	}
	return best, res, nil
}

// RE2 syntax: \w \d \s \b are ASCII whatever the flags, and \s has no \v.
func translate(p string, uni bool) string {
	word, digit, space := "", "", `\t\n\v\f\r `
	if uni {
		word, digit, space = `\p{L}\p{M}\p{Nd}\p{Nl}\p{Pc}`, `\p{Nd}`, `\t-\r \x{85}\p{Z}`
	}
	var o strings.Builder
	in := 0
	for i := 0; i < len(p); i++ {
		ch := p[i]
		if ch != '\\' || i+1 == len(p) {
			if ch == '[' {
				in++
			} else if ch == ']' && in > 0 && p[i-1] != '[' && !(p[i-1] == '^' && p[i-2] == '[') {
				in--
			}
			o.WriteByte(ch)
			continue
		}
		i++
		set := ""
		switch p[i] | 0x20 {
		case 'w':
			set = word
		case 'd':
			set = digit
		case 's':
			set = space
		}
		neg := p[i] < 'a'
		if set == "" || (neg && in > 0) {
			o.WriteString(p[i-1 : i+1])
		} else if in > 0 {
			o.WriteString(set)
		} else if neg {
			o.WriteString("[^" + set + "]")
		} else {
			o.WriteString("[" + set + "]")
		}
	}
	return o.String()
}

func runCase(c *kase, engine, root string, minMs float64, reps int) (ns float64, res int64, err error) {
	defer func() {
		if x := recover(); x != nil {
			err = fmt.Errorf("panic: %v", x)
		}
	}()
	if strings.HasPrefix(c.Verb, "set_") {
		return 0, 0, fmt.Errorf("no pattern sets")
	}
	hay, err := os.ReadFile(filepath.Join(root, c.Hay))
	if err != nil {
		panic(err)
	}
	p, custom := c.Pattern, false
	for _, k := range []string{engine, "go"} {
		if raw, ok := c.PatternsFor[k]; ok && !custom {
			if err := json.Unmarshal(raw, &p); err != nil {
				return 0, 0, err
			}
			custom = true
		}
	}
	if !custom {
		if c.Unicode && (strings.Contains(p, `\b`) || strings.Contains(p, `\B`)) {
			for _, b := range hay {
				if b >= 0x80 {
					return 0, 0, fmt.Errorf(`\b is ASCII only`)
				}
			}
		}
		p = translate(p, c.Unicode)
	}
	if c.Verb == "fullmatch" {
		p = `\A(?:` + p + `)\z`
	}
	var f loop
	if engine == "go" {
		f, err = core(c, p)
	} else {
		f, err = std(c, p)
	}
	if err != nil {
		return 0, 0, err
	}
	runtime.GC()
	return measure(f, hay, minMs, reps)
}

func main() {
	path, engine, filter, after, minMs, reps := "", "go", "", "", 200.0, 7
	a := os.Args[1:]
	for i := 0; i < len(a); i++ {
		switch a[i] {
		case "--engine":
			i++
			engine = a[i]
		case "--filter":
			i++
			filter = a[i]
		case "--after": // resume behind this case (run.py)
			i++
			after = a[i]
		case "--min-ms":
			i++
			minMs, _ = strconv.ParseFloat(a[i], 64)
		case "--reps":
			i++
			reps, _ = strconv.Atoi(a[i])
		default:
			path = a[i]
		}
	}
	if path == "" || (engine != "go" && engine != "go-std") {
		fmt.Fprintln(os.Stderr, "usage: arena-go cases.jsonl --engine go|go-std")
		os.Exit(2)
	}
	fh, err := os.Open(path)
	if err != nil {
		panic(err)
	}
	sc := bufio.NewScanner(fh)
	sc.Buffer(nil, 1<<26)
	for sc.Scan() {
		if strings.TrimSpace(sc.Text()) == "" {
			continue
		}
		c := &kase{}
		if err := json.Unmarshal(sc.Bytes(), c); err != nil {
			panic(err)
		}
		if !strings.Contains(c.Name, filter) {
			continue
		}
		if after != "" {
			if c.Name == after {
				after = ""
			}
			continue
		}
		why, skip := c.Skip[engine]
		if !skip {
			why, skip = c.Skip["go"]
		}
		if skip {
			fmt.Printf("%s\t%s\t\t\tskip: %s\n", engine, c.Name, why)
			continue
		}
		ns, res, err := runCase(c, engine, filepath.Dir(path), minMs, reps)
		if err != nil {
			fmt.Printf("%s\t%s\t\t\tunsupported: %.200s\n", engine, c.Name, strings.Join(strings.Fields(err.Error()), " "))
			continue
		}
		note := ""
		if c.Expect != nil && *c.Expect != res {
			note = fmt.Sprintf("MISMATCH: expected %d", *c.Expect)
		}
		fmt.Printf("%s\t%s\t%.3f\t%d\t%s\n", engine, c.Name, ns, res, note)
	}
}
