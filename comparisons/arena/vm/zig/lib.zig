//! ezi_gex behind three C functions. The timed loop is in here, next to the
//! call; the caller measures the time of `n` turns.
const std = @import("std");
const gex = @import("ezi_gex");
const gpa = std.heap.c_allocator;

const Verb = enum(c_int) { is_match, search, captures, count, spans, count_captures, replace, split };

const Handle = struct {
    re: gex.Regex,
    sc: gex.Scratch,
    slots: []?usize,
    nul: bool,
};

fn open(pat: []const u8, unicode: bool, err: []u8) !*Handle {
    var diag: gex.Diagnostic = .{};
    // Options are comptime-known.
    const re = (if (unicode)
        gex.compileRuntime(gpa, pat, &diag, .{ .size_limit = 1 << 28 })
    else
        gex.compileRuntime(gpa, pat, &diag, .{ .unicode = false, .size_limit = 1 << 28 })) catch |e| {
        _ = std.fmt.bufPrintSentinel(err, "{s}: {s}", .{ @errorName(e), diag.message() }, 0) catch {};
        return e;
    };
    const h = try gpa.create(Handle);
    h.nul = false;
    h.re = re;
    h.sc = try h.re.initScratch(gpa);
    h.slots = try gpa.alloc(?usize, h.re.slotCount());
    return h;
}

export fn arena_open(p: [*]const u8, n: usize, unicode: bool, err: [*]u8, err_len: usize) ?*Handle {
    err[0] = 0;
    return open(p[0..n], unicode, err[0..err_len]) catch |e| {
        if (err[0] == 0) _ = std.fmt.bufPrintSentinel(err[0..err_len], "{s}", .{@errorName(e)}, 0) catch {};
        return null;
    };
}

/// ezi_gex reports an empty match right behind a match; the arena does not.
/// `nul`: the pattern can match empty, only then anything is filtered.
const Iter = struct {
    it: @TypeOf(@as(*gex.Regex, undefined).findAll(@as(*gex.Scratch, undefined), "")),
    last: usize = std.math.maxInt(usize),
    inline fn next(self: *Iter) ?gex.Match {
        while (self.it.next()) |m| {
            if (m.start == m.end and m.start == self.last) continue;
            self.last = m.end;
            return m;
        }
        return null;
    }
};

inline fn once(h: *Handle, comptime verb: Verb, s: []const u8) i64 {
    switch (verb) {
        .is_match => return @intFromBool(h.re.isMatch(&h.sc, s)),
        .search => {
            const m = h.re.find(&h.sc, s) orelse return -1;
            return @intCast(m.start * 1000003 + m.end);
        },
        .captures => {
            const c = h.re.captures(&h.sc, h.slots, s) orelse return -1;
            var r: usize = 0;
            var i: usize = 1;
            while (i < h.slots.len / 2) : (i += 1) {
                if (c.group(i)) |m| r += (m.start + 1) * 31 + m.end;
            }
            return @intCast(r);
        },
        .count => {
            if (!h.nul) return @intCast(h.re.count(&h.sc, s));
            var it: Iter = .{ .it = h.re.findAll(&h.sc, s) };
            var r: i64 = 0;
            while (it.next()) |_| r += 1;
            return r;
        },
        .spans => {
            var it = h.re.findAll(&h.sc, s);
            var r: usize = 0;
            while (it.next()) |m| r += m.end - m.start;
            return @intCast(r);
        },
        .count_captures => {
            var it = h.re.capturesAll(&h.sc, h.slots, s);
            var r: i64 = 0;
            while (it.next()) |c| {
                var i: usize = 0;
                while (i < h.slots.len / 2) : (i += 1) r += @intFromBool(c.group(i) != null);
            }
            return r;
        },
        .replace => {
            const out = h.re.replaceAllAlloc(gpa, &h.sc, s, "<>", h.slots) catch return -2;
            defer gpa.free(out);
            std.mem.doNotOptimizeAway(out.ptr);
            return @intCast(out.len);
        },
        .split => {
            var it = h.re.split(&h.sc, s);
            var r: i64 = 0;
            while (it.next()) |x| {
                std.mem.doNotOptimizeAway(x.ptr);
                r += 1;
            }
            return r;
        },
    }
}

/// Untimed: does the pattern match empty anywhere in this haystack?
export fn arena_nullable(h: *Handle, p: [*]const u8, len: usize) bool {
    var it = h.re.findAll(&h.sc, p[0..len]);
    while (it.next()) |m| h.nul = h.nul or m.start == m.end;
    return h.nul;
}

export fn arena_loop(h: *Handle, verb: c_int, p: [*]const u8, len: usize, n: u64) i64 {
    switch (@as(Verb, @enumFromInt(verb))) {
        inline else => |v| {
            var r: i64 = 0;
            var i: u64 = 0;
            while (i < n) : (i += 1) {
                var s: []const u8 = p[0..len];
                std.mem.doNotOptimizeAway(&s);
                r = once(h, v, s);
                std.mem.doNotOptimizeAway(r);
            }
            return r;
        },
    }
}
