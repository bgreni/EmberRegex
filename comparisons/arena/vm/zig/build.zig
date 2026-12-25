const std = @import("std");

// A C library around ezi_gex, loaded by the Rust runner (engine `ezi`).
pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{ .preferred_optimize_mode = .ReleaseFast });
    const dep = b.dependency("ezi_gex", .{ .target = target, .optimize = optimize });
    const lib = b.addLibrary(.{
        .name = "arena_ezi",
        .linkage = .dynamic,
        .root_module = b.createModule(.{
            .root_source_file = b.path("lib.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .imports = &.{.{ .name = "ezi_gex", .module = dep.module("ezi_gex") }},
        }),
    });
    b.installArtifact(lib);
}
