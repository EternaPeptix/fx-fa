const std = @import("std");
const context_profile = @import("core/cluster/context_profile.zig");
const manifest_mod = @import("core/cluster/manifest.zig");

const default_manifest_path = "deploy/cluster.local.json";
const max_manifest_bytes = 1024 * 1024;

pub fn main(init: std.process.Init) !void {
    const args_z = try init.minimal.args.toSlice(init.arena.allocator());
    const args = Args.fromSentinel(args_z);
    run(init.io, std.heap.c_allocator, args) catch |err| {
        try printErr(init.io, "apodex-harness: {s}\n", .{@errorName(err)});
        return err;
    };
}

const Args = struct {
    values: []const [:0]const u8,

    fn fromSentinel(values: []const [:0]const u8) Args {
        return .{ .values = values };
    }

    fn get(self: Args, index: usize) ?[]const u8 {
        if (index >= self.values.len) return null;
        return std.mem.sliceTo(self.values[index], 0);
    }
};

fn run(io: std.Io, alloc: std.mem.Allocator, args: Args) !void {
    const command = args.get(1) orelse {
        try printUsage(io);
        return;
    };
    if (std.mem.eql(u8, command, "help") or std.mem.eql(u8, command, "--help") or
        std.mem.eql(u8, command, "-h"))
    {
        try printUsage(io);
        return;
    }
    if (std.mem.eql(u8, command, "inspect")) {
        if (args.values.len > 3) return error.UnexpectedArgument;
        return inspectManifest(io, alloc, args.get(2) orelse default_manifest_path);
    }
    if (std.mem.eql(u8, command, "profile")) {
        return resolveProfile(io, args);
    }
    return error.UnknownCommand;
}

fn inspectManifest(io: std.Io, alloc: std.mem.Allocator, path: []const u8) !void {
    const bytes = try std.Io.Dir.readFileAlloc(
        std.Io.Dir.cwd(),
        io,
        path,
        alloc,
        .limited(max_manifest_bytes),
    );
    defer alloc.free(bytes);
    var parsed = try manifest_mod.parse(alloc, bytes);
    defer parsed.deinit();

    const manifest = parsed.value;
    var enabled_nodes: usize = 0;
    for (manifest.nodes) |node| enabled_nodes += @intFromBool(node.enabled);
    try printOut(
        io,
        "cluster={s}\nmodel={s}\nnodes={d}\nenabled_nodes={d}\ndeployment_gates={d}\ndeployable={s}\n",
        .{
            manifest.cluster_id,
            manifest.model_id,
            manifest.nodes.len,
            enabled_nodes,
            manifest.deployment_gates.len,
            if (enabled_nodes > 0 and manifest.deployment_gates.len == 0) "true" else "false",
        },
    );
    for (manifest.nodes) |node| {
        try printOut(io, "node.{s}={s}\n", .{ node.id, if (node.enabled) "enabled" else "disabled" });
    }
    for (manifest.deployment_gates) |gate| {
        try printOut(io, "gate.{s}={s}\n", .{ gate.id, gate.reason });
    }
}

fn resolveProfile(io: std.Io, args: Args) !void {
    const tokens_text = args.get(2) orelse return error.MissingTokenCount;
    var allow_experimental = false;
    if (args.get(3)) |flag| {
        if (!std.mem.eql(u8, flag, "--experimental")) return error.UnexpectedArgument;
        allow_experimental = true;
    }
    if (args.values.len > 4) return error.UnexpectedArgument;

    const tokens = try std.fmt.parseUnsigned(u32, tokens_text, 10);
    const profile = try context_profile.selectSmallest(tokens, allow_experimental);
    try printOut(
        io,
        "profile={s}\nmax_tokens={d}\nyarn_factor={d}\nexperimental={s}\n",
        .{
            profile.id,
            profile.advertised_max_tokens,
            profile.yarn_factor,
            if (profile.isExperimental()) "true" else "false",
        },
    );
}

fn printUsage(io: std.Io) !void {
    try printOut(io,
        \\Usage:
        \\  apodex-harness inspect [manifest.json]
        \\  apodex-harness profile <projected-tokens> [--experimental]
        \\
    , .{});
}

fn printOut(io: std.Io, comptime format: []const u8, args: anytype) !void {
    var buffer: [4096]u8 = undefined;
    var stdout = std.Io.File.stdout().writer(io, &buffer);
    try stdout.interface.print(format, args);
    try stdout.interface.flush();
}

fn printErr(io: std.Io, comptime format: []const u8, args: anytype) !void {
    var buffer: [4096]u8 = undefined;
    var stderr = std.Io.File.stderr().writer(io, &buffer);
    try stderr.interface.print(format, args);
    try stderr.interface.flush();
}

test "profile command arguments remain fail-closed" {
    const values = [_][:0]const u8{ "apodex-harness", "profile", "1200000" };
    const profile = try context_profile.selectSmallest(1_200_000, true);
    try std.testing.expectEqualStrings("yarn-1500k-exp", profile.id);
    try std.testing.expectEqualStrings("profile", Args.fromSentinel(&values).get(1).?);
}
