const std = @import("std");
const domain = @import("domain.zig");
const manager_mod = @import("manager.zig");

const Allocator = std.mem.Allocator;

pub const schema_version: u8 = 1;
pub const max_parallel_limit: usize = domain.max_team_parallel;
pub const max_depth_limit: usize = domain.max_team_depth;
pub const max_tasks_limit: usize = domain.max_team_tasks;

pub const AdmissionDenial = enum {
    depth_limit,
    parallel_limit,
    task_limit,
    state_unavailable,
};

pub const Admission = union(enum) {
    allowed,
    denied: AdmissionDenial,
};

pub const TaskResolution = enum {
    open,
    in_progress,
    blocked,
    resolved,
    cancelled,
    failed,
    paused,
};

pub const EvaluationStatus = enum {
    no_tasks,
    running,
    complete,
    failed,
    blocked,
    paused,
};

pub const Counts = struct {
    total: usize = 0,
    active: usize = 0,
    open: usize = 0,
    in_progress: usize = 0,
    blocked: usize = 0,
    resolved: usize = 0,
    cancelled: usize = 0,
    failed: usize = 0,
    paused: usize = 0,

    pub fn allResolved(self: Counts) bool {
        return self.total > 0 and self.resolved == self.active;
    }

    pub fn status(self: Counts) EvaluationStatus {
        if (self.total == 0) return .no_tasks;
        if (self.failed > 0) return .failed;
        if (self.blocked > 0) return .blocked;
        if (self.paused > 0) return .paused;
        if (self.open > 0 or self.in_progress > 0) return .running;
        return .complete;
    }
};

/// Applies FrontierAgent-style team bounds to fx's canonical child tree.
/// Callers serialize this check with child creation so concurrent creates
/// cannot both observe the same free slot.
pub fn checkAdmission(
    snapshot: manager_mod.TreeSnapshot,
    caller_id: []const u8,
    policy: domain.TeamPolicy,
) Admission {
    if (snapshot.restart_required or snapshot.next_cursor != null or
        snapshot.diagnostics.len != 0 or snapshot.diagnostics_truncated)
    {
        return .{ .denied = .state_unavailable };
    }
    if (snapshot.nodes.len >= policy.max_tasks) {
        return .{ .denied = .task_limit };
    }

    const caller_depth: usize = if (std.mem.eql(u8, caller_id, snapshot.root_id))
        0
    else blk: {
        for (snapshot.nodes) |node| {
            if (std.mem.eql(u8, node.child_id, caller_id)) {
                break :blk node.depth + 1;
            }
        }
        return .{ .denied = .state_unavailable };
    };
    if (caller_depth + 1 > policy.max_depth) {
        return .{ .denied = .depth_limit };
    }

    var parallel: usize = 0;
    for (snapshot.nodes) |node| {
        if (consumesParallelSlot(node.state)) parallel += 1;
    }
    if (parallel >= policy.max_parallel) {
        return .{ .denied = .parallel_limit };
    }
    return .allowed;
}

pub fn consumesParallelSlot(state: domain.State) bool {
    return switch (state) {
        .idle,
        .queued,
        .running,
        .awaiting_approval,
        .interrupted,
        => true,
        .completed,
        .failed,
        .cancelled,
        .archived,
        => false,
    };
}

pub fn resolution(state: domain.State) TaskResolution {
    return switch (state) {
        .idle, .queued => .open,
        .running => .in_progress,
        .awaiting_approval => .blocked,
        .completed => .resolved,
        .cancelled, .archived => .cancelled,
        .failed => .failed,
        .interrupted => .paused,
    };
}

pub fn evaluate(nodes: []const manager_mod.TreeNode) Counts {
    var counts = Counts{ .total = nodes.len };
    for (nodes) |node| switch (resolution(node.state)) {
        .open => {
            counts.open += 1;
            counts.active += 1;
        },
        .in_progress => {
            counts.in_progress += 1;
            counts.active += 1;
        },
        .blocked => {
            counts.blocked += 1;
            counts.active += 1;
        },
        .resolved => {
            counts.resolved += 1;
            counts.active += 1;
        },
        .cancelled => counts.cancelled += 1,
        .failed => {
            counts.failed += 1;
            counts.active += 1;
        },
        .paused => {
            counts.paused += 1;
            counts.active += 1;
        },
    };
    return counts;
}

/// Renders a bounded, stable task-board page. The checkpoint digest covers
/// exactly the returned page and can be compared without retaining task text.
pub fn renderBoardJson(
    alloc: Allocator,
    snapshot: manager_mod.TreeSnapshot,
) ![]u8 {
    const counts = evaluate(snapshot.nodes);
    const digest = boardDigest(snapshot);
    const digest_hex = std.fmt.bytesToHex(digest, .lower);
    const complete_page = snapshot.page_cursor == null and
        snapshot.next_cursor == null and
        !snapshot.restart_required and
        snapshot.diagnostics.len == 0 and
        !snapshot.diagnostics_truncated;

    var out: std.Io.Writer.Allocating = .init(alloc);
    errdefer out.deinit();
    try out.writer.print(
        "{{\"kind\":\"team_board\",\"schema_version\":{d},\"root_id\":",
        .{schema_version},
    );
    try std.json.Stringify.value(snapshot.root_id, .{}, &out.writer);
    try out.writer.print(
        ",\"revision\":{d},\"complete_page\":{},\"restart_required\":{},\"checkpoint\":{{\"revision\":{d},\"page_sha256\":\"{s}\"}},\"evaluation\":{{\"status\":\"{s}\",\"all_resolved\":{},\"total\":{d},\"active\":{d},\"open\":{d},\"in_progress\":{d},\"blocked\":{d},\"resolved\":{d},\"cancelled\":{d},\"failed\":{d},\"paused\":{d}}},\"tasks\":[",
        .{
            snapshot.revision,
            complete_page,
            snapshot.restart_required,
            snapshot.revision,
            &digest_hex,
            @tagName(counts.status()),
            counts.allResolved(),
            counts.total,
            counts.active,
            counts.open,
            counts.in_progress,
            counts.blocked,
            counts.resolved,
            counts.cancelled,
            counts.failed,
            counts.paused,
        },
    );
    for (snapshot.nodes, 0..) |node, index| {
        if (index > 0) try out.writer.writeByte(',');
        try out.writer.writeAll("{\"id\":");
        try std.json.Stringify.value(node.child_id, .{}, &out.writer);
        try out.writer.writeAll(",\"parent_id\":");
        try std.json.Stringify.value(node.parent_id, .{}, &out.writer);
        try out.writer.writeAll(",\"name\":");
        try std.json.Stringify.value(node.name, .{}, &out.writer);
        try out.writer.print(
            ",\"depth\":{d},\"mode\":\"{s}\",\"state\":\"{s}\",\"resolution\":\"{s}\",\"generation\":{d}}}",
            .{
                node.depth + 1,
                @tagName(node.mode),
                @tagName(node.state),
                @tagName(resolution(node.state)),
                node.generation,
            },
        );
    }
    try out.writer.writeAll("],\"cursor\":");
    try writeOptionalString(&out.writer, snapshot.page_cursor);
    try out.writer.writeAll(",\"next_cursor\":");
    try writeOptionalString(&out.writer, snapshot.next_cursor);
    try out.writer.print(
        ",\"diagnostics\":{d},\"diagnostics_truncated\":{}}}",
        .{ snapshot.diagnostics.len, snapshot.diagnostics_truncated },
    );
    return out.toOwnedSlice();
}

fn boardDigest(snapshot: manager_mod.TreeSnapshot) [32]u8 {
    var hash = std.crypto.hash.sha2.Sha256.init(.{});
    hash.update("fx.subagent.team-board.v1\x00");
    hashString(&hash, snapshot.root_id);
    hashInteger(&hash, snapshot.revision);
    hashBoolean(&hash, snapshot.page_cursor == null and snapshot.next_cursor == null);
    hashBoolean(&hash, snapshot.restart_required);
    hashInteger(&hash, snapshot.nodes.len);
    for (snapshot.nodes) |node| {
        hashString(&hash, node.child_id);
        hashString(&hash, node.parent_id);
        hashString(&hash, node.name);
        hashString(&hash, @tagName(node.mode));
        hashString(&hash, @tagName(node.state));
        hashInteger(&hash, node.generation);
        hashInteger(&hash, node.depth);
    }
    hashOptionalString(&hash, snapshot.page_cursor);
    hashOptionalString(&hash, snapshot.next_cursor);
    hashInteger(&hash, snapshot.diagnostics.len);
    hashBoolean(&hash, snapshot.diagnostics_truncated);
    var digest: [32]u8 = undefined;
    hash.final(&digest);
    return digest;
}

fn hashString(hash: *std.crypto.hash.sha2.Sha256, value: []const u8) void {
    hashInteger(hash, value.len);
    hash.update(value);
}

fn hashOptionalString(
    hash: *std.crypto.hash.sha2.Sha256,
    value: ?[]const u8,
) void {
    if (value) |text| {
        hash.update("1");
        hashString(hash, text);
    } else hash.update("0");
}

fn hashInteger(hash: *std.crypto.hash.sha2.Sha256, value: anytype) void {
    var bytes: [8]u8 = undefined;
    std.mem.writeInt(u64, &bytes, @intCast(value), .little);
    hash.update(&bytes);
}

fn hashBoolean(hash: *std.crypto.hash.sha2.Sha256, value: bool) void {
    hash.update(if (value) "1" else "0");
}

fn writeOptionalString(writer: *std.Io.Writer, value: ?[]const u8) !void {
    if (value) |text| {
        try std.json.Stringify.value(text, .{}, writer);
    } else {
        try writer.writeAll("null");
    }
}

fn testNode(
    id: []const u8,
    parent_id: []const u8,
    name: []const u8,
    state: domain.State,
    depth: usize,
) manager_mod.TreeNode {
    return .{
        .child_id = @constCast(id),
        .parent_id = @constCast(parent_id),
        .name = @constCast(name),
        .mode = .one_off,
        .state = state,
        .generation = 1,
        .depth = depth,
    };
}

test "team admission enforces depth parallelism and total task bounds" {
    const tasks = [_]manager_mod.TreeNode{
        testNode("worker-a", "root", "A", .running, 0),
        testNode("worker-b", "root", "B", .interrupted, 0),
        testNode("worker-c", "root", "C", .completed, 0),
        testNode("nested", "worker-a", "nested", .idle, 1),
    };
    const snapshot = manager_mod.TreeSnapshot{
        .root_id = @constCast("root"),
        .revision = 7,
        .nodes = @constCast(&tasks),
        .diagnostics = @constCast(&.{}),
    };

    try std.testing.expectEqual(
        Admission{ .denied = .parallel_limit },
        checkAdmission(snapshot, "root", .{
            .max_parallel = 3,
            .max_depth = 2,
            .max_tasks = 8,
        }),
    );
    try std.testing.expectEqual(
        Admission{ .denied = .depth_limit },
        checkAdmission(snapshot, "worker-a", .{
            .max_parallel = 3,
            .max_depth = 1,
            .max_tasks = 8,
        }),
    );
    try std.testing.expectEqual(
        Admission{ .denied = .task_limit },
        checkAdmission(snapshot, "root", .{
            .max_parallel = 3,
            .max_depth = 2,
            .max_tasks = 4,
        }),
    );
    try std.testing.expectEqual(
        Admission.allowed,
        checkAdmission(snapshot, "root", .{
            .max_parallel = 4,
            .max_depth = 2,
            .max_tasks = 8,
        }),
    );
}

test "team admission fails closed when the canonical tree is incomplete" {
    const tasks = [_]manager_mod.TreeNode{
        testNode("worker-a", "root", "A", .completed, 0),
    };
    const diagnostics = [_]manager_mod.TreeDiagnostic{.{
        .session_id = @constCast("unreadable-worker"),
        .code = .session_unavailable,
    }};
    const snapshot = manager_mod.TreeSnapshot{
        .root_id = @constCast("root"),
        .revision = 7,
        .nodes = @constCast(&tasks),
        .diagnostics = @constCast(&diagnostics),
    };

    try std.testing.expectEqual(
        Admission{ .denied = .state_unavailable },
        checkAdmission(snapshot, "root", .{
            .max_parallel = 2,
            .max_depth = 2,
            .max_tasks = 8,
        }),
    );
}

test "evaluation excludes cancelled tasks from the active denominator" {
    const tasks = [_]manager_mod.TreeNode{
        testNode("resolved", "root", "resolved", .completed, 0),
        testNode("cancelled", "root", "cancelled", .cancelled, 0),
    };
    const counts = evaluate(&tasks);
    try std.testing.expectEqual(@as(usize, 2), counts.total);
    try std.testing.expectEqual(@as(usize, 1), counts.active);
    try std.testing.expect(counts.allResolved());
    try std.testing.expectEqual(EvaluationStatus.complete, counts.status());
}

test "evaluation treats fully retracted work as complete and approvals as blocked" {
    const cancelled = [_]manager_mod.TreeNode{
        testNode("cancelled-a", "root", "A", .cancelled, 0),
        testNode("cancelled-b", "root", "B", .archived, 0),
    };
    const cancelled_counts = evaluate(&cancelled);
    try std.testing.expectEqual(@as(usize, 0), cancelled_counts.active);
    try std.testing.expect(cancelled_counts.allResolved());
    try std.testing.expectEqual(EvaluationStatus.complete, cancelled_counts.status());

    const blocked = [_]manager_mod.TreeNode{
        testNode("approval", "root", "Approval", .awaiting_approval, 0),
    };
    const blocked_counts = evaluate(&blocked);
    try std.testing.expectEqual(@as(usize, 1), blocked_counts.blocked);
    try std.testing.expect(!blocked_counts.allResolved());
    try std.testing.expectEqual(EvaluationStatus.blocked, blocked_counts.status());
}

fn pageDigest(encoded: []const u8) []const u8 {
    const marker = "\"page_sha256\":\"";
    const marker_start = std.mem.find(u8, encoded, marker).?;
    const digest_start = marker_start + marker.len;
    return encoded[digest_start..][0..64];
}

test "board rendering emits stable checkpoint and evaluation artifacts" {
    const tasks = [_]manager_mod.TreeNode{
        testNode("worker-a", "root", "Compile", .running, 0),
        testNode("worker-b", "root", "Test", .failed, 0),
    };
    const snapshot = manager_mod.TreeSnapshot{
        .root_id = @constCast("root"),
        .revision = 9,
        .nodes = @constCast(&tasks),
        .diagnostics = @constCast(&.{}),
    };
    const first = try renderBoardJson(std.testing.allocator, snapshot);
    defer std.testing.allocator.free(first);
    const second = try renderBoardJson(std.testing.allocator, snapshot);
    defer std.testing.allocator.free(second);

    try std.testing.expectEqualStrings(first, second);
    try std.testing.expect(std.mem.find(u8, first, "\"kind\":\"team_board\"") != null);
    try std.testing.expect(std.mem.find(u8, first, "\"status\":\"failed\"") != null);
    try std.testing.expect(std.mem.find(u8, first, "\"resolution\":\"in_progress\"") != null);
    try std.testing.expect(std.mem.find(u8, first, "\"page_sha256\":") != null);
}

test "board checkpoint and completeness cover degraded snapshot metadata" {
    const tasks = [_]manager_mod.TreeNode{
        testNode("worker-a", "root", "Compile", .completed, 0),
    };
    const diagnostics = [_]manager_mod.TreeDiagnostic{.{
        .session_id = @constCast("unreadable-worker"),
        .code = .session_unavailable,
    }};
    const healthy = manager_mod.TreeSnapshot{
        .root_id = @constCast("root"),
        .revision = 9,
        .nodes = @constCast(&tasks),
        .diagnostics = @constCast(&.{}),
    };
    const degraded = manager_mod.TreeSnapshot{
        .root_id = @constCast("root"),
        .revision = 9,
        .restart_required = true,
        .nodes = @constCast(&tasks),
        .diagnostics = @constCast(&diagnostics),
        .diagnostics_truncated = true,
    };
    const healthy_json = try renderBoardJson(std.testing.allocator, healthy);
    defer std.testing.allocator.free(healthy_json);
    const degraded_json = try renderBoardJson(std.testing.allocator, degraded);
    defer std.testing.allocator.free(degraded_json);

    try std.testing.expect(std.mem.find(u8, healthy_json, "\"complete_page\":true") != null);
    try std.testing.expect(std.mem.find(u8, degraded_json, "\"complete_page\":false") != null);
    try std.testing.expect(!std.mem.eql(
        u8,
        pageDigest(healthy_json),
        pageDigest(degraded_json),
    ));
}
