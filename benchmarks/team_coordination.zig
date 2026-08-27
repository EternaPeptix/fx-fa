//! Bounded-team admission and board rendering microbenchmark.
//!
//!     zig build run-bench-team-coordination -Doptimize=ReleaseSafe -- 100000 1000

const std = @import("std");
const fx = @import("benchmark_exports");

const domain = fx.subagent_domain;
const manager = fx.subagent_manager;
const team = fx.team_coordination;

const node_count: usize = domain.max_team_tasks;
const admission_node_count: usize = node_count - 1;
const default_admission_iterations: usize = 100_000;
const default_board_iterations: usize = 1_000;
const max_admission_iterations: usize = 10_000_000;
const max_board_iterations: usize = 100_000;
const admission_budget_ns: u64 = 10_000;
const board_budget_ns: u64 = 2_000_000;

const Fixture = struct {
    ids: [node_count][32]u8 = undefined,
    names: [node_count][32]u8 = undefined,
    nodes: [node_count]manager.TreeNode = undefined,

    fn init(self: *Fixture) !void {
        for (&self.nodes, 0..) |*node, index| {
            const id = try std.fmt.bufPrint(
                &self.ids[index],
                "worker-{d:0>3}",
                .{index},
            );
            const name = try std.fmt.bufPrint(
                &self.names[index],
                "benchmark-task-{d:0>3}",
                .{index},
            );
            node.* = .{
                .child_id = id,
                .parent_id = @constCast("benchmark-root"),
                .name = name,
                .mode = if (index % 3 == 0) .persistent else .one_off,
                .state = benchmarkState(index),
                .generation = @intCast(index + 1),
                .depth = 0,
            };
        }
    }

    fn snapshot(self: *Fixture, count: usize) manager.TreeSnapshot {
        return .{
            .root_id = @constCast("benchmark-root"),
            .revision = 42,
            .nodes = self.nodes[0..count],
            .diagnostics = @constCast(&.{}),
        };
    }
};

fn benchmarkState(index: usize) domain.State {
    return switch (index % 9) {
        0 => .idle,
        1 => .queued,
        2 => .running,
        3 => .awaiting_approval,
        4 => .interrupted,
        5 => .completed,
        6 => .failed,
        7 => .cancelled,
        else => .archived,
    };
}

fn nowNs(io: std.Io) i128 {
    return @intCast(std.Io.Timestamp.now(io, .awake).nanoseconds);
}

fn parseIterations(
    args: []const [:0]const u8,
    index: usize,
    default: usize,
    maximum: usize,
) !usize {
    if (args.len <= index) return default;
    const value = try std.fmt.parseInt(
        usize,
        std.mem.sliceTo(args[index], 0),
        10,
    );
    if (value == 0 or value > maximum) return error.InvalidIterationCount;
    return value;
}

fn measureAdmission(
    io: std.Io,
    fixture: *Fixture,
    iterations: usize,
    checksum: *u64,
) !u64 {
    const snapshot = fixture.snapshot(admission_node_count);
    const policy = domain.TeamPolicy{
        .max_parallel = domain.max_team_parallel,
        .max_depth = domain.max_team_depth,
        .max_tasks = domain.max_team_tasks,
    };
    for (0..1_000) |index| {
        fixture.nodes[index % admission_node_count].state = benchmarkState(index + 1);
        const admission = team.checkAdmission(snapshot, "benchmark-root", policy);
        std.mem.doNotOptimizeAway(&admission);
    }

    const started = nowNs(io);
    for (0..iterations) |index| {
        fixture.nodes[index % admission_node_count].state = benchmarkState(index + 1);
        const admission = team.checkAdmission(snapshot, "benchmark-root", policy);
        checksum.* +%= switch (admission) {
            .allowed => 1,
            .denied => |denial| @as(u64, @intFromEnum(denial)) + 2,
        };
        std.mem.doNotOptimizeAway(&admission);
    }
    return @intCast(nowNs(io) - started);
}

const BoardMeasurement = struct {
    elapsed_ns: u64,
    rendered_bytes: usize,
};

fn measureBoard(
    io: std.Io,
    alloc: std.mem.Allocator,
    fixture: *Fixture,
    iterations: usize,
    checksum: *u64,
) !BoardMeasurement {
    var snapshot = fixture.snapshot(node_count);
    for (0..10) |_| {
        const encoded = try team.renderBoardJson(alloc, snapshot);
        alloc.free(encoded);
    }

    var rendered_bytes: usize = 0;
    const started = nowNs(io);
    for (0..iterations) |_| {
        fixture.nodes[0].generation +%= 1;
        snapshot.revision +%= 1;
        const encoded = try team.renderBoardJson(alloc, snapshot);
        rendered_bytes = encoded.len;
        checksum.* +%= encoded.len;
        checksum.* +%= encoded[encoded.len / 2];
        std.mem.doNotOptimizeAway(encoded.ptr);
        alloc.free(encoded);
    }
    return .{
        .elapsed_ns = @intCast(nowNs(io) - started),
        .rendered_bytes = rendered_bytes,
    };
}

pub fn main(init: std.process.Init) !void {
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len > 3) return error.UnexpectedArgument;
    const admission_iterations = try parseIterations(
        args,
        1,
        default_admission_iterations,
        max_admission_iterations,
    );
    const board_iterations = try parseIterations(
        args,
        2,
        default_board_iterations,
        max_board_iterations,
    );

    var fixture: Fixture = undefined;
    try fixture.init();
    var checksum: u64 = 0;
    const admission_ns = try measureAdmission(
        init.io,
        &fixture,
        admission_iterations,
        &checksum,
    );
    const board = try measureBoard(
        init.io,
        std.heap.c_allocator,
        &fixture,
        board_iterations,
        &checksum,
    );
    const admission_ns_per_op = admission_ns / admission_iterations;
    const board_ns_per_op = board.elapsed_ns / board_iterations;
    const admission_passed = admission_ns_per_op <= admission_budget_ns;
    const board_passed = board_ns_per_op <= board_budget_ns;

    var buffer: [1024]u8 = undefined;
    var stdout = std.Io.File.stdout().writer(init.io, &buffer);
    try stdout.interface.print(
        "team_coordination nodes={d} admission_nodes={d} " ++
            "admission_iterations={d} admission_ns_per_op={d} " ++
            "admission_budget_ns={d} admission_passed={any} " ++
            "board_iterations={d} board_ns_per_op={d} " ++
            "board_budget_ns={d} board_passed={any} " ++
            "board_bytes={d} checksum={d}\n",
        .{
            node_count,
            admission_node_count,
            admission_iterations,
            admission_ns_per_op,
            admission_budget_ns,
            admission_passed,
            board_iterations,
            board_ns_per_op,
            board_budget_ns,
            board_passed,
            board.rendered_bytes,
            checksum,
        },
    );
    try stdout.interface.flush();
    if (!admission_passed) return error.TeamAdmissionLatencyRegression;
    if (!board_passed) return error.TeamBoardLatencyRegression;
}
