const std = @import("std");
const capabilities = @import("capabilities.zig");
const context_profile = @import("context_profile.zig");
const session_pin = @import("session_pin.zig");

pub const Health = enum {
    ready,
    draining,
    unhealthy,
};

pub const NodeSnapshot = struct {
    capabilities: *const capabilities.Capabilities,
    health: Health,
    queue_ms: f64,
    prefill_tokens_per_second: f64,
    decode_tokens_per_second: f64,
    state_affinity: bool = false,
    prefix_affinity: bool = false,
};

pub const Request = struct {
    projected_context_tokens: u32,
    expected_output_tokens: u32,
    allow_experimental_profiles: bool = false,
    need_prefill: bool = true,
    need_decode: bool = true,
    drafter: capabilities.DrafterKind = .serial,
    existing_pin: ?*const session_pin.Pin = null,
};

pub const Route = struct {
    node_index: usize,
    profile: *const context_profile.Profile,
    estimated_ms: f64,
};

pub const RouteError = error{
    ContextTooLarge,
    ExperimentalProfileRequired,
    PinnedProfileMissing,
    PinnedContextOverflow,
    NoCompatibleNode,
};

pub fn selectNode(nodes: []const NodeSnapshot, request: Request) RouteError!Route {
    const profile = try resolveProfile(request);
    var best: ?Route = null;

    for (nodes, 0..) |node, index| {
        if (node.health != .ready) continue;
        const caps = node.capabilities.*;
        if (request.need_prefill and !caps.can_prefill) continue;
        if (request.need_decode and !caps.can_decode) continue;
        if (!caps.supportsProfile(profile)) continue;
        if (!caps.supportsDrafter(request.drafter)) continue;
        if (request.existing_pin) |pin| {
            if (pin.mismatch(caps) != null) continue;
        }

        const estimate = estimatedNodeLatency(node, request);
        const candidate = Route{ .node_index = index, .profile = profile, .estimated_ms = estimate };
        if (best == null or routeLess(candidate, best.?, nodes)) best = candidate;
    }

    return best orelse error.NoCompatibleNode;
}

fn resolveProfile(request: Request) RouteError!*const context_profile.Profile {
    if (request.existing_pin) |pin| {
        const profile = context_profile.find(pin.context_profile_id) orelse return error.PinnedProfileMissing;
        if (request.projected_context_tokens > profile.advertised_max_tokens) return error.PinnedContextOverflow;
        return profile;
    }
    return context_profile.selectSmallest(
        request.projected_context_tokens,
        request.allow_experimental_profiles,
    ) catch |err| switch (err) {
        error.ContextTooLarge => error.ContextTooLarge,
        error.ExperimentalProfileRequired => error.ExperimentalProfileRequired,
    };
}

fn estimatedNodeLatency(node: NodeSnapshot, request: Request) f64 {
    var estimate = @max(node.queue_ms, 0.0);
    if (request.need_prefill) {
        if (node.prefill_tokens_per_second <= 0.0) return std.math.inf(f64);
        estimate += @as(f64, @floatFromInt(request.projected_context_tokens)) * 1_000.0 /
            node.prefill_tokens_per_second;
    }
    if (request.need_decode) {
        if (node.decode_tokens_per_second <= 0.0) return std.math.inf(f64);
        estimate += @as(f64, @floatFromInt(request.expected_output_tokens)) * 1_000.0 /
            node.decode_tokens_per_second;
    }
    if (node.prefix_affinity) estimate = @max(0.0, estimate - 2_000.0);
    if (node.state_affinity) estimate = @max(0.0, estimate - 5_000.0);
    return estimate;
}

fn routeLess(candidate: Route, current: Route, nodes: []const NodeSnapshot) bool {
    if (candidate.estimated_ms < current.estimated_ms) return true;
    if (candidate.estimated_ms > current.estimated_ms) return false;
    return std.mem.order(
        u8,
        nodes[candidate.node_index].capabilities.node_id,
        nodes[current.node_index].capabilities.node_id,
    ) == .lt;
}

pub const BreakEven = struct {
    queue_wait_prefill_ms: f64,
    prefill_compute_ms: f64,
    overlapped_transfer_ms: f64,
    transfer_tail_ms: f64,
    import_validation_ms: f64,
    first_decode_ms: f64,
    local_queue_wait_ms: f64,
    local_prefill_ms: f64,
    local_first_decode_ms: f64,
    required_margin_fraction: f64 = 0.10,

    pub fn distributedTotalMs(self: BreakEven) f64 {
        return self.queue_wait_prefill_ms +
            @max(self.prefill_compute_ms, self.overlapped_transfer_ms) +
            self.transfer_tail_ms +
            self.import_validation_ms +
            self.first_decode_ms;
    }

    pub fn localTotalMs(self: BreakEven) f64 {
        return self.local_queue_wait_ms + self.local_prefill_ms + self.local_first_decode_ms;
    }

    pub fn shouldDisaggregate(self: BreakEven) bool {
        if (self.required_margin_fraction < 0.0) return false;
        return self.distributedTotalMs() * (1.0 + self.required_margin_fraction) < self.localTotalMs();
    }
};

pub const TransferEstimate = struct {
    overlapped_transfer_ms: f64,
    transfer_tail_ms: f64,
    import_validation_ms: f64,

    pub fn valid(self: TransferEstimate) bool {
        return finiteNonNegative(self.overlapped_transfer_ms) and
            finiteNonNegative(self.transfer_tail_ms) and
            finiteNonNegative(self.import_validation_ms);
    }
};

pub const TransferEstimator = struct {
    context: ?*anyopaque = null,
    estimate_fn: *const fn (
        context: ?*anyopaque,
        source: *const capabilities.Capabilities,
        destination: *const capabilities.Capabilities,
        state_bytes: u64,
    ) ?TransferEstimate,

    pub fn estimate(
        self: TransferEstimator,
        source: *const capabilities.Capabilities,
        destination: *const capabilities.Capabilities,
        state_bytes: u64,
    ) ?TransferEstimate {
        return self.estimate_fn(self.context, source, destination, state_bytes);
    }
};

pub const PairRequest = struct {
    request: Request,
    logical_state_bytes: u64,
    allow_cross_backend: bool = false,
    required_margin_fraction: f64 = 0.10,
};

pub const PairRoute = struct {
    prefill_node_index: usize,
    decode_node_index: usize,
    profile: *const context_profile.Profile,
    estimated_ttft_ms: f64,
    local_comparator_ms: f64,
};

pub const PairError = RouteError || error{
    InvalidPairRequest,
    NoCompatiblePair,
    NoBeneficialPair,
};

pub fn selectPair(
    nodes: []const NodeSnapshot,
    pair_request: PairRequest,
    transfer_estimator: TransferEstimator,
) PairError!PairRoute {
    if (pair_request.logical_state_bytes == 0 or
        !finiteNonNegative(pair_request.required_margin_fraction))
    {
        return error.InvalidPairRequest;
    }
    const profile = try resolveProfile(pair_request.request);
    const local_comparator = bestLocalTtft(nodes, pair_request.request, profile);
    var compatible_pair_seen = false;
    var best: ?PairRoute = null;

    for (nodes, 0..) |source, source_index| {
        if (source.health != .ready or !source.capabilities.can_prefill or
            !source.capabilities.can_export_capsule or
            !source.capabilities.supportsProfile(profile) or
            source.prefill_tokens_per_second <= 0.0)
        {
            continue;
        }
        if (pair_request.request.existing_pin) |pin| {
            if (pin.mismatch(source.capabilities.*) != null) continue;
        }

        for (nodes, 0..) |destination, destination_index| {
            if (source_index == destination_index) continue;
            if (destination.health != .ready or !destination.capabilities.can_decode or
                !destination.capabilities.can_import_capsule or
                !destination.capabilities.supportsProfile(profile) or
                !destination.capabilities.supportsDrafter(pair_request.request.drafter) or
                destination.decode_tokens_per_second <= 0.0)
            {
                continue;
            }
            if (pair_request.request.existing_pin) |pin| {
                if (pin.mismatch(destination.capabilities.*) != null) continue;
            }
            if (capabilities.capsuleMismatch(
                source.capabilities.*,
                destination.capabilities.*,
                profile,
                pair_request.allow_cross_backend,
            ) != null) continue;

            const transfer = transfer_estimator.estimate(
                source.capabilities,
                destination.capabilities,
                pair_request.logical_state_bytes,
            ) orelse continue;
            if (!transfer.valid()) continue;
            compatible_pair_seen = true;

            const prefill_ms = @as(f64, @floatFromInt(pair_request.request.projected_context_tokens)) * 1_000.0 /
                source.prefill_tokens_per_second;
            const first_decode_ms = 1_000.0 / destination.decode_tokens_per_second;
            const estimate = BreakEven{
                .queue_wait_prefill_ms = @max(source.queue_ms, 0.0) + @max(destination.queue_ms, 0.0),
                .prefill_compute_ms = prefill_ms,
                .overlapped_transfer_ms = transfer.overlapped_transfer_ms,
                .transfer_tail_ms = transfer.transfer_tail_ms,
                .import_validation_ms = transfer.import_validation_ms,
                .first_decode_ms = first_decode_ms,
                .local_queue_wait_ms = 0,
                .local_prefill_ms = local_comparator,
                .local_first_decode_ms = 0,
                .required_margin_fraction = pair_request.required_margin_fraction,
            };
            if (!estimate.shouldDisaggregate()) continue;

            const candidate = PairRoute{
                .prefill_node_index = source_index,
                .decode_node_index = destination_index,
                .profile = profile,
                .estimated_ttft_ms = estimate.distributedTotalMs(),
                .local_comparator_ms = local_comparator,
            };
            if (best == null or pairRouteLess(candidate, best.?, nodes)) best = candidate;
        }
    }

    if (best) |route| return route;
    if (!compatible_pair_seen) return error.NoCompatiblePair;
    return error.NoBeneficialPair;
}

fn bestLocalTtft(
    nodes: []const NodeSnapshot,
    request: Request,
    profile: *const context_profile.Profile,
) f64 {
    var best = std.math.inf(f64);
    for (nodes) |node| {
        if (node.health != .ready or !node.capabilities.can_prefill or !node.capabilities.can_decode) continue;
        if (!node.capabilities.supportsProfile(profile) or !node.capabilities.supportsDrafter(request.drafter)) continue;
        if (node.prefill_tokens_per_second <= 0.0 or node.decode_tokens_per_second <= 0.0) continue;
        if (request.existing_pin) |pin| if (pin.mismatch(node.capabilities.*) != null) continue;
        var estimate = @max(node.queue_ms, 0.0) +
            @as(f64, @floatFromInt(request.projected_context_tokens)) * 1_000.0 /
                node.prefill_tokens_per_second +
            1_000.0 / node.decode_tokens_per_second;
        if (node.prefix_affinity) estimate = @max(0.0, estimate - 2_000.0);
        if (node.state_affinity) estimate = @max(0.0, estimate - 5_000.0);
        best = @min(best, estimate);
    }
    return best;
}

fn pairRouteLess(candidate: PairRoute, current: PairRoute, nodes: []const NodeSnapshot) bool {
    if (candidate.estimated_ttft_ms < current.estimated_ttft_ms) return true;
    if (candidate.estimated_ttft_ms > current.estimated_ttft_ms) return false;
    const source_order = std.mem.order(
        u8,
        nodes[candidate.prefill_node_index].capabilities.node_id,
        nodes[current.prefill_node_index].capabilities.node_id,
    );
    if (source_order != .eq) return source_order == .lt;
    return std.mem.order(
        u8,
        nodes[candidate.decode_node_index].capabilities.node_id,
        nodes[current.decode_node_index].capabilities.node_id,
    ) == .lt;
}

fn finiteNonNegative(value: f64) bool {
    return std.math.isFinite(value) and value >= 0.0;
}

fn testCapabilities(node_id: []const u8, profile_ids: []const []const u8) capabilities.Capabilities {
    const identity = @import("identity.zig");
    return .{
        .node_id = node_id,
        .node_kind = .development,
        .backend = .mock,
        .backend_build_digest = identity.sha256("build"),
        .state_abi_digest = identity.sha256("state"),
        .model_digest = identity.sha256("model"),
        .tokenizer_digest = identity.sha256("tokenizer"),
        .chat_template_digest = identity.sha256("template"),
        .target = .{ .dtype = .bf16, .quantization = .none, .tensor_layout_digest = identity.sha256("layout") },
        .profile_mask = capabilities.profileMask(profile_ids),
        .drafter_mask = capabilities.drafterMask(&.{ .serial, .native_mtp }),
        .can_prefill = true,
        .can_decode = true,
    };
}

test "router selects the smallest supported profile and best ready node" {
    const native_only = [_][]const u8{"native-262k"};
    const long = [_][]const u8{ "native-262k", "yarn-524k", "yarn-1010k" };
    const node_a = testCapabilities("spark-one", &native_only);
    const node_b = testCapabilities("spark-two", &long);
    const nodes = [_]NodeSnapshot{
        .{ .capabilities = &node_a, .health = .ready, .queue_ms = 1, .prefill_tokens_per_second = 1_000, .decode_tokens_per_second = 20 },
        .{ .capabilities = &node_b, .health = .ready, .queue_ms = 20, .prefill_tokens_per_second = 900, .decode_tokens_per_second = 18 },
    };

    const route = try selectNode(&nodes, .{ .projected_context_tokens = 400_000, .expected_output_tokens = 128 });
    try std.testing.expectEqual(@as(usize, 1), route.node_index);
    try std.testing.expectEqualStrings("yarn-524k", route.profile.id);
}

test "router never silently crosses an existing session pin" {
    const profiles = [_][]const u8{"native-262k"};
    const exact = testCapabilities("decode-a", &profiles);
    var different = testCapabilities("decode-b", &profiles);
    different.target.quantization = .nvfp4;
    const sampling = session_pin.SamplingPin{
        .mode = .greedy,
        .config_digest = @import("identity.zig").sha256("greedy"),
        .rng_state_version = 1,
        .rng_stream_id = [_]u8{1} ** 16,
    };
    const pin = session_pin.fromCapabilities(exact, context_profile.find("native-262k").?, .{}, sampling, 1);
    const nodes = [_]NodeSnapshot{
        .{ .capabilities = &different, .health = .ready, .queue_ms = 0, .prefill_tokens_per_second = 10_000, .decode_tokens_per_second = 100 },
        .{ .capabilities = &exact, .health = .ready, .queue_ms = 10, .prefill_tokens_per_second = 1_000, .decode_tokens_per_second = 20, .state_affinity = true },
    };
    const route = try selectNode(&nodes, .{
        .projected_context_tokens = 8_000,
        .expected_output_tokens = 64,
        .existing_pin = &pin,
    });
    try std.testing.expectEqual(@as(usize, 1), route.node_index);
}

test "P/D break-even requires a conservative margin" {
    const clear_win = BreakEven{
        .queue_wait_prefill_ms = 10,
        .prefill_compute_ms = 100,
        .overlapped_transfer_ms = 80,
        .transfer_tail_ms = 10,
        .import_validation_ms = 5,
        .first_decode_ms = 5,
        .local_queue_wait_ms = 100,
        .local_prefill_ms = 100,
        .local_first_decode_ms = 5,
    };
    try std.testing.expect(clear_win.shouldDisaggregate());

    var marginal = clear_win;
    marginal.local_queue_wait_ms = 25;
    try std.testing.expect(!marginal.shouldDisaggregate());
}

test "pair selector chooses a beneficial homogeneous P/D route" {
    const profiles = [_][]const u8{"native-262k"};
    var prefill = testCapabilities("prefill", &profiles);
    prefill.can_decode = false;
    prefill.can_export_capsule = true;
    prefill.capsule_version = capabilities.capsule_protocol_version;
    var decode = testCapabilities("decode", &profiles);
    decode.can_prefill = false;
    decode.can_import_capsule = true;
    decode.capsule_version = capabilities.capsule_protocol_version;
    var local = testCapabilities("local", &profiles);
    local.can_export_capsule = false;
    local.can_import_capsule = false;
    const nodes = [_]NodeSnapshot{
        .{ .capabilities = &prefill, .health = .ready, .queue_ms = 0, .prefill_tokens_per_second = 1_000, .decode_tokens_per_second = 0 },
        .{ .capabilities = &decode, .health = .ready, .queue_ms = 0, .prefill_tokens_per_second = 0, .decode_tokens_per_second = 100 },
        .{ .capabilities = &local, .health = .ready, .queue_ms = 0, .prefill_tokens_per_second = 100, .decode_tokens_per_second = 10 },
    };
    const Estimator = struct {
        fn estimate(
            _: ?*anyopaque,
            _: *const capabilities.Capabilities,
            _: *const capabilities.Capabilities,
            _: u64,
        ) ?TransferEstimate {
            return .{ .overlapped_transfer_ms = 10, .transfer_tail_ms = 2, .import_validation_ms = 1 };
        }
    };
    const route = try selectPair(&nodes, .{
        .request = .{ .projected_context_tokens = 1_000, .expected_output_tokens = 128 },
        .logical_state_bytes = 1024,
    }, .{ .estimate_fn = Estimator.estimate });
    try std.testing.expectEqual(@as(usize, 0), route.prefill_node_index);
    try std.testing.expectEqual(@as(usize, 1), route.decode_node_index);
    try std.testing.expect(route.estimated_ttft_ms < route.local_comparator_ms);
}

test "pair selector keeps cross-backend handoff disabled by default" {
    const profiles = [_][]const u8{"native-262k"};
    var prefill = testCapabilities("prefill", &profiles);
    prefill.can_decode = false;
    prefill.can_export_capsule = true;
    prefill.capsule_version = capabilities.capsule_protocol_version;
    var decode = testCapabilities("decode", &profiles);
    decode.backend = .mlx;
    decode.can_prefill = false;
    decode.can_import_capsule = true;
    decode.capsule_version = capabilities.capsule_protocol_version;
    const nodes = [_]NodeSnapshot{
        .{ .capabilities = &prefill, .health = .ready, .queue_ms = 0, .prefill_tokens_per_second = 1_000, .decode_tokens_per_second = 0 },
        .{ .capabilities = &decode, .health = .ready, .queue_ms = 0, .prefill_tokens_per_second = 0, .decode_tokens_per_second = 100 },
    };
    const Estimator = struct {
        fn estimate(
            _: ?*anyopaque,
            _: *const capabilities.Capabilities,
            _: *const capabilities.Capabilities,
            _: u64,
        ) ?TransferEstimate {
            return .{ .overlapped_transfer_ms = 1, .transfer_tail_ms = 1, .import_validation_ms = 1 };
        }
    };
    try std.testing.expectError(error.NoCompatiblePair, selectPair(&nodes, .{
        .request = .{ .projected_context_tokens = 1_000, .expected_output_tokens = 64 },
        .logical_state_bytes = 1024,
    }, .{ .estimate_fn = Estimator.estimate }));
}
