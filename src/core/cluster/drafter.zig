const std = @import("std");
const capabilities = @import("capabilities.zig");
const identity = @import("identity.zig");
const session_pin = @import("session_pin.zig");

pub const abi_version = session_pin.drafter_abi_version;
pub const max_proposal_width: u8 = 8;

pub const Registration = struct {
    kind: capabilities.DrafterKind,
    checkpoint_digest: identity.Digest,
    implementation_digest: identity.Digest,
    primary_source_digest: identity.Digest = identity.zero_digest,
    version: u16 = abi_version,

    pub fn validate(self: Registration) RegistrationError!void {
        if (self.version != abi_version) return error.UnsupportedAbi;
        if (identity.isZero(self.implementation_digest)) return error.MissingImplementationDigest;
        if (self.kind == .serial) {
            if (!identity.isZero(self.checkpoint_digest)) return error.SerialCheckpointPresent;
        } else if (identity.isZero(self.checkpoint_digest)) {
            return error.MissingCheckpoint;
        }
        if (self.kind == .dspark2 and identity.isZero(self.primary_source_digest)) {
            return error.MissingDspark2PrimarySource;
        }
    }
};

pub const RegistrationError = error{
    UnsupportedAbi,
    MissingImplementationDigest,
    SerialCheckpointPresent,
    MissingCheckpoint,
    MissingDspark2PrimarySource,
};

pub const Snapshot = struct {
    sequence: u64,
    state_digest: identity.Digest,
};

pub const PrepareRequest = struct {
    session_generation: u64,
    context_profile_digest: identity.Digest,
    target_representation_digest: identity.Digest,
    prompt_state_digest: identity.Digest,
};

pub const ProposalRequest = struct {
    pending_token: u32,
    target_hidden_tap_digest: ?identity.Digest = null,
    max_width: u8,
    budget_micros: u64,
};

pub const Proposal = struct {
    tokens: [max_proposal_width]u32 = [_]u32{0} ** max_proposal_width,
    confidence: [max_proposal_width]f32 = [_]f32{0} ** max_proposal_width,
    len: u8 = 0,
    snapshot: Snapshot,
    proposal_state_digest: identity.Digest,

    pub fn validate(self: Proposal) ProposalError!void {
        if (self.len > max_proposal_width) return error.WidthExceeded;
        if (identity.isZero(self.snapshot.state_digest)) return error.MissingSnapshotDigest;
        if (identity.isZero(self.proposal_state_digest)) return error.MissingProposalStateDigest;
        for (self.confidence[0..self.len]) |value| {
            if (!std.math.isFinite(value) or value < 0.0 or value > 1.0) return error.InvalidConfidence;
        }
    }

    pub fn tokenSlice(self: *const Proposal) []const u32 {
        return self.tokens[0..self.len];
    }
};

pub const ProposalError = error{
    WidthExceeded,
    MissingSnapshotDigest,
    MissingProposalStateDigest,
    InvalidConfidence,
};

pub const CommitRequest = struct {
    accepted_prefix: u8,
    target_bonus_token: u32,
    target_state_digest: identity.Digest,
};

pub const Metrics = struct {
    rounds: u64 = 0,
    zero_draft_rounds: u64 = 0,
    proposed_tokens: u64 = 0,
    accepted_tokens: u64 = 0,
    full_accept_rounds: u64 = 0,
    rollback_rounds: u64 = 0,
    draft_micros: u64 = 0,
    verify_micros: u64 = 0,
    rollback_micros: u64 = 0,
};

pub const VTable = struct {
    prepare: *const fn (context: *anyopaque, request: PrepareRequest) anyerror!Snapshot,
    propose: *const fn (context: *anyopaque, request: ProposalRequest) anyerror!Proposal,
    commit: *const fn (context: *anyopaque, request: CommitRequest) anyerror!void,
    rollback: *const fn (context: *anyopaque, snapshot: Snapshot) anyerror!void,
    metrics: *const fn (context: *anyopaque) Metrics,
};

/// Proposal engines are deliberately unable to emit target tokens through this
/// ABI. The target verifier owns `VerifierOutcome` and the caller owns output.
pub const Drafter = struct {
    context: *anyopaque,
    vtable: *const VTable,
    registration: Registration,

    pub fn prepare(self: Drafter, request: PrepareRequest) !Snapshot {
        try self.registration.validate();
        return self.vtable.prepare(self.context, request);
    }

    pub fn propose(self: Drafter, request: ProposalRequest) !Proposal {
        if (request.max_width > max_proposal_width) return error.WidthExceeded;
        var result = try self.vtable.propose(self.context, request);
        if (result.len > request.max_width) return error.ProposalExceedsBudget;
        try result.validate();
        return result;
    }

    pub fn metrics(self: Drafter) Metrics {
        return self.vtable.metrics(self.context);
    }
};

pub const VerifierOutcome = struct {
    accepted_prefix: u8,
    target_bonus_token: u32,
    target_state_digest: identity.Digest,
};

pub const ReconcileAction = union(enum) {
    zero_draft,
    full_accept: struct { accepted: u8 },
    partial_accept_rollback: struct { accepted: u8, rejected: u8 },
};

pub const ReconcileError = error{
    AcceptedPrefixExceedsProposal,
    MissingTargetStateDigest,
};

pub fn reconcile(drafter: Drafter, proposal: Proposal, outcome: VerifierOutcome) !ReconcileAction {
    try proposal.validate();
    if (outcome.accepted_prefix > proposal.len) return error.AcceptedPrefixExceedsProposal;
    if (identity.isZero(outcome.target_state_digest)) return error.MissingTargetStateDigest;

    const commit_request = CommitRequest{
        .accepted_prefix = outcome.accepted_prefix,
        .target_bonus_token = outcome.target_bonus_token,
        .target_state_digest = outcome.target_state_digest,
    };
    if (proposal.len == 0) {
        try drafter.vtable.commit(drafter.context, commit_request);
        return .zero_draft;
    }
    if (outcome.accepted_prefix == proposal.len) {
        try drafter.vtable.commit(drafter.context, commit_request);
        return .{ .full_accept = .{ .accepted = proposal.len } };
    }

    try drafter.vtable.rollback(drafter.context, proposal.snapshot);
    try drafter.vtable.commit(drafter.context, commit_request);
    return .{ .partial_accept_rollback = .{
        .accepted = outcome.accepted_prefix,
        .rejected = proposal.len - outcome.accepted_prefix,
    } };
}

pub const WidthCostModel = struct {
    serial_target_token_ms: f64,
    draft_token_ms: f64,
    verify_base_ms: f64,
    verify_token_ms: f64,
    conditional_acceptance: [max_proposal_width]f64,

    pub fn chooseWidth(self: WidthCostModel, allowed_max: u8) u8 {
        const capped = @min(allowed_max, max_proposal_width);
        if (!validPositive(self.serial_target_token_ms)) return 0;
        var best_width: u8 = 0;
        var best_ms_per_committed = self.serial_target_token_ms;
        var survival: f64 = 1.0;
        var expected_accepted: f64 = 0.0;

        var width: u8 = 1;
        while (width <= capped) : (width += 1) {
            const conditional = self.conditional_acceptance[width - 1];
            if (!std.math.isFinite(conditional) or conditional < 0.0 or conditional > 1.0) break;
            survival *= conditional;
            expected_accepted += survival;
            const expected_committed = 1.0 + expected_accepted;
            const cost = self.verify_base_ms +
                @as(f64, @floatFromInt(width)) * (self.draft_token_ms + self.verify_token_ms);
            if (!validPositive(cost)) continue;
            const cost_per_committed = cost / expected_committed;
            if (cost_per_committed < best_ms_per_committed) {
                best_ms_per_committed = cost_per_committed;
                best_width = width;
            }
        }
        return best_width;
    }
};

fn validPositive(value: f64) bool {
    return std.math.isFinite(value) and value > 0.0;
}

const Mock = struct {
    rollback_count: u32 = 0,
    commit_count: u32 = 0,

    fn prepare(_: *anyopaque, _: PrepareRequest) anyerror!Snapshot {
        return .{ .sequence = 1, .state_digest = identity.sha256("snapshot") };
    }

    fn propose(_: *anyopaque, _: ProposalRequest) anyerror!Proposal {
        return testProposal(3);
    }

    fn commit(context: *anyopaque, _: CommitRequest) anyerror!void {
        const self: *Mock = @ptrCast(@alignCast(context));
        self.commit_count += 1;
    }

    fn rollback(context: *anyopaque, _: Snapshot) anyerror!void {
        const self: *Mock = @ptrCast(@alignCast(context));
        self.rollback_count += 1;
    }

    fn metrics(_: *anyopaque) Metrics {
        return .{};
    }
};

const mock_vtable = VTable{
    .prepare = Mock.prepare,
    .propose = Mock.propose,
    .commit = Mock.commit,
    .rollback = Mock.rollback,
    .metrics = Mock.metrics,
};

fn testDrafter(mock: *Mock) Drafter {
    return .{
        .context = mock,
        .vtable = &mock_vtable,
        .registration = .{
            .kind = .native_mtp,
            .checkpoint_digest = identity.sha256("mtp-checkpoint"),
            .implementation_digest = identity.sha256("mtp-implementation"),
        },
    };
}

fn testProposal(len: u8) Proposal {
    var result = Proposal{
        .snapshot = .{ .sequence = 2, .state_digest = identity.sha256("snapshot") },
        .proposal_state_digest = identity.sha256("proposal-state"),
    };
    result.len = len;
    for (0..len) |index| {
        result.tokens[index] = @intCast(100 + index);
        result.confidence[index] = 0.9;
    }
    return result;
}

test "full acceptance commits without rollback" {
    var mock = Mock{};
    const action = try reconcile(testDrafter(&mock), testProposal(3), .{
        .accepted_prefix = 3,
        .target_bonus_token = 200,
        .target_state_digest = identity.sha256("target-state"),
    });
    try std.testing.expect(action == .full_accept);
    try std.testing.expectEqual(@as(u32, 0), mock.rollback_count);
    try std.testing.expectEqual(@as(u32, 1), mock.commit_count);
}

test "partial acceptance rolls back exactly once before commit" {
    var mock = Mock{};
    const action = try reconcile(testDrafter(&mock), testProposal(3), .{
        .accepted_prefix = 1,
        .target_bonus_token = 201,
        .target_state_digest = identity.sha256("target-state"),
    });
    try std.testing.expect(action == .partial_accept_rollback);
    try std.testing.expectEqual(@as(u32, 1), mock.rollback_count);
    try std.testing.expectEqual(@as(u32, 1), mock.commit_count);
}

test "DSpark 2 cannot register without a pinned primary source" {
    var registration = Registration{
        .kind = .dspark2,
        .checkpoint_digest = identity.sha256("dspark2-checkpoint"),
        .implementation_digest = identity.sha256("dspark2-implementation"),
    };
    try std.testing.expectError(error.MissingDspark2PrimarySource, registration.validate());
    registration.primary_source_digest = identity.sha256("primary-source");
    try registration.validate();
}

test "adaptive width can choose true serial or a speculative block" {
    const slow_draft = WidthCostModel{
        .serial_target_token_ms = 10,
        .draft_token_ms = 20,
        .verify_base_ms = 10,
        .verify_token_ms = 2,
        .conditional_acceptance = [_]f64{0.9} ** max_proposal_width,
    };
    try std.testing.expectEqual(@as(u8, 0), slow_draft.chooseWidth(8));

    const useful_draft = WidthCostModel{
        .serial_target_token_ms = 20,
        .draft_token_ms = 0.5,
        .verify_base_ms = 4,
        .verify_token_ms = 0.5,
        .conditional_acceptance = [_]f64{0.95} ** max_proposal_width,
    };
    try std.testing.expect(useful_draft.chooseWidth(8) > 0);
}
