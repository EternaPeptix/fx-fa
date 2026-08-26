const std = @import("std");
const identity = @import("identity.zig");

pub const max_store_entries: usize = 64;

pub const ToolClass = enum {
    pure_local,
    pure_expensive,
    idempotent_external_get,
    nondeterministic_read,
    mutation,
};

pub const Mode = enum {
    native_structured,
    programmatic_shadow,
};

pub const Metadata = struct {
    name: []const u8,
    version_digest: identity.Digest,
    class: ToolClass,
    pure: bool,
    deterministic: bool,
    cancelable: bool,
    secret_input: bool = false,
    secret_result: bool = false,
    max_parallel: u8,
    timeout_ms: u32,
    ttl_ms: u32,
    max_argument_bytes: u32,
    max_result_bytes: u32,

    pub fn validate(self: Metadata) MetadataError!void {
        if (self.name.len == 0) return error.EmptyName;
        if (identity.isZero(self.version_digest)) return error.MissingVersionDigest;
        if (self.max_parallel == 0 or self.max_parallel > max_store_entries) return error.InvalidParallelLimit;
        if (self.timeout_ms == 0 or self.ttl_ms == 0) return error.InvalidTimeLimit;
        if (self.max_argument_bytes == 0 or self.max_result_bytes == 0) return error.InvalidSizeLimit;
    }
};

pub const MetadataError = error{
    EmptyName,
    MissingVersionDigest,
    InvalidParallelLimit,
    InvalidTimeLimit,
    InvalidSizeLimit,
};

pub const Policy = struct {
    allow_expensive_pure: bool = false,
    allow_external_get: bool = false,

    pub fn ineligibleReason(self: Policy, metadata: Metadata, _: Mode) ?IneligibleReason {
        metadata.validate() catch return .invalid_metadata;
        if (metadata.secret_input or metadata.secret_result) return .secret_bearing;
        if (!metadata.pure) return .not_pure;
        if (!metadata.deterministic) return .not_deterministic;
        if (!metadata.cancelable) return .not_cancelable;
        return switch (metadata.class) {
            .pure_local => null,
            .pure_expensive => if (self.allow_expensive_pure) null else .expensive_disabled,
            .idempotent_external_get => if (self.allow_external_get) null else .external_get_disabled,
            .nondeterministic_read => .nondeterministic_class,
            .mutation => .mutating_class,
        };
    }

    pub fn eligible(self: Policy, metadata: Metadata, mode: Mode) bool {
        return self.ineligibleReason(metadata, mode) == null;
    }
};

pub const IneligibleReason = enum {
    invalid_metadata,
    secret_bearing,
    not_pure,
    not_deterministic,
    not_cancelable,
    expensive_disabled,
    external_get_disabled,
    nondeterministic_class,
    mutating_class,
};

pub const Key = struct {
    digest: identity.Digest,

    pub fn eql(left: Key, right: Key) bool {
        return identity.eql(left.digest, right.digest);
    }
};

/// Canonical arguments are produced by the ordinary tool serializer. Only the
/// digest is retained by the speculative ledger; argument text and secrets are
/// not persisted here.
pub fn canonicalKey(
    session_generation: u64,
    tool_name: []const u8,
    tool_version_digest: identity.Digest,
    canonical_arguments: []const u8,
    multiplicity: u32,
) Key {
    var hasher = identity.Sha256.init(.{});
    hasher.update("apodex-spec-tool-key-v1\x00");
    identity.updateU64(&hasher, session_generation);
    identity.updateU32(&hasher, @intCast(tool_name.len));
    hasher.update(tool_name);
    hasher.update(&tool_version_digest);
    identity.updateU32(&hasher, @intCast(canonical_arguments.len));
    hasher.update(canonical_arguments);
    identity.updateU32(&hasher, multiplicity);
    return .{ .digest = identity.finish(hasher) };
}

pub const EntryState = enum {
    in_flight,
    ready,
    claimed,
    cancelled,
};

pub const Entry = struct {
    key: Key,
    session_generation: u64,
    state: EntryState,
    expires_at_ms: u64,
    result_limit: u32,
    result_digest: identity.Digest = identity.zero_digest,
    result_bytes: u32 = 0,
};

pub const Limits = struct {
    max_entries: u8 = 32,
    max_in_flight: u8 = 8,
    max_dispatches_per_generation: u8 = 32,

    pub fn validate(self: Limits) StoreError!void {
        if (self.max_entries == 0 or self.max_entries > max_store_entries) return error.InvalidLimits;
        if (self.max_in_flight == 0 or self.max_in_flight > self.max_entries) return error.InvalidLimits;
        if (self.max_dispatches_per_generation == 0 or self.max_dispatches_per_generation > self.max_entries) {
            return error.InvalidLimits;
        }
    }
};

pub const ReserveResult = enum {
    launched,
    already_present,
};

pub const Receipt = struct {
    result_digest: identity.Digest,
    result_bytes: u32,
};

pub const ClaimResult = union(enum) {
    hit: Receipt,
    miss,
};

pub const StoreError = error{
    InvalidLimits,
    IneligibleTool,
    ArgumentTooLarge,
    StoreFull,
    InFlightLimit,
    GenerationDispatchLimit,
    EntryMissing,
    EntryNotInFlight,
    ResultTooLarge,
    MissingResultDigest,
    ExpirationOverflow,
};

pub const Store = struct {
    entries: [max_store_entries]?Entry = [_]?Entry{null} ** max_store_entries,
    limits: Limits,

    pub fn init(limits: Limits) StoreError!Store {
        try limits.validate();
        return .{ .limits = limits };
    }

    pub fn reserve(
        self: *Store,
        policy: Policy,
        mode: Mode,
        metadata: Metadata,
        key: Key,
        session_generation: u64,
        argument_bytes: usize,
        now_ms: u64,
    ) StoreError!ReserveResult {
        if (!policy.eligible(metadata, mode)) return error.IneligibleTool;
        if (argument_bytes > metadata.max_argument_bytes) return error.ArgumentTooLarge;
        self.evictExpired(now_ms);
        if (self.find(key)) |_| return .already_present;
        if (self.countState(.in_flight) >= self.limits.max_in_flight) return error.InFlightLimit;
        if (self.countGeneration(session_generation) >= self.limits.max_dispatches_per_generation) {
            return error.GenerationDispatchLimit;
        }
        const slot = self.findReusableSlot() orelse return error.StoreFull;
        const expires_at = std.math.add(u64, now_ms, metadata.ttl_ms) catch return error.ExpirationOverflow;
        slot.* = .{
            .key = key,
            .session_generation = session_generation,
            .state = .in_flight,
            .expires_at_ms = expires_at,
            .result_limit = metadata.max_result_bytes,
        };
        return .launched;
    }

    pub fn publish(
        self: *Store,
        key: Key,
        result_digest: identity.Digest,
        result_bytes: usize,
        now_ms: u64,
    ) StoreError!void {
        self.evictExpired(now_ms);
        const entry = self.find(key) orelse return error.EntryMissing;
        if (entry.state != .in_flight) return error.EntryNotInFlight;
        if (result_bytes > entry.result_limit) return error.ResultTooLarge;
        if (identity.isZero(result_digest)) return error.MissingResultDigest;
        entry.result_digest = result_digest;
        entry.result_bytes = @intCast(result_bytes);
        entry.state = .ready;
    }

    /// A miss is deliberately ordinary control flow. The normal execution
    /// point runs the real tool whenever speculative work is absent, pending,
    /// expired, cancelled, or already claimed.
    pub fn claim(self: *Store, key: Key, now_ms: u64) ClaimResult {
        self.evictExpired(now_ms);
        const entry = self.find(key) orelse return .miss;
        if (entry.state != .ready) return .miss;
        const receipt = Receipt{
            .result_digest = entry.result_digest,
            .result_bytes = entry.result_bytes,
        };
        entry.state = .claimed;
        return .{ .hit = receipt };
    }

    pub fn cancelGeneration(self: *Store, session_generation: u64) usize {
        var cancelled: usize = 0;
        for (self.activeEntries()) |*maybe_entry| {
            if (maybe_entry.*) |*entry| {
                if (entry.session_generation != session_generation) continue;
                if (entry.state != .in_flight and entry.state != .ready) continue;
                entry.state = .cancelled;
                cancelled += 1;
            }
        }
        return cancelled;
    }

    pub fn evictExpired(self: *Store, now_ms: u64) void {
        for (self.activeEntries()) |*maybe_entry| {
            if (maybe_entry.*) |entry| {
                if ((entry.state == .in_flight or entry.state == .ready) and now_ms >= entry.expires_at_ms) {
                    maybe_entry.* = null;
                }
            }
        }
    }

    fn activeEntries(self: *Store) []?Entry {
        return self.entries[0..self.limits.max_entries];
    }

    fn find(self: *Store, key: Key) ?*Entry {
        for (self.activeEntries()) |*maybe_entry| {
            if (maybe_entry.*) |*entry| {
                if (entry.key.eql(key)) return entry;
            }
        }
        return null;
    }

    fn findReusableSlot(self: *Store) ?*?Entry {
        for (self.activeEntries()) |*maybe_entry| {
            if (maybe_entry.* == null) return maybe_entry;
            const state = maybe_entry.*.?.state;
            if (state == .claimed or state == .cancelled) return maybe_entry;
        }
        return null;
    }

    fn countState(self: *Store, state: EntryState) usize {
        var count: usize = 0;
        for (self.activeEntries()) |maybe_entry| {
            if (maybe_entry) |entry| if (entry.state == state) {
                count += 1;
            };
        }
        return count;
    }

    fn countGeneration(self: *Store, generation: u64) usize {
        var count: usize = 0;
        for (self.activeEntries()) |maybe_entry| {
            if (maybe_entry) |entry| {
                if (entry.session_generation == generation and entry.state != .cancelled) count += 1;
            }
        }
        return count;
    }
};

fn pureMetadata() Metadata {
    return .{
        .name = "calculator",
        .version_digest = identity.sha256("calculator-v1"),
        .class = .pure_local,
        .pure = true,
        .deterministic = true,
        .cancelable = true,
        .max_parallel = 2,
        .timeout_ms = 1_000,
        .ttl_ms = 5_000,
        .max_argument_bytes = 4_096,
        .max_result_bytes = 4_096,
    };
}

test "speculative tools are fail-closed by class and secret policy" {
    const policy = Policy{};
    const mode: Mode = .native_structured;
    var metadata = pureMetadata();
    try std.testing.expect(policy.eligible(metadata, mode));

    metadata.class = .mutation;
    try std.testing.expectEqual(IneligibleReason.mutating_class, policy.ineligibleReason(metadata, mode).?);
    metadata = pureMetadata();
    metadata.secret_input = true;
    try std.testing.expectEqual(IneligibleReason.secret_bearing, policy.ineligibleReason(metadata, mode).?);
    metadata = pureMetadata();
    metadata.class = .idempotent_external_get;
    try std.testing.expectEqual(IneligibleReason.external_get_disabled, policy.ineligibleReason(metadata, mode).?);
}

test "canonical key binds generation version arguments and multiplicity" {
    const version = identity.sha256("v1");
    const first = canonicalKey(1, "read", version, "{\"path\":\"a\"}", 0);
    const same = canonicalKey(1, "read", version, "{\"path\":\"a\"}", 0);
    const second_call = canonicalKey(1, "read", version, "{\"path\":\"a\"}", 1);
    const next_generation = canonicalKey(2, "read", version, "{\"path\":\"a\"}", 0);
    try std.testing.expect(first.eql(same));
    try std.testing.expect(!first.eql(second_call));
    try std.testing.expect(!first.eql(next_generation));
}

test "ready results are claim-once and misses preserve ordinary execution" {
    var store = try Store.init(.{ .max_entries = 4, .max_in_flight = 2, .max_dispatches_per_generation = 4 });
    const metadata = pureMetadata();
    const key = canonicalKey(9, metadata.name, metadata.version_digest, "{\"x\":1}", 0);
    try std.testing.expectEqual(ReserveResult.launched, try store.reserve(.{}, .native_structured, metadata, key, 9, 7, 100));
    try std.testing.expect(store.claim(key, 101) == .miss);
    try store.publish(key, identity.sha256("result"), 6, 102);
    const claimed = store.claim(key, 103);
    try std.testing.expect(claimed == .hit);
    try std.testing.expectEqual(@as(u32, 6), claimed.hit.result_bytes);
    try std.testing.expect(store.claim(key, 104) == .miss);
}

test "turn cleanup cancels unused speculative work" {
    var store = try Store.init(.{ .max_entries = 4, .max_in_flight = 4, .max_dispatches_per_generation = 4 });
    const metadata = pureMetadata();
    const first = canonicalKey(3, metadata.name, metadata.version_digest, "{\"x\":1}", 0);
    const second = canonicalKey(3, metadata.name, metadata.version_digest, "{\"x\":2}", 0);
    _ = try store.reserve(.{}, .programmatic_shadow, metadata, first, 3, 7, 100);
    _ = try store.reserve(.{}, .programmatic_shadow, metadata, second, 3, 7, 100);
    try store.publish(first, identity.sha256("result"), 6, 101);
    try std.testing.expectEqual(@as(usize, 2), store.cancelGeneration(3));
    try std.testing.expect(store.claim(first, 102) == .miss);
    try std.testing.expect(store.claim(second, 102) == .miss);
}
