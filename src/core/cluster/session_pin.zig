const std = @import("std");
const capabilities = @import("capabilities.zig");
const context_profile = @import("context_profile.zig");
const identity = @import("identity.zig");

pub const drafter_abi_version: u16 = 1;

pub const SamplingMode = enum(u8) {
    greedy = 0,
    target_rejection_sampling = 1,
};

pub const DrafterPin = struct {
    kind: capabilities.DrafterKind = .serial,
    checkpoint_digest: identity.Digest = identity.zero_digest,
    abi_version: u16 = drafter_abi_version,

    pub fn validate(self: DrafterPin) PinError!void {
        if (self.abi_version != drafter_abi_version) return error.UnsupportedDrafterAbi;
        if (self.kind == .serial) {
            if (!identity.isZero(self.checkpoint_digest)) return error.SerialCheckpointPresent;
        } else if (identity.isZero(self.checkpoint_digest)) {
            return error.MissingDrafterCheckpoint;
        }
    }
};

pub const SamplingPin = struct {
    mode: SamplingMode,
    config_digest: identity.Digest,
    rng_state_version: u16,
    rng_stream_id: [16]u8,

    pub fn validate(self: SamplingPin) PinError!void {
        if (identity.isZero(self.config_digest)) return error.MissingSamplingDigest;
        if (self.rng_state_version == 0) return error.InvalidRngStateVersion;
    }
};

pub const Pin = struct {
    model_digest: identity.Digest,
    tokenizer_digest: identity.Digest,
    chat_template_digest: identity.Digest,
    backend: capabilities.BackendKind,
    backend_build_digest: identity.Digest,
    state_abi_digest: identity.Digest,
    target: capabilities.TargetRepresentation,
    context_profile_id: []const u8,
    context_profile_digest: identity.Digest,
    drafter: DrafterPin,
    sampling: SamplingPin,
    state_owner: []const u8,
    generation: u64,

    pub fn validate(self: Pin) PinError!void {
        if (identity.isZero(self.model_digest) or
            identity.isZero(self.tokenizer_digest) or
            identity.isZero(self.chat_template_digest) or
            identity.isZero(self.backend_build_digest) or
            identity.isZero(self.state_abi_digest) or
            identity.isZero(self.target.tensor_layout_digest))
        {
            return error.MissingIdentityDigest;
        }
        const profile = context_profile.find(self.context_profile_id) orelse return error.UnknownContextProfile;
        if (!identity.eql(profile.digest(), self.context_profile_digest)) return error.ContextProfileDigestMismatch;
        if (self.state_owner.len == 0) return error.EmptyStateOwner;
        try self.drafter.validate();
        try self.sampling.validate();
    }

    pub fn mismatch(self: Pin, candidate: capabilities.Capabilities) ?Mismatch {
        if (!identity.eql(self.model_digest, candidate.model_digest)) return .model;
        if (!identity.eql(self.tokenizer_digest, candidate.tokenizer_digest)) return .tokenizer;
        if (!identity.eql(self.chat_template_digest, candidate.chat_template_digest)) return .chat_template;
        if (self.backend != candidate.backend) return .backend_kind;
        if (!identity.eql(self.backend_build_digest, candidate.backend_build_digest)) return .backend_build;
        if (!identity.eql(self.state_abi_digest, candidate.state_abi_digest)) return .state_abi;
        if (!self.target.eql(candidate.target)) return .target_representation;
        const profile = context_profile.find(self.context_profile_id) orelse return .context_profile;
        if (!identity.eql(profile.digest(), self.context_profile_digest)) return .context_profile;
        if (!candidate.supportsProfile(profile)) return .context_profile;
        if (!candidate.supportsDrafter(self.drafter.kind)) return .drafter;
        return null;
    }
};

pub const PinError = error{
    MissingIdentityDigest,
    UnknownContextProfile,
    ContextProfileDigestMismatch,
    EmptyStateOwner,
    UnsupportedDrafterAbi,
    SerialCheckpointPresent,
    MissingDrafterCheckpoint,
    MissingSamplingDigest,
    InvalidRngStateVersion,
};

pub const Mismatch = enum {
    model,
    tokenizer,
    chat_template,
    backend_kind,
    backend_build,
    state_abi,
    target_representation,
    context_profile,
    drafter,
};

pub fn fromCapabilities(
    candidate: capabilities.Capabilities,
    profile: *const context_profile.Profile,
    drafter: DrafterPin,
    sampling: SamplingPin,
    generation: u64,
) Pin {
    return .{
        .model_digest = candidate.model_digest,
        .tokenizer_digest = candidate.tokenizer_digest,
        .chat_template_digest = candidate.chat_template_digest,
        .backend = candidate.backend,
        .backend_build_digest = candidate.backend_build_digest,
        .state_abi_digest = candidate.state_abi_digest,
        .target = candidate.target,
        .context_profile_id = profile.id,
        .context_profile_digest = profile.digest(),
        .drafter = drafter,
        .sampling = sampling,
        .state_owner = candidate.node_id,
        .generation = generation,
    };
}

fn testCapabilities() capabilities.Capabilities {
    const profiles = [_][]const u8{ "native-262k", "yarn-524k" };
    return .{
        .node_id = "spark-one",
        .node_kind = .dgx_spark,
        .backend = .vllm,
        .backend_build_digest = identity.sha256("vllm-image"),
        .state_abi_digest = identity.sha256("hybrid-cache-v1"),
        .model_digest = identity.sha256("model"),
        .tokenizer_digest = identity.sha256("tokenizer"),
        .chat_template_digest = identity.sha256("template"),
        .target = .{ .dtype = .bf16, .quantization = .none, .tensor_layout_digest = identity.sha256("layout") },
        .profile_mask = capabilities.profileMask(&profiles),
        .drafter_mask = capabilities.drafterMask(&.{ .serial, .native_mtp }),
        .can_prefill = true,
        .can_decode = true,
    };
}

fn testSampling() SamplingPin {
    return .{
        .mode = .greedy,
        .config_digest = identity.sha256("greedy"),
        .rng_state_version = 1,
        .rng_stream_id = [_]u8{7} ** 16,
    };
}

test "session pin admits only an exact serving trajectory" {
    const profile = context_profile.find("native-262k").?;
    const serving = testCapabilities();
    const pin = fromCapabilities(serving, profile, .{}, testSampling(), 3);
    try pin.validate();
    try std.testing.expect(pin.mismatch(serving) == null);

    var quantized = serving;
    quantized.target.quantization = .nvfp4;
    try std.testing.expectEqual(Mismatch.target_representation, pin.mismatch(quantized).?);

    var different_build = serving;
    different_build.backend_build_digest = identity.sha256("new-vllm-image");
    try std.testing.expectEqual(Mismatch.backend_build, pin.mismatch(different_build).?);
}

test "non-serial drafters require a pinned checkpoint" {
    var drafter = DrafterPin{ .kind = .native_mtp };
    try std.testing.expectError(error.MissingDrafterCheckpoint, drafter.validate());
    drafter.checkpoint_digest = identity.sha256("native-mtp");
    try drafter.validate();
}
