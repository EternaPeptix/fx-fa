const std = @import("std");
const context_profile = @import("context_profile.zig");
const identity = @import("identity.zig");

pub const capsule_protocol_version: u16 = 1;

pub const NodeKind = enum(u8) {
    dgx_spark = 1,
    mac_studio = 2,
    development = 255,
};

pub const BackendKind = enum(u8) {
    vllm = 1,
    sglang = 2,
    mlx = 3,
    exo = 4,
    mock = 255,
};

pub const DType = enum(u8) {
    bf16 = 1,
    fp16 = 2,
    fp8 = 3,
    int8 = 4,
    int4 = 5,
};

pub const Quantization = enum(u8) {
    none = 0,
    nvfp4 = 1,
    fp8 = 2,
    mlx_8bit = 3,
    mlx_4bit = 4,
    custom = 255,
};

pub const DrafterKind = enum(u8) {
    serial = 0,
    native_mtp = 1,
    finetuned_mtp = 2,
    dspark2 = 3,
    eagle = 4,
    ngram = 5,
};

pub const TargetRepresentation = struct {
    dtype: DType,
    quantization: Quantization,
    tensor_layout_digest: identity.Digest,

    pub fn eql(left: TargetRepresentation, right: TargetRepresentation) bool {
        return left.dtype == right.dtype and
            left.quantization == right.quantization and
            identity.eql(left.tensor_layout_digest, right.tensor_layout_digest);
    }
};

pub const CapabilityError = error{
    EmptyNodeId,
    MissingIdentityDigest,
    MissingTargetLayout,
    NoExecutionRole,
    NoContextProfile,
    SerialDrafterRequired,
    InvalidCapsuleProtocol,
    CapsuleExportRequiresPrefill,
    CapsuleImportRequiresDecode,
};

pub const CapsuleMismatch = enum {
    source_export_unsupported,
    destination_import_unsupported,
    protocol_version,
    model,
    tokenizer,
    chat_template,
    backend_kind,
    backend_build,
    state_abi,
    target_representation,
    source_profile,
    destination_profile,
};

pub const Capabilities = struct {
    node_id: []const u8,
    node_kind: NodeKind,
    backend: BackendKind,
    backend_build_digest: identity.Digest,
    state_abi_digest: identity.Digest,
    model_digest: identity.Digest,
    tokenizer_digest: identity.Digest,
    chat_template_digest: identity.Digest,
    target: TargetRepresentation,
    profile_mask: u8,
    drafter_mask: u16,
    can_prefill: bool,
    can_decode: bool,
    can_export_capsule: bool = false,
    can_import_capsule: bool = false,
    capsule_version: u16 = 0,
    supports_streaming_tool_events: bool = false,

    pub fn validate(self: Capabilities) CapabilityError!void {
        if (self.node_id.len == 0) return error.EmptyNodeId;
        if (identity.isZero(self.backend_build_digest) or
            identity.isZero(self.state_abi_digest) or
            identity.isZero(self.model_digest) or
            identity.isZero(self.tokenizer_digest) or
            identity.isZero(self.chat_template_digest))
        {
            return error.MissingIdentityDigest;
        }
        if (identity.isZero(self.target.tensor_layout_digest)) return error.MissingTargetLayout;
        if (!self.can_prefill and !self.can_decode) return error.NoExecutionRole;
        if (self.profile_mask == 0) return error.NoContextProfile;
        if (!self.supportsDrafter(.serial)) return error.SerialDrafterRequired;
        if ((self.can_export_capsule or self.can_import_capsule) and self.capsule_version != capsule_protocol_version) {
            return error.InvalidCapsuleProtocol;
        }
        if (self.can_export_capsule and !self.can_prefill) return error.CapsuleExportRequiresPrefill;
        if (self.can_import_capsule and !self.can_decode) return error.CapsuleImportRequiresDecode;
    }

    pub fn supportsProfile(self: Capabilities, profile: *const context_profile.Profile) bool {
        const bit = profileBit(profile.id) orelse return false;
        return (self.profile_mask & bit) != 0;
    }

    pub fn supportsDrafter(self: Capabilities, kind: DrafterKind) bool {
        return (self.drafter_mask & drafterBit(kind)) != 0;
    }
};

pub fn profileBit(id: []const u8) ?u8 {
    for (context_profile.catalog, 0..) |profile, index| {
        if (!std.mem.eql(u8, profile.id, id)) continue;
        return @as(u8, 1) << @intCast(index);
    }
    return null;
}

pub fn profileMask(ids: []const []const u8) u8 {
    var mask: u8 = 0;
    for (ids) |id| mask |= profileBit(id) orelse 0;
    return mask;
}

pub fn drafterBit(kind: DrafterKind) u16 {
    return @as(u16, 1) << @intCast(@intFromEnum(kind));
}

pub fn drafterMask(kinds: []const DrafterKind) u16 {
    var mask: u16 = 0;
    for (kinds) |kind| mask |= drafterBit(kind);
    return mask;
}

pub fn capsuleMismatch(
    source: Capabilities,
    destination: Capabilities,
    profile: *const context_profile.Profile,
    allow_cross_backend: bool,
) ?CapsuleMismatch {
    if (!source.can_export_capsule) return .source_export_unsupported;
    if (!destination.can_import_capsule) return .destination_import_unsupported;
    if (source.capsule_version != destination.capsule_version or source.capsule_version != capsule_protocol_version) {
        return .protocol_version;
    }
    if (!identity.eql(source.model_digest, destination.model_digest)) return .model;
    if (!identity.eql(source.tokenizer_digest, destination.tokenizer_digest)) return .tokenizer;
    if (!identity.eql(source.chat_template_digest, destination.chat_template_digest)) return .chat_template;
    if (!allow_cross_backend and source.backend != destination.backend) return .backend_kind;
    if (!allow_cross_backend and !identity.eql(source.backend_build_digest, destination.backend_build_digest)) {
        return .backend_build;
    }
    if (!identity.eql(source.state_abi_digest, destination.state_abi_digest)) return .state_abi;
    if (!source.target.eql(destination.target)) return .target_representation;
    if (!source.supportsProfile(profile)) return .source_profile;
    if (!destination.supportsProfile(profile)) return .destination_profile;
    return null;
}

fn testCapabilities(node_id: []const u8) Capabilities {
    const profiles = [_][]const u8{ "native-262k", "yarn-524k" };
    const drafters = [_]DrafterKind{ .serial, .native_mtp };
    return .{
        .node_id = node_id,
        .node_kind = .development,
        .backend = .mock,
        .backend_build_digest = identity.sha256("build"),
        .state_abi_digest = identity.sha256("state-abi"),
        .model_digest = identity.sha256("model"),
        .tokenizer_digest = identity.sha256("tokenizer"),
        .chat_template_digest = identity.sha256("template"),
        .target = .{
            .dtype = .bf16,
            .quantization = .none,
            .tensor_layout_digest = identity.sha256("layout"),
        },
        .profile_mask = profileMask(&profiles),
        .drafter_mask = drafterMask(&drafters),
        .can_prefill = true,
        .can_decode = true,
        .can_export_capsule = true,
        .can_import_capsule = true,
        .capsule_version = capsule_protocol_version,
    };
}

test "capabilities require explicit serial and identity support" {
    var value = testCapabilities("node-a");
    try value.validate();

    value.drafter_mask = drafterMask(&.{.native_mtp});
    try std.testing.expectError(error.SerialDrafterRequired, value.validate());
}

test "capsule compatibility is homogeneous by default" {
    const profile = context_profile.find("native-262k").?;
    const source = testCapabilities("prefill");
    var destination = testCapabilities("decode");
    try std.testing.expect(capsuleMismatch(source, destination, profile, false) == null);

    destination.backend = .mlx;
    try std.testing.expectEqual(CapsuleMismatch.backend_kind, capsuleMismatch(source, destination, profile, false).?);
    try std.testing.expect(capsuleMismatch(source, destination, profile, true) == null);

    destination.target.quantization = .mlx_4bit;
    try std.testing.expectEqual(CapsuleMismatch.target_representation, capsuleMismatch(source, destination, profile, true).?);
}
