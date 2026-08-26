const std = @import("std");
const capabilities = @import("capabilities.zig");
const context_profile = @import("context_profile.zig");

pub const schema_version: u16 = 1;
pub const max_nodes: usize = 64;

pub const Island = enum {
    cuda,
    mlx,
};

pub const Role = enum {
    prefill,
    decode,
    full_session,
    training,
    validation,
};

pub const RailKind = enum {
    management,
    roce,
    thunderbolt,
};

pub const Rail = struct {
    name: []const u8,
    kind: RailKind,
    address: []const u8,
    peer_node: ?[]const u8 = null,
};

pub const Endpoint = struct {
    base_url: []const u8,
    health_path: []const u8 = "/health",
};

pub const Node = struct {
    id: []const u8,
    ssh_alias: []const u8,
    management_address: []const u8,
    kind: capabilities.NodeKind,
    island: Island,
    desired_roles: []const Role,
    rails: []const Rail,
    enabled_profiles: []const []const u8,
    enabled_drafters: []const capabilities.DrafterKind,
    enabled: bool = false,
    endpoint: ?Endpoint = null,
};

pub const DeploymentGate = struct {
    id: []const u8,
    reason: []const u8,
};

pub const Manifest = struct {
    schema_version: u16,
    cluster_id: []const u8,
    model_id: []const u8,
    allow_experimental_profiles: bool = false,
    dspark2_primary_source_sha256: ?[]const u8 = null,
    nodes: []const Node,
    deployment_gates: []const DeploymentGate = &.{},

    pub fn validate(self: Manifest) ManifestError!void {
        if (self.schema_version != schema_version) return error.UnsupportedSchema;
        if (self.cluster_id.len == 0) return error.EmptyClusterId;
        if (self.model_id.len == 0) return error.EmptyModelId;
        if (self.nodes.len == 0 or self.nodes.len > max_nodes) return error.InvalidNodeCount;
        if (self.dspark2_primary_source_sha256) |digest| {
            if (!validSha256Hex(digest)) return error.InvalidDspark2SourceDigest;
        }

        var has_prefill = false;
        var has_decode = false;
        for (self.nodes, 0..) |node, index| {
            try validateNode(self, node);
            for (self.nodes[0..index]) |prior| {
                if (std.mem.eql(u8, node.id, prior.id)) return error.DuplicateNodeId;
            }
            for (node.desired_roles, 0..) |role, role_index| {
                for (node.desired_roles[0..role_index]) |prior| {
                    if (role == prior) return error.DuplicateRole;
                }
                if (role == .prefill or role == .full_session) has_prefill = true;
                if (role == .decode or role == .full_session) has_decode = true;
            }
            for (node.rails, 0..) |rail, rail_index| {
                try validateRail(rail);
                for (node.rails[0..rail_index]) |prior| {
                    if (std.mem.eql(u8, rail.name, prior.name)) return error.DuplicateRailName;
                }
            }
        }
        if (!has_prefill) return error.MissingPrefillRole;
        if (!has_decode) return error.MissingDecodeRole;

        for (self.nodes) |node| {
            for (node.rails) |rail| {
                if (rail.peer_node) |peer| {
                    if (!containsNode(self.nodes, peer)) return error.UnknownRailPeer;
                }
            }
        }
    }
};

pub const Parsed = std.json.Parsed(Manifest);

pub fn parse(alloc: std.mem.Allocator, bytes: []const u8) !Parsed {
    var parsed = try std.json.parseFromSlice(Manifest, alloc, bytes, .{ .allocate = .alloc_always });
    errdefer parsed.deinit();
    try parsed.value.validate();
    return parsed;
}

pub const ManifestError = error{
    UnsupportedSchema,
    EmptyClusterId,
    EmptyModelId,
    InvalidNodeCount,
    InvalidDspark2SourceDigest,
    DuplicateNodeId,
    EmptyNodeId,
    EmptySshAlias,
    EmptyManagementAddress,
    MissingRole,
    DuplicateRole,
    MissingProfile,
    UnknownProfile,
    ExperimentalProfileDisabled,
    MissingDrafter,
    SerialDrafterRequired,
    Dspark2SourceRequired,
    EnabledNodeMissingEndpoint,
    InvalidEndpoint,
    MissingRail,
    InvalidRail,
    DuplicateRailName,
    UnknownRailPeer,
    MissingPrefillRole,
    MissingDecodeRole,
};

fn validateNode(manifest: Manifest, node: Node) ManifestError!void {
    if (node.id.len == 0) return error.EmptyNodeId;
    if (node.ssh_alias.len == 0) return error.EmptySshAlias;
    if (node.management_address.len == 0) return error.EmptyManagementAddress;
    if (node.desired_roles.len == 0) return error.MissingRole;
    if (node.rails.len == 0) return error.MissingRail;
    if (node.enabled_profiles.len == 0) return error.MissingProfile;
    if (node.enabled_drafters.len == 0) return error.MissingDrafter;

    var has_serial = false;
    for (node.enabled_drafters) |kind| {
        if (kind == .serial) has_serial = true;
        if (kind == .dspark2 and manifest.dspark2_primary_source_sha256 == null) {
            return error.Dspark2SourceRequired;
        }
    }
    if (!has_serial) return error.SerialDrafterRequired;

    for (node.enabled_profiles) |id| {
        const profile = context_profile.find(id) orelse return error.UnknownProfile;
        if (profile.isExperimental() and !manifest.allow_experimental_profiles) {
            return error.ExperimentalProfileDisabled;
        }
    }

    if (node.enabled) {
        const endpoint = node.endpoint orelse return error.EnabledNodeMissingEndpoint;
        if ((!std.mem.startsWith(u8, endpoint.base_url, "http://") and
            !std.mem.startsWith(u8, endpoint.base_url, "https://")) or
            endpoint.health_path.len == 0 or endpoint.health_path[0] != '/')
        {
            return error.InvalidEndpoint;
        }
    }
}

fn validateRail(rail: Rail) ManifestError!void {
    if (rail.name.len == 0 or rail.address.len == 0) return error.InvalidRail;
    if (rail.peer_node) |peer| if (peer.len == 0) return error.InvalidRail;
}

fn containsNode(nodes: []const Node, id: []const u8) bool {
    for (nodes) |node| if (std.mem.eql(u8, node.id, id)) return true;
    return false;
}

fn validSha256Hex(bytes: []const u8) bool {
    if (bytes.len != 64) return false;
    for (bytes) |byte| if (!std.ascii.isHex(byte)) return false;
    return true;
}

test "seven-node manifest parses with software-assigned roles disabled" {
    const bytes =
        \\{
        \\  "schema_version": 1,
        \\  "cluster_id": "test-cluster",
        \\  "model_id": "apodex/Apodex-1.1-mini",
        \\  "nodes": [
        \\    {
        \\      "id": "spark-one",
        \\      "ssh_alias": "spark-one",
        \\      "management_address": "192.168.0.238",
        \\      "kind": "dgx_spark",
        \\      "island": "cuda",
        \\      "desired_roles": ["prefill"],
        \\      "rails": [{"name":"roce-a","kind":"roce","address":"10.20.1.12"}],
        \\      "enabled_profiles": ["native-262k"],
        \\      "enabled_drafters": ["serial"]
        \\    },
        \\    {
        \\      "id": "mac-one",
        \\      "ssh_alias": "512S1",
        \\      "management_address": "192.168.0.2",
        \\      "kind": "mac_studio",
        \\      "island": "mlx",
        \\      "desired_roles": ["decode"],
        \\      "rails": [{"name":"tb-a","kind":"thunderbolt","address":"169.254.69.99","peer_node":"spark-one"}],
        \\      "enabled_profiles": ["native-262k"],
        \\      "enabled_drafters": ["serial"]
        \\    }
        \\  ]
        \\}
    ;
    var parsed = try parse(std.testing.allocator, bytes);
    defer parsed.deinit();
    try std.testing.expectEqual(@as(usize, 2), parsed.value.nodes.len);
    try std.testing.expect(!parsed.value.nodes[0].enabled);
}

test "checked-in local cluster manifest is valid and deployment-gated" {
    const alloc = std.testing.allocator;
    const bytes = try std.Io.Dir.cwd().readFileAlloc(
        std.testing.io,
        "deploy/cluster.local.json",
        alloc,
        .limited(1024 * 1024),
    );
    defer alloc.free(bytes);
    var parsed = try parse(alloc, bytes);
    defer parsed.deinit();

    try std.testing.expectEqual(@as(usize, 7), parsed.value.nodes.len);
    try std.testing.expect(parsed.value.deployment_gates.len >= 3);
    for (parsed.value.nodes) |node| try std.testing.expect(!node.enabled);
}

test "experimental profiles and DSpark 2 fail closed" {
    const roles = [_]Role{.full_session};
    const rails = [_]Rail{.{ .name = "rail", .kind = .management, .address = "127.0.0.1" }};
    const experimental = [_][]const u8{"yarn-1500k-exp"};
    const serial = [_]capabilities.DrafterKind{.serial};
    var nodes = [_]Node{.{
        .id = "node",
        .ssh_alias = "node",
        .management_address = "127.0.0.1",
        .kind = .development,
        .island = .cuda,
        .desired_roles = &roles,
        .rails = &rails,
        .enabled_profiles = &experimental,
        .enabled_drafters = &serial,
    }};
    var value = Manifest{
        .schema_version = schema_version,
        .cluster_id = "cluster",
        .model_id = "model",
        .nodes = &nodes,
    };
    try std.testing.expectError(error.ExperimentalProfileDisabled, value.validate());
    value.allow_experimental_profiles = true;
    try value.validate();

    const dspark = [_]capabilities.DrafterKind{ .serial, .dspark2 };
    nodes[0].enabled_drafters = &dspark;
    try std.testing.expectError(error.Dspark2SourceRequired, value.validate());
}
