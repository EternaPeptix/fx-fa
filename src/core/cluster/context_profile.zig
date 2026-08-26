const std = @import("std");
const identity = @import("identity.zig");

pub const native_context_tokens: u32 = 262_144;
pub const rope_theta: u64 = 10_000_000;
pub const mrope_section = [3]u16{ 11, 11, 10 };

pub const RopeType = enum {
    default,
    yarn,
};

pub const Status = enum {
    reference,
    candidate,
    experimental,
};

pub const Profile = struct {
    id: []const u8,
    status: Status,
    advertised_max_tokens: u32,
    rope_type: RopeType,
    yarn_factor: f64,
    original_max_tokens: u32,
    theta: u64 = rope_theta,
    partial_rotary_factor: f64 = 0.25,
    mrope_interleaved: bool = true,
    sections: [3]u16 = mrope_section,

    pub fn isExperimental(self: Profile) bool {
        return self.status == .experimental;
    }

    pub fn validate(self: Profile) ValidationError!void {
        if (self.id.len == 0) return error.EmptyId;
        if (self.advertised_max_tokens == 0) return error.InvalidMaximum;
        if (self.theta != rope_theta) return error.UnsupportedTheta;
        if (!self.mrope_interleaved) return error.UnsupportedMropeLayout;
        if (!std.mem.eql(u16, &self.sections, &mrope_section)) return error.UnsupportedMropeLayout;
        if (self.partial_rotary_factor != 0.25) return error.UnsupportedPartialRotaryFactor;

        switch (self.rope_type) {
            .default => {
                if (self.yarn_factor != 1.0) return error.InvalidNativeFactor;
                if (self.original_max_tokens != native_context_tokens) return error.InvalidOriginalMaximum;
                if (self.advertised_max_tokens != native_context_tokens) return error.InvalidNativeMaximum;
                if (self.status != .reference) return error.InvalidNativeStatus;
            },
            .yarn => {
                if (self.yarn_factor <= 1.0) return error.InvalidYarnFactor;
                if (self.original_max_tokens != native_context_tokens) return error.InvalidOriginalMaximum;
                const scaled_max = @as(f64, @floatFromInt(self.original_max_tokens)) * self.yarn_factor;
                if (@as(f64, @floatFromInt(self.advertised_max_tokens)) > scaled_max) {
                    return error.AdvertisedMaximumExceedsFactor;
                }
            },
        }
    }

    pub fn digest(self: Profile) identity.Digest {
        var hasher = identity.Sha256.init(.{});
        hasher.update("apodex-context-profile-v1\x00");
        identity.updateU32(&hasher, @intCast(self.id.len));
        hasher.update(self.id);
        hasher.update(@tagName(self.status));
        hasher.update(@tagName(self.rope_type));
        identity.updateU32(&hasher, self.advertised_max_tokens);
        identity.updateU32(&hasher, self.original_max_tokens);
        identity.updateU64(&hasher, self.theta);
        identity.updateU64(&hasher, @bitCast(self.yarn_factor));
        identity.updateU64(&hasher, @bitCast(self.partial_rotary_factor));
        hasher.update(&.{@intFromBool(self.mrope_interleaved)});
        for (self.sections) |section| identity.updateU16(&hasher, section);
        return identity.finish(hasher);
    }
};

pub const ValidationError = error{
    EmptyId,
    InvalidMaximum,
    UnsupportedTheta,
    UnsupportedMropeLayout,
    UnsupportedPartialRotaryFactor,
    InvalidNativeFactor,
    InvalidOriginalMaximum,
    InvalidNativeMaximum,
    InvalidNativeStatus,
    InvalidYarnFactor,
    AdvertisedMaximumExceedsFactor,
};

pub const SelectionError = error{
    ContextTooLarge,
    ExperimentalProfileRequired,
};

pub const catalog = [_]Profile{
    .{
        .id = "native-262k",
        .status = .reference,
        .advertised_max_tokens = native_context_tokens,
        .rope_type = .default,
        .yarn_factor = 1.0,
        .original_max_tokens = native_context_tokens,
    },
    .{
        .id = "yarn-524k",
        .status = .candidate,
        .advertised_max_tokens = 524_288,
        .rope_type = .yarn,
        .yarn_factor = 2.0,
        .original_max_tokens = native_context_tokens,
    },
    .{
        .id = "yarn-1010k",
        .status = .candidate,
        .advertised_max_tokens = 1_010_000,
        .rope_type = .yarn,
        .yarn_factor = 4.0,
        .original_max_tokens = native_context_tokens,
    },
    .{
        .id = "yarn-1500k-exp",
        .status = .experimental,
        .advertised_max_tokens = 1_500_000,
        .rope_type = .yarn,
        .yarn_factor = 6.0,
        .original_max_tokens = native_context_tokens,
    },
    .{
        .id = "yarn-2000k-exp",
        .status = .experimental,
        .advertised_max_tokens = 2_000_000,
        .rope_type = .yarn,
        .yarn_factor = 8.0,
        .original_max_tokens = native_context_tokens,
    },
};

pub fn find(id: []const u8) ?*const Profile {
    for (&catalog) |*profile| {
        if (std.mem.eql(u8, profile.id, id)) return profile;
    }
    return null;
}

pub fn selectSmallest(projected_tokens: u32, allow_experimental: bool) SelectionError!*const Profile {
    var experimental_match = false;
    for (&catalog) |*profile| {
        if (projected_tokens > profile.advertised_max_tokens) continue;
        if (profile.isExperimental() and !allow_experimental) {
            experimental_match = true;
            continue;
        }
        return profile;
    }
    if (experimental_match) return error.ExperimentalProfileRequired;
    return error.ContextTooLarge;
}

test "all built-in context profiles satisfy the Apodex rope contract" {
    for (catalog) |profile| try profile.validate();
}

test "profile selection uses the smallest non-experimental fit" {
    try std.testing.expectEqualStrings("native-262k", (try selectSmallest(2_048, false)).id);
    try std.testing.expectEqualStrings("yarn-524k", (try selectSmallest(300_000, false)).id);
    try std.testing.expectEqualStrings("yarn-1010k", (try selectSmallest(900_000, false)).id);
    try std.testing.expectError(error.ExperimentalProfileRequired, selectSmallest(1_200_000, false));
    try std.testing.expectEqualStrings("yarn-1500k-exp", (try selectSmallest(1_200_000, true)).id);
    try std.testing.expectError(error.ContextTooLarge, selectSmallest(2_100_000, true));
}

test "profile digest binds the full rope contract" {
    const reference = catalog[2].digest();
    var modified = catalog[2];
    modified.yarn_factor = 3.5;
    try std.testing.expect(!identity.eql(reference, modified.digest()));
}
