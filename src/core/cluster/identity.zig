const std = @import("std");

pub const Sha256 = std.crypto.hash.sha2.Sha256;
pub const Digest = [Sha256.digest_length]u8;

pub const zero_digest: Digest = [_]u8{0} ** Sha256.digest_length;

pub fn sha256(bytes: []const u8) Digest {
    var result: Digest = undefined;
    Sha256.hash(bytes, &result, .{});
    return result;
}

pub fn eql(left: Digest, right: Digest) bool {
    return std.mem.eql(u8, &left, &right);
}

pub fn isZero(value: Digest) bool {
    return eql(value, zero_digest);
}

pub fn updateU16(hasher: *Sha256, value: u16) void {
    var bytes: [2]u8 = undefined;
    std.mem.writeInt(u16, &bytes, value, .big);
    hasher.update(&bytes);
}

pub fn updateU32(hasher: *Sha256, value: u32) void {
    var bytes: [4]u8 = undefined;
    std.mem.writeInt(u32, &bytes, value, .big);
    hasher.update(&bytes);
}

pub fn updateU64(hasher: *Sha256, value: u64) void {
    var bytes: [8]u8 = undefined;
    std.mem.writeInt(u64, &bytes, value, .big);
    hasher.update(&bytes);
}

pub fn finish(hasher: Sha256) Digest {
    var copy = hasher;
    var result: Digest = undefined;
    copy.final(&result);
    return result;
}

test "sha256 identity helpers are deterministic" {
    const first = sha256("apodex");
    const second = sha256("apodex");
    const different = sha256("Apodex");

    try std.testing.expect(eql(first, second));
    try std.testing.expect(!eql(first, different));
    try std.testing.expect(isZero(zero_digest));
    try std.testing.expect(!isZero(first));
}
