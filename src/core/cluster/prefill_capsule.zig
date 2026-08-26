const std = @import("std");
const capabilities = @import("capabilities.zig");
const identity = @import("identity.zig");
const session_pin = @import("session_pin.zig");

pub const protocol_version = capabilities.capsule_protocol_version;
pub const header_wire_len: usize = 464;
pub const frame_header_wire_len: usize = 80;
pub const tensor_descriptor_wire_len: usize = 96;
pub const max_capsule_bytes: u64 = 64 * 1024 * 1024 * 1024;
pub const max_frame_bytes: u32 = 16 * 1024 * 1024;
pub const max_tensor_count: u32 = 4_096;

const header_magic: [8]u8 = "APDXPDC1".*;
const frame_magic: [4]u8 = "APDF".*;
const tensor_magic: [4]u8 = "APDT".*;
const final_frame_flag: u16 = 1;

pub const PositionRepresentation = enum(u8) {
    absolute = 1,
    mrope = 2,
};

pub const TensorKind = enum(u8) {
    full_attention_k = 1,
    full_attention_v = 2,
    gdn_convolution = 3,
    gdn_recurrent = 4,
    drafter_state = 5,
};

pub const TensorLayout = enum(u8) {
    attention_bhsd = 1,
    attention_bshd = 2,
    gdn_conv_bhkd = 3,
    gdn_recurrent_bhdd = 4,
    drafter_logical = 5,
};

pub const Header = struct {
    request_id: [16]u8,
    session_id: [16]u8,
    generation: u64,
    model_digest: identity.Digest,
    tokenizer_digest: identity.Digest,
    chat_template_digest: identity.Digest,
    backend_build_digest: identity.Digest,
    state_abi_digest: identity.Digest,
    target_layout_digest: identity.Digest,
    context_profile_digest: identity.Digest,
    rope_parameters_digest: identity.Digest,
    sampling_config_digest: identity.Digest,
    backend: capabilities.BackendKind,
    dtype: capabilities.DType,
    quantization: capabilities.Quantization,
    position: PositionRepresentation,
    sampling_mode: session_pin.SamplingMode,
    drafter_kind: capabilities.DrafterKind,
    sequence_length: u64,
    layer_start: u16,
    layer_end: u16,
    tensor_count: u32,
    total_bytes: u64,
    rng_state_version: u16,
    drafter_abi_version: u16,
    rng_stream_id: [16]u8,
    drafter_checkpoint_digest: identity.Digest,
    body_digest: identity.Digest,

    pub fn validate(self: Header) HeaderError!void {
        if (allZero(&self.request_id)) return error.EmptyRequestId;
        if (allZero(&self.session_id)) return error.EmptySessionId;
        if (self.generation == 0) return error.InvalidGeneration;
        if (identity.isZero(self.model_digest) or
            identity.isZero(self.tokenizer_digest) or
            identity.isZero(self.chat_template_digest) or
            identity.isZero(self.backend_build_digest) or
            identity.isZero(self.state_abi_digest) or
            identity.isZero(self.target_layout_digest) or
            identity.isZero(self.context_profile_digest) or
            identity.isZero(self.rope_parameters_digest) or
            identity.isZero(self.sampling_config_digest) or
            identity.isZero(self.body_digest))
        {
            return error.MissingIdentityDigest;
        }
        if (self.sequence_length == 0) return error.InvalidSequenceLength;
        if (self.layer_start >= self.layer_end) return error.InvalidLayerInterval;
        if (self.tensor_count == 0 or self.tensor_count > max_tensor_count) return error.InvalidTensorCount;
        if (self.total_bytes == 0 or self.total_bytes > max_capsule_bytes) return error.InvalidTotalBytes;
        if (self.rng_state_version == 0) return error.InvalidRngStateVersion;
        if (self.drafter_abi_version != session_pin.drafter_abi_version) return error.UnsupportedDrafterAbi;
        if (self.drafter_kind == .serial) {
            if (!identity.isZero(self.drafter_checkpoint_digest)) return error.SerialCheckpointPresent;
        } else if (identity.isZero(self.drafter_checkpoint_digest)) {
            return error.MissingDrafterCheckpoint;
        }
    }

    pub fn pinMismatch(self: Header, pin: session_pin.Pin) ?PinMismatch {
        if (!identity.eql(self.model_digest, pin.model_digest)) return .model;
        if (!identity.eql(self.tokenizer_digest, pin.tokenizer_digest)) return .tokenizer;
        if (!identity.eql(self.chat_template_digest, pin.chat_template_digest)) return .chat_template;
        if (self.backend != pin.backend) return .backend_kind;
        if (!identity.eql(self.backend_build_digest, pin.backend_build_digest)) return .backend_build;
        if (!identity.eql(self.state_abi_digest, pin.state_abi_digest)) return .state_abi;
        if (self.dtype != pin.target.dtype or self.quantization != pin.target.quantization or
            !identity.eql(self.target_layout_digest, pin.target.tensor_layout_digest))
        {
            return .target_representation;
        }
        if (!identity.eql(self.context_profile_digest, pin.context_profile_digest)) return .context_profile;
        if (self.drafter_kind != pin.drafter.kind or
            self.drafter_abi_version != pin.drafter.abi_version or
            !identity.eql(self.drafter_checkpoint_digest, pin.drafter.checkpoint_digest))
        {
            return .drafter;
        }
        if (self.sampling_mode != pin.sampling.mode or
            !identity.eql(self.sampling_config_digest, pin.sampling.config_digest) or
            self.rng_state_version != pin.sampling.rng_state_version or
            !std.mem.eql(u8, &self.rng_stream_id, &pin.sampling.rng_stream_id))
        {
            return .sampling;
        }
        if (self.generation != pin.generation) return .generation;
        return null;
    }
};

pub const HeaderError = error{
    EmptyRequestId,
    EmptySessionId,
    InvalidGeneration,
    MissingIdentityDigest,
    InvalidSequenceLength,
    InvalidLayerInterval,
    InvalidTensorCount,
    InvalidTotalBytes,
    InvalidRngStateVersion,
    UnsupportedDrafterAbi,
    SerialCheckpointPresent,
    MissingDrafterCheckpoint,
};

pub const PinMismatch = enum {
    model,
    tokenizer,
    chat_template,
    backend_kind,
    backend_build,
    state_abi,
    target_representation,
    context_profile,
    drafter,
    sampling,
    generation,
};

pub const FrameHeader = struct {
    request_id: [16]u8,
    generation: u64,
    frame_index: u32,
    payload_len: u32,
    payload_offset: u64,
    payload_digest: identity.Digest,
    final: bool,

    pub fn forPayload(
        request_id: [16]u8,
        generation: u64,
        frame_index: u32,
        payload_offset: u64,
        payload: []const u8,
        final: bool,
    ) FrameError!FrameHeader {
        if (payload.len == 0 or payload.len > max_frame_bytes) return error.InvalidPayloadLength;
        return .{
            .request_id = request_id,
            .generation = generation,
            .frame_index = frame_index,
            .payload_len = @intCast(payload.len),
            .payload_offset = payload_offset,
            .payload_digest = identity.sha256(payload),
            .final = final,
        };
    }

    pub fn validate(self: FrameHeader) FrameError!void {
        if (allZero(&self.request_id)) return error.EmptyRequestId;
        if (self.generation == 0) return error.InvalidGeneration;
        if (self.payload_len == 0 or self.payload_len > max_frame_bytes) return error.InvalidPayloadLength;
        if (identity.isZero(self.payload_digest)) return error.MissingPayloadDigest;
    }
};

pub const FrameError = error{
    EmptyRequestId,
    InvalidGeneration,
    InvalidPayloadLength,
    MissingPayloadDigest,
};

pub const TensorDescriptor = struct {
    kind: TensorKind,
    dtype: capabilities.DType,
    layout: TensorLayout,
    rank: u8,
    layer: u16,
    dimensions: [4]u64,
    byte_offset: u64,
    byte_len: u64,
    digest: identity.Digest,

    pub fn validate(self: TensorDescriptor, capsule_total_bytes: u64) TensorError!void {
        if (self.rank == 0 or self.rank > self.dimensions.len) return error.InvalidRank;
        for (self.dimensions, 0..) |dimension, index| {
            if (index < self.rank and dimension == 0) return error.InvalidDimension;
            if (index >= self.rank and dimension != 0) return error.InvalidDimension;
        }
        if (self.byte_len == 0) return error.InvalidByteLength;
        const end = std.math.add(u64, self.byte_offset, self.byte_len) catch return error.TensorOutOfBounds;
        if (end > capsule_total_bytes) return error.TensorOutOfBounds;
        if (identity.isZero(self.digest)) return error.MissingTensorDigest;
    }
};

pub const TensorError = error{
    InvalidRank,
    InvalidDimension,
    InvalidByteLength,
    TensorOutOfBounds,
    MissingTensorDigest,
};

pub const WireError = error{
    BufferTooSmall,
    InvalidMagic,
    UnsupportedVersion,
    UnsupportedFlags,
    InvalidEnumTag,
    NonZeroReservedBytes,
    TrailingBytes,
} || HeaderError || FrameError || TensorError;

pub fn encodeHeader(header: Header) (WireError)![header_wire_len]u8 {
    try header.validate();
    var output = [_]u8{0} ** header_wire_len;
    var writer = Writer.init(&output);
    try writer.putBytes(&header_magic);
    try writer.putU16(protocol_version);
    try writer.putU16(0);
    try writer.putBytes(&header.request_id);
    try writer.putBytes(&header.session_id);
    try writer.putU64(header.generation);
    try writer.putBytes(&header.model_digest);
    try writer.putBytes(&header.tokenizer_digest);
    try writer.putBytes(&header.chat_template_digest);
    try writer.putBytes(&header.backend_build_digest);
    try writer.putBytes(&header.state_abi_digest);
    try writer.putBytes(&header.target_layout_digest);
    try writer.putBytes(&header.context_profile_digest);
    try writer.putBytes(&header.rope_parameters_digest);
    try writer.putBytes(&header.sampling_config_digest);
    try writer.putU8(@intFromEnum(header.backend));
    try writer.putU8(@intFromEnum(header.dtype));
    try writer.putU8(@intFromEnum(header.quantization));
    try writer.putU8(@intFromEnum(header.position));
    try writer.putU8(@intFromEnum(header.sampling_mode));
    try writer.putU8(@intFromEnum(header.drafter_kind));
    try writer.putU16(0);
    try writer.putU64(header.sequence_length);
    try writer.putU16(header.layer_start);
    try writer.putU16(header.layer_end);
    try writer.putU32(header.tensor_count);
    try writer.putU64(header.total_bytes);
    try writer.putU16(header.rng_state_version);
    try writer.putU16(header.drafter_abi_version);
    try writer.putBytes(&header.rng_stream_id);
    try writer.putBytes(&header.drafter_checkpoint_digest);
    try writer.putBytes(&header.body_digest);
    try writer.putBytes(&([_]u8{0} ** 8));
    if (writer.offset != output.len) return error.TrailingBytes;
    return output;
}

pub fn decodeHeader(bytes: []const u8) WireError!Header {
    if (bytes.len != header_wire_len) return error.BufferTooSmall;
    var reader = Reader.init(bytes);
    if (!std.mem.eql(u8, &(try reader.takeArray(8)), &header_magic)) return error.InvalidMagic;
    if (try reader.readU16() != protocol_version) return error.UnsupportedVersion;
    if (try reader.readU16() != 0) return error.UnsupportedFlags;
    const header = Header{
        .request_id = try reader.takeArray(16),
        .session_id = try reader.takeArray(16),
        .generation = try reader.readU64(),
        .model_digest = try reader.takeArray(identity.Sha256.digest_length),
        .tokenizer_digest = try reader.takeArray(identity.Sha256.digest_length),
        .chat_template_digest = try reader.takeArray(identity.Sha256.digest_length),
        .backend_build_digest = try reader.takeArray(identity.Sha256.digest_length),
        .state_abi_digest = try reader.takeArray(identity.Sha256.digest_length),
        .target_layout_digest = try reader.takeArray(identity.Sha256.digest_length),
        .context_profile_digest = try reader.takeArray(identity.Sha256.digest_length),
        .rope_parameters_digest = try reader.takeArray(identity.Sha256.digest_length),
        .sampling_config_digest = try reader.takeArray(identity.Sha256.digest_length),
        .backend = std.enums.fromInt(capabilities.BackendKind, try reader.readU8()) orelse return error.InvalidEnumTag,
        .dtype = std.enums.fromInt(capabilities.DType, try reader.readU8()) orelse return error.InvalidEnumTag,
        .quantization = std.enums.fromInt(capabilities.Quantization, try reader.readU8()) orelse return error.InvalidEnumTag,
        .position = std.enums.fromInt(PositionRepresentation, try reader.readU8()) orelse return error.InvalidEnumTag,
        .sampling_mode = std.enums.fromInt(session_pin.SamplingMode, try reader.readU8()) orelse return error.InvalidEnumTag,
        .drafter_kind = std.enums.fromInt(capabilities.DrafterKind, try reader.readU8()) orelse return error.InvalidEnumTag,
        .sequence_length = undefined,
        .layer_start = undefined,
        .layer_end = undefined,
        .tensor_count = undefined,
        .total_bytes = undefined,
        .rng_state_version = undefined,
        .drafter_abi_version = undefined,
        .rng_stream_id = undefined,
        .drafter_checkpoint_digest = undefined,
        .body_digest = undefined,
    };
    if (try reader.readU16() != 0) return error.NonZeroReservedBytes;
    var completed = header;
    completed.sequence_length = try reader.readU64();
    completed.layer_start = try reader.readU16();
    completed.layer_end = try reader.readU16();
    completed.tensor_count = try reader.readU32();
    completed.total_bytes = try reader.readU64();
    completed.rng_state_version = try reader.readU16();
    completed.drafter_abi_version = try reader.readU16();
    completed.rng_stream_id = try reader.takeArray(16);
    completed.drafter_checkpoint_digest = try reader.takeArray(identity.Sha256.digest_length);
    completed.body_digest = try reader.takeArray(identity.Sha256.digest_length);
    if (!allZero(&(try reader.takeArray(8)))) return error.NonZeroReservedBytes;
    if (reader.offset != bytes.len) return error.TrailingBytes;
    try completed.validate();
    return completed;
}

pub fn encodeFrameHeader(header: FrameHeader) WireError![frame_header_wire_len]u8 {
    try header.validate();
    var output = [_]u8{0} ** frame_header_wire_len;
    var writer = Writer.init(&output);
    try writer.putBytes(&frame_magic);
    try writer.putU16(protocol_version);
    try writer.putU16(if (header.final) final_frame_flag else 0);
    try writer.putBytes(&header.request_id);
    try writer.putU64(header.generation);
    try writer.putU32(header.frame_index);
    try writer.putU32(header.payload_len);
    try writer.putU64(header.payload_offset);
    try writer.putBytes(&header.payload_digest);
    if (writer.offset != output.len) return error.TrailingBytes;
    return output;
}

pub fn decodeFrameHeader(bytes: []const u8) WireError!FrameHeader {
    if (bytes.len != frame_header_wire_len) return error.BufferTooSmall;
    var reader = Reader.init(bytes);
    if (!std.mem.eql(u8, &(try reader.takeArray(4)), &frame_magic)) return error.InvalidMagic;
    if (try reader.readU16() != protocol_version) return error.UnsupportedVersion;
    const flags = try reader.readU16();
    if ((flags & ~final_frame_flag) != 0) return error.UnsupportedFlags;
    const header = FrameHeader{
        .request_id = try reader.takeArray(16),
        .generation = try reader.readU64(),
        .frame_index = try reader.readU32(),
        .payload_len = try reader.readU32(),
        .payload_offset = try reader.readU64(),
        .payload_digest = try reader.takeArray(identity.Sha256.digest_length),
        .final = (flags & final_frame_flag) != 0,
    };
    if (reader.offset != bytes.len) return error.TrailingBytes;
    try header.validate();
    return header;
}

pub fn encodeTensorDescriptor(descriptor: TensorDescriptor, capsule_total_bytes: u64) WireError![tensor_descriptor_wire_len]u8 {
    try descriptor.validate(capsule_total_bytes);
    var output = [_]u8{0} ** tensor_descriptor_wire_len;
    var writer = Writer.init(&output);
    try writer.putBytes(&tensor_magic);
    try writer.putU16(protocol_version);
    try writer.putU8(@intFromEnum(descriptor.kind));
    try writer.putU8(@intFromEnum(descriptor.dtype));
    try writer.putU8(@intFromEnum(descriptor.layout));
    try writer.putU8(descriptor.rank);
    try writer.putU16(descriptor.layer);
    try writer.putU16(0);
    for (descriptor.dimensions) |dimension| try writer.putU64(dimension);
    try writer.putU64(descriptor.byte_offset);
    try writer.putU64(descriptor.byte_len);
    try writer.putBytes(&descriptor.digest);
    try writer.putU16(0);
    if (writer.offset != output.len) return error.TrailingBytes;
    return output;
}

pub fn decodeTensorDescriptor(bytes: []const u8, capsule_total_bytes: u64) WireError!TensorDescriptor {
    if (bytes.len != tensor_descriptor_wire_len) return error.BufferTooSmall;
    var reader = Reader.init(bytes);
    if (!std.mem.eql(u8, &(try reader.takeArray(4)), &tensor_magic)) return error.InvalidMagic;
    if (try reader.readU16() != protocol_version) return error.UnsupportedVersion;
    var descriptor = TensorDescriptor{
        .kind = std.enums.fromInt(TensorKind, try reader.readU8()) orelse return error.InvalidEnumTag,
        .dtype = std.enums.fromInt(capabilities.DType, try reader.readU8()) orelse return error.InvalidEnumTag,
        .layout = std.enums.fromInt(TensorLayout, try reader.readU8()) orelse return error.InvalidEnumTag,
        .rank = try reader.readU8(),
        .layer = try reader.readU16(),
        .dimensions = undefined,
        .byte_offset = undefined,
        .byte_len = undefined,
        .digest = undefined,
    };
    if (try reader.readU16() != 0) return error.NonZeroReservedBytes;
    for (&descriptor.dimensions) |*dimension| dimension.* = try reader.readU64();
    descriptor.byte_offset = try reader.readU64();
    descriptor.byte_len = try reader.readU64();
    descriptor.digest = try reader.takeArray(identity.Sha256.digest_length);
    if (try reader.readU16() != 0) return error.NonZeroReservedBytes;
    if (reader.offset != bytes.len) return error.TrailingBytes;
    try descriptor.validate(capsule_total_bytes);
    return descriptor;
}

pub const ImportState = enum {
    receiving,
    validated,
    committed,
    aborted,
};

pub const ImportError = error{
    NotReceiving,
    RequestMismatch,
    GenerationMismatch,
    FrameIndexMismatch,
    PayloadOffsetMismatch,
    PayloadLengthMismatch,
    PayloadDigestMismatch,
    CapsuleLengthExceeded,
    FinalLengthMismatch,
    MissingFinalMarker,
    CapsuleDigestMismatch,
    NotValidated,
    AlreadyCommitted,
} || FrameError;

/// Integrity/state ledger for a staging cache. Callers write only to staging
/// storage while this transaction is `receiving` or `validated`; live decode
/// state may become visible only after `commit` succeeds.
pub const ImportTransaction = struct {
    expected: Header,
    state: ImportState = .receiving,
    next_frame_index: u32 = 0,
    received_bytes: u64 = 0,
    body_hasher: identity.Sha256 = identity.Sha256.init(.{}),

    pub fn init(expected: Header) HeaderError!ImportTransaction {
        try expected.validate();
        return .{ .expected = expected };
    }

    pub fn acceptFrame(self: *ImportTransaction, frame: FrameHeader, payload: []const u8) ImportError!void {
        if (self.state != .receiving) return error.NotReceiving;
        try frame.validate();
        if (!std.mem.eql(u8, &frame.request_id, &self.expected.request_id)) return error.RequestMismatch;
        if (frame.generation != self.expected.generation) return error.GenerationMismatch;
        if (frame.frame_index != self.next_frame_index) return error.FrameIndexMismatch;
        if (frame.payload_offset != self.received_bytes) return error.PayloadOffsetMismatch;
        if (payload.len != frame.payload_len) return error.PayloadLengthMismatch;
        if (!identity.eql(identity.sha256(payload), frame.payload_digest)) return error.PayloadDigestMismatch;
        const next_total = std.math.add(u64, self.received_bytes, frame.payload_len) catch return error.CapsuleLengthExceeded;
        if (next_total > self.expected.total_bytes) return error.CapsuleLengthExceeded;
        if (frame.final and next_total != self.expected.total_bytes) return error.FinalLengthMismatch;
        if (!frame.final and next_total == self.expected.total_bytes) return error.MissingFinalMarker;

        self.body_hasher.update(payload);
        self.received_bytes = next_total;
        self.next_frame_index += 1;
        if (!frame.final) return;

        if (!identity.eql(identity.finish(self.body_hasher), self.expected.body_digest)) {
            self.state = .aborted;
            return error.CapsuleDigestMismatch;
        }
        self.state = .validated;
    }

    pub fn commit(self: *ImportTransaction) ImportError!void {
        if (self.state == .committed) return error.AlreadyCommitted;
        if (self.state != .validated) return error.NotValidated;
        self.state = .committed;
    }

    pub fn abort(self: *ImportTransaction) ImportError!void {
        if (self.state == .committed) return error.AlreadyCommitted;
        self.state = .aborted;
    }

    pub fn liveStateVisible(self: ImportTransaction) bool {
        return self.state == .committed;
    }
};

const Writer = struct {
    bytes: []u8,
    offset: usize = 0,

    fn init(bytes: []u8) Writer {
        return .{ .bytes = bytes };
    }

    fn putBytes(self: *Writer, value: []const u8) WireError!void {
        if (value.len > self.bytes.len - self.offset) return error.BufferTooSmall;
        @memcpy(self.bytes[self.offset..][0..value.len], value);
        self.offset += value.len;
    }

    fn putU8(self: *Writer, value: u8) WireError!void {
        try self.putBytes(&.{value});
    }

    fn putU16(self: *Writer, value: u16) WireError!void {
        var bytes: [2]u8 = undefined;
        std.mem.writeInt(u16, &bytes, value, .big);
        try self.putBytes(&bytes);
    }

    fn putU32(self: *Writer, value: u32) WireError!void {
        var bytes: [4]u8 = undefined;
        std.mem.writeInt(u32, &bytes, value, .big);
        try self.putBytes(&bytes);
    }

    fn putU64(self: *Writer, value: u64) WireError!void {
        var bytes: [8]u8 = undefined;
        std.mem.writeInt(u64, &bytes, value, .big);
        try self.putBytes(&bytes);
    }
};

const Reader = struct {
    bytes: []const u8,
    offset: usize = 0,

    fn init(bytes: []const u8) Reader {
        return .{ .bytes = bytes };
    }

    fn take(self: *Reader, length: usize) WireError![]const u8 {
        if (length > self.bytes.len - self.offset) return error.BufferTooSmall;
        const result = self.bytes[self.offset..][0..length];
        self.offset += length;
        return result;
    }

    fn takeArray(self: *Reader, comptime length: usize) WireError![length]u8 {
        var result: [length]u8 = undefined;
        @memcpy(&result, try self.take(length));
        return result;
    }

    fn readU8(self: *Reader) WireError!u8 {
        return (try self.takeArray(1))[0];
    }

    fn readU16(self: *Reader) WireError!u16 {
        const bytes = try self.takeArray(2);
        return std.mem.readInt(u16, &bytes, .big);
    }

    fn readU32(self: *Reader) WireError!u32 {
        const bytes = try self.takeArray(4);
        return std.mem.readInt(u32, &bytes, .big);
    }

    fn readU64(self: *Reader) WireError!u64 {
        const bytes = try self.takeArray(8);
        return std.mem.readInt(u64, &bytes, .big);
    }
};

fn allZero(bytes: []const u8) bool {
    for (bytes) |byte| if (byte != 0) return false;
    return true;
}

fn testHeader(body: []const u8) Header {
    return .{
        .request_id = [_]u8{1} ** 16,
        .session_id = [_]u8{2} ** 16,
        .generation = 7,
        .model_digest = identity.sha256("model"),
        .tokenizer_digest = identity.sha256("tokenizer"),
        .chat_template_digest = identity.sha256("template"),
        .backend_build_digest = identity.sha256("backend"),
        .state_abi_digest = identity.sha256("state-abi"),
        .target_layout_digest = identity.sha256("layout"),
        .context_profile_digest = identity.sha256("profile"),
        .rope_parameters_digest = identity.sha256("rope"),
        .sampling_config_digest = identity.sha256("sampling"),
        .backend = .mock,
        .dtype = .bf16,
        .quantization = .none,
        .position = .mrope,
        .sampling_mode = .greedy,
        .drafter_kind = .serial,
        .sequence_length = 262_144,
        .layer_start = 0,
        .layer_end = 40,
        .tensor_count = 50,
        .total_bytes = body.len,
        .rng_state_version = 1,
        .drafter_abi_version = session_pin.drafter_abi_version,
        .rng_stream_id = [_]u8{3} ** 16,
        .drafter_checkpoint_digest = identity.zero_digest,
        .body_digest = identity.sha256(body),
    };
}

test "PrefillCapsule header and tensor descriptor round trip" {
    const original = testHeader("abcdef");
    const wire = try encodeHeader(original);
    const decoded = try decodeHeader(&wire);
    try std.testing.expectEqual(original.generation, decoded.generation);
    try std.testing.expect(identity.eql(original.model_digest, decoded.model_digest));
    try std.testing.expect(identity.eql(original.body_digest, decoded.body_digest));

    const descriptor = TensorDescriptor{
        .kind = .full_attention_k,
        .dtype = .bf16,
        .layout = .attention_bhsd,
        .rank = 4,
        .layer = 3,
        .dimensions = .{ 1, 2, 3, 4 },
        .byte_offset = 0,
        .byte_len = 6,
        .digest = identity.sha256("abcdef"),
    };
    const descriptor_wire = try encodeTensorDescriptor(descriptor, 6);
    const descriptor_decoded = try decodeTensorDescriptor(&descriptor_wire, 6);
    try std.testing.expectEqual(descriptor.kind, descriptor_decoded.kind);
    try std.testing.expectEqualSlices(u64, &descriptor.dimensions, &descriptor_decoded.dimensions);
}

test "transactional import exposes state only after final digest and commit" {
    const body = "abcdef";
    var transaction = try ImportTransaction.init(testHeader(body));
    const first = try FrameHeader.forPayload(transaction.expected.request_id, 7, 0, 0, body[0..3], false);
    try transaction.acceptFrame(first, body[0..3]);
    try std.testing.expectEqual(ImportState.receiving, transaction.state);
    try std.testing.expect(!transaction.liveStateVisible());

    const second = try FrameHeader.forPayload(transaction.expected.request_id, 7, 1, 3, body[3..], true);
    const wire = try encodeFrameHeader(second);
    try transaction.acceptFrame(try decodeFrameHeader(&wire), body[3..]);
    try std.testing.expectEqual(ImportState.validated, transaction.state);
    try std.testing.expect(!transaction.liveStateVisible());
    try transaction.commit();
    try std.testing.expect(transaction.liveStateVisible());
}

test "late and corrupt frames cannot advance a transaction" {
    const body = "abcdef";
    var transaction = try ImportTransaction.init(testHeader(body));
    var late = try FrameHeader.forPayload(transaction.expected.request_id, 8, 0, 0, body[0..3], false);
    try std.testing.expectError(error.GenerationMismatch, transaction.acceptFrame(late, body[0..3]));
    try std.testing.expectEqual(@as(u32, 0), transaction.next_frame_index);

    late.generation = 7;
    try std.testing.expectError(error.PayloadDigestMismatch, transaction.acceptFrame(late, "xyz"));
    try std.testing.expectEqual(@as(u64, 0), transaction.received_bytes);
    try std.testing.expectEqual(ImportState.receiving, transaction.state);
}

test "whole-capsule mismatch aborts staging and forbids commit" {
    var header = testHeader("abcdef");
    header.body_digest = identity.sha256("abcdeg");
    var transaction = try ImportTransaction.init(header);
    const frame = try FrameHeader.forPayload(header.request_id, header.generation, 0, 0, "abcdef", true);
    try std.testing.expectError(error.CapsuleDigestMismatch, transaction.acceptFrame(frame, "abcdef"));
    try std.testing.expectEqual(ImportState.aborted, transaction.state);
    try std.testing.expectError(error.NotValidated, transaction.commit());
    try std.testing.expect(!transaction.liveStateVisible());
}
