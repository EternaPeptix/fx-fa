pub const capabilities = @import("capabilities.zig");
pub const context_profile = @import("context_profile.zig");
pub const drafter = @import("drafter.zig");
pub const identity = @import("identity.zig");
pub const manifest = @import("manifest.zig");
pub const prefill_capsule = @import("prefill_capsule.zig");
pub const router = @import("router.zig");
pub const session_pin = @import("session_pin.zig");
pub const spec_tool = @import("spec_tool.zig");

test {
    _ = capabilities;
    _ = context_profile;
    _ = drafter;
    _ = identity;
    _ = manifest;
    _ = prefill_capsule;
    _ = router;
    _ = session_pin;
    _ = spec_tool;
}
