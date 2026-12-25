//! Attention's two products on Apple's SME2 unit (M4 and later), 16 query rows at a time.
//!
//! Between them the scores stay as a panel [keys, 16]: one vector is one key's score for 16
//! queries. SME stores and loads that without a transpose, and the softmax runs down it with
//! one lane per query. Vectors must have 64 bytes, which `available` checks.
use std::arch::{asm, global_asm};
use std::ffi::{CStr, c_char};
use std::sync::OnceLock;

pub const ROWS: usize = 16;
/// Keys come in groups of this many: `scores` writes up to 63 rows more than there are keys.
pub const KEYS: usize = 64;

unsafe extern "C" {
    /// panel[j][r] = sum over c of q[c][r] * k[c][j], for `panels` panels in one go, `q` and
    /// `panel` moving on by [channels, 16] and by [keys rounded up to 64, 16]. `ldk` in bytes.
    pub fn sme_scores(
        q: *const f32,
        k: *const f32,
        ldk: usize,
        channels: usize,
        keys: usize,
        panel: *mut f32,
        panels: usize,
    );
    /// out[r][c] = sum over j of panel[j][r] * v[j][c], for 64 / W channels of W panels, the
    /// panels `stride` floats apart and their 16 rows of `out` one after the other. Keys are
    /// summed 256 at a time, and those sums then added up. `ldv` and `ldo` in bytes.
    pub fn sme_values1(
        panel: *const f32,
        stride: usize,
        v: *const f32,
        ldv: usize,
        keys: usize,
        out: *mut f32,
        ldo: usize,
    );
    pub fn sme_values2(
        panel: *const f32,
        stride: usize,
        v: *const f32,
        ldv: usize,
        keys: usize,
        out: *mut f32,
        ldo: usize,
    );
    pub fn sme_values4(
        panel: *const f32,
        stride: usize,
        v: *const f32,
        ldv: usize,
        keys: usize,
        out: *mut f32,
        ldo: usize,
    );
}

/// Whether this CPU has the unit, and no function up the stack left work in it: TPIDR2_EL0 is
/// then set, and Arm's calling convention would have us save that work first.
pub fn available() -> bool {
    static PRESENT: OnceLock<bool> = OnceLock::new();
    let present = *PRESENT.get_or_init(|| {
        system_value(c"hw.optional.arm.FEAT_SME2") == Some(1)
            && system_value(c"hw.optional.arm.sme_max_svl_b") == Some(64)
    });
    present && {
        let parked: u64;
        unsafe { asm!("mrs {}, S3_3_C13_C0_5", out(reg) parked, options(nomem, nostack)) };
        parked == 0
    }
}

fn system_value(name: &CStr) -> Option<u32> {
    unsafe extern "C" {
        fn sysctlbyname(
            name: *const c_char,
            old: *mut u32,
            len: *mut usize,
            new: *const u8,
            new_len: usize,
        ) -> i32;
    }
    let (mut value, mut len) = (0, size_of::<u32>());
    let status = unsafe { sysctlbyname(name.as_ptr(), &mut value, &mut len, std::ptr::null(), 0) };
    (status == 0).then_some(value)
}

macro_rules! kernel {
    ($name:literal, $($body:literal),* $(,)?) => {
        global_asm!(
            ".arch armv9-a+sme2", ".p2align 4",
            concat!(".globl _", $name), concat!("_", $name, ":"),
            "stp d8, d9, [sp, #-64]!", "stp d10, d11, [sp, #16]", "stp d12, d13, [sp, #32]", "stp d14, d15, [sp, #48]",
            "smstart", "ptrue p0.s",
            $($body),*,
            "smstop", "ldp d10, d11, [sp, #16]", "ldp d12, d13, [sp, #32]", "ldp d14, d15, [sp, #48]", "ldp d8, d9, [sp], #64", "ret",
        );
    };
}

// x0 q, x1 k, x2 ldk, x3 channels, x4 keys, x5 panel, x6 panels
kernel!(
    "sme_scores",
    "ptrue pn9.s",
    "1:",
    "mov x8, #0",
    "2:",
    "whilelt pn8.s, x8, x4, vlx4",
    "zero {{za}}",
    "mov x9, x0",
    "add x10, x1, x8, lsl #2",
    "mov x11, x3",
    "3:",
    "ld1w {{z0.s-z3.s}}, pn8/z, [x10]",
    "ld1w {{z4.s}}, p0/z, [x9]",
    "add x10, x10, x2",
    "add x9, x9, #64",
    "subs x11, x11, #1",
    "fmopa za0.s, p0/m, p0/m, z0.s, z4.s",
    "fmopa za1.s, p0/m, p0/m, z1.s, z4.s",
    "fmopa za2.s, p0/m, p0/m, z2.s, z4.s",
    "fmopa za3.s, p0/m, p0/m, z3.s, z4.s",
    "b.ne 3b",
    "mov w12, #0",
    "add x13, x5, #1024",
    "add x14, x5, #2048",
    "add x15, x5, #3072",
    "4:",
    "mova {{z0.s-z3.s}}, za0h.s[w12, 0:3]",
    "mova {{z4.s-z7.s}}, za1h.s[w12, 0:3]",
    "mova {{z16.s-z19.s}}, za2h.s[w12, 0:3]",
    "mova {{z20.s-z23.s}}, za3h.s[w12, 0:3]",
    "st1w {{z0.s-z3.s}}, pn9, [x5]",
    "st1w {{z4.s-z7.s}}, pn9, [x13]",
    "st1w {{z16.s-z19.s}}, pn9, [x14]",
    "st1w {{z20.s-z23.s}}, pn9, [x15]",
    "add x5, x5, #256",
    "add x13, x13, #256",
    "add x14, x14, #256",
    "add x15, x15, #256",
    "add w12, w12, #4",
    "cmp w12, #16",
    "b.ne 4b",
    "add x5, x5, #3072",
    "add x8, x8, #64",
    "cmp x8, x4",
    "b.lt 2b",
    "mov x0, x9",
    "subs x6, x6, #1",
    "b.ne 1b",
);

// x0 panel, x2 v, x3 ldv, x4 keys, x5 out, x6 ldo. x7 is 1 once `out` holds sums to add to.
kernel!(
    "sme_values1",
    "ptrue pn8.s",
    "mov x7, #0",
    "mov x14, #256",
    "1:",
    "zero {{za}}",
    "cmp x4, x14",
    "csel x13, x4, x14, lt",
    "sub x4, x4, x13",
    "2:",
    "ld1w {{z0.s-z3.s}}, pn8/z, [x2]",
    "ld1w {{z4.s}}, p0/z, [x0]",
    "add x2, x2, x3",
    "add x0, x0, #64",
    "subs x13, x13, #1",
    "fmopa za0.s, p0/m, p0/m, z4.s, z0.s",
    "fmopa za1.s, p0/m, p0/m, z4.s, z1.s",
    "fmopa za2.s, p0/m, p0/m, z4.s, z2.s",
    "fmopa za3.s, p0/m, p0/m, z4.s, z3.s",
    "b.ne 2b",
    "mov w12, #0",
    "mov x9, x5",
    "3:",
    "mova z0.s, p0/m, za0h.s[w12, 0]",
    "mova z1.s, p0/m, za1h.s[w12, 0]",
    "mova z2.s, p0/m, za2h.s[w12, 0]",
    "mova z3.s, p0/m, za3h.s[w12, 0]",
    "cbz x7, 4f",
    "ld1w {{z4.s-z7.s}}, pn8/z, [x9]",
    "fadd z0.s, z0.s, z4.s",
    "fadd z1.s, z1.s, z5.s",
    "fadd z2.s, z2.s, z6.s",
    "fadd z3.s, z3.s, z7.s",
    "4:",
    "st1w {{z0.s-z3.s}}, pn8, [x9]",
    "add x9, x9, x6",
    "add w12, w12, #1",
    "cmp w12, #16",
    "b.ne 3b",
    "mov x7, #1",
    "cbnz x4, 1b",
);

// As before; x1 stride, x8 the second panel.
kernel!(
    "sme_values2",
    "ptrue pn8.s",
    "mov x7, #0",
    "mov x14, #256",
    "add x8, x0, x1, lsl #2",
    "1:",
    "zero {{za}}",
    "cmp x4, x14",
    "csel x13, x4, x14, lt",
    "sub x4, x4, x13",
    "2:",
    "ld1w {{z0.s-z1.s}}, pn8/z, [x2]",
    "ld1w {{z4.s}}, p0/z, [x0]",
    "ld1w {{z5.s}}, p0/z, [x8]",
    "add x2, x2, x3",
    "add x0, x0, #64",
    "add x8, x8, #64",
    "subs x13, x13, #1",
    "fmopa za0.s, p0/m, p0/m, z4.s, z0.s",
    "fmopa za1.s, p0/m, p0/m, z4.s, z1.s",
    "fmopa za2.s, p0/m, p0/m, z5.s, z0.s",
    "fmopa za3.s, p0/m, p0/m, z5.s, z1.s",
    "b.ne 2b",
    "mov w12, #0",
    "mov x9, x5",
    "add x10, x5, x6, lsl #4",
    "3:",
    "mova z0.s, p0/m, za0h.s[w12, 0]",
    "mova z1.s, p0/m, za1h.s[w12, 0]",
    "mova z2.s, p0/m, za2h.s[w12, 0]",
    "mova z3.s, p0/m, za3h.s[w12, 0]",
    "cbz x7, 4f",
    "ld1w {{z4.s-z5.s}}, pn8/z, [x9]",
    "ld1w {{z6.s-z7.s}}, pn8/z, [x10]",
    "fadd z0.s, z0.s, z4.s",
    "fadd z1.s, z1.s, z5.s",
    "fadd z2.s, z2.s, z6.s",
    "fadd z3.s, z3.s, z7.s",
    "4:",
    "st1w {{z0.s-z1.s}}, pn8, [x9]",
    "st1w {{z2.s-z3.s}}, pn8, [x10]",
    "add x9, x9, x6",
    "add x10, x10, x6",
    "add w12, w12, #1",
    "cmp w12, #16",
    "b.ne 3b",
    "mov x7, #1",
    "cbnz x4, 1b",
);

kernel!(
    "sme_values4",
    "mov x7, #0",
    "mov x14, #256",
    "add x8, x0, x1, lsl #2",
    "add x15, x0, x1, lsl #3",
    "add x16, x8, x1, lsl #3",
    "1:",
    "zero {{za}}",
    "cmp x4, x14",
    "csel x13, x4, x14, lt",
    "sub x4, x4, x13",
    "2:",
    "ld1w {{z0.s}}, p0/z, [x2]",
    "ld1w {{z4.s}}, p0/z, [x0]",
    "ld1w {{z5.s}}, p0/z, [x8]",
    "ld1w {{z6.s}}, p0/z, [x15]",
    "ld1w {{z7.s}}, p0/z, [x16]",
    "add x2, x2, x3",
    "add x0, x0, #64",
    "add x8, x8, #64",
    "add x15, x15, #64",
    "add x16, x16, #64",
    "subs x13, x13, #1",
    "fmopa za0.s, p0/m, p0/m, z4.s, z0.s",
    "fmopa za1.s, p0/m, p0/m, z5.s, z0.s",
    "fmopa za2.s, p0/m, p0/m, z6.s, z0.s",
    "fmopa za3.s, p0/m, p0/m, z7.s, z0.s",
    "b.ne 2b",
    "mov w12, #0",
    "mov x9, x5",
    "add x10, x5, x6, lsl #4",
    "add x11, x5, x6, lsl #5",
    "add x17, x10, x6, lsl #5",
    "3:",
    "mova z0.s, p0/m, za0h.s[w12, 0]",
    "mova z1.s, p0/m, za1h.s[w12, 0]",
    "mova z2.s, p0/m, za2h.s[w12, 0]",
    "mova z3.s, p0/m, za3h.s[w12, 0]",
    "cbz x7, 4f",
    "ld1w {{z4.s}}, p0/z, [x9]",
    "ld1w {{z5.s}}, p0/z, [x10]",
    "ld1w {{z6.s}}, p0/z, [x11]",
    "ld1w {{z7.s}}, p0/z, [x17]",
    "fadd z0.s, z0.s, z4.s",
    "fadd z1.s, z1.s, z5.s",
    "fadd z2.s, z2.s, z6.s",
    "fadd z3.s, z3.s, z7.s",
    "4:",
    "st1w {{z0.s}}, p0, [x9]",
    "st1w {{z1.s}}, p0, [x10]",
    "st1w {{z2.s}}, p0, [x11]",
    "st1w {{z3.s}}, p0, [x17]",
    "add x9, x9, x6",
    "add x10, x10, x6",
    "add x11, x11, x6",
    "add x17, x17, x6",
    "add w12, w12, #1",
    "cmp w12, #16",
    "b.ne 3b",
    "mov x7, #1",
    "cbnz x4, 1b",
);
