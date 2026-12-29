//! What the loops need of the CPU.

use std::ffi::{CStr, c_char};

/// The instructions that the loops use here, or null where the CPU lacks those they need. No
/// other function may then run.
#[unsafe(no_mangle)]
pub extern "C" fn crake_instructions() -> *const c_char {
    instructions().map_or(std::ptr::null(), CStr::as_ptr)
}

#[cfg(target_arch = "aarch64")]
fn instructions() -> Option<&'static CStr> {
    Some(if crate::sme::available() {
        c"SME2"
    } else {
        c"NEON"
    })
}

#[cfg(target_arch = "x86_64")]
fn instructions() -> Option<&'static CStr> {
    use crate::vector::{supported, wide};
    supported().then(|| if wide() { c"AVX-512" } else { c"AVX2" })
}

/// Whether linear layers are faster with weights as `ops::Weight` packs them.
#[unsafe(no_mangle)]
pub extern "C" fn crake_packs_weights() -> bool {
    #[cfg(target_arch = "aarch64")]
    return crate::sme::available();
    // Rows of other weights lie up to 4 KiB apart, so that they share few sets of the L1 cache:
    // 16 rows of Kumo-Tabular, 1,000 in the context, took 30 ms and take 22 with these.
    #[cfg(target_arch = "x86_64")]
    true
}
