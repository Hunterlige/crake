//! Crake's networks as compiled loops: no tensors, no dispatch, no allocation per operation.
//!
//! `ops` has the steps that networks are made of, on top of `blas`, `kernels` and `sme`, and
//! `team` shares work among threads. Each network has a file, mirrored by one of the same
//! name in `crake/native/`.

// Nearly every function works on raw memory that the Python side checks and keeps alive.
#![allow(
    unsafe_op_in_unsafe_fn,
    clippy::missing_safety_doc,
    clippy::too_many_arguments,
    clippy::needless_range_loop
)]

#[cfg(not(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_os = "macos")
)))]
compile_error!("only Apple silicon and x86-64 have kernels so far");

#[cfg_attr(target_arch = "x86_64", path = "x86/blas.rs")]
mod blas;
mod cpu;
#[cfg_attr(target_arch = "x86_64", path = "x86/kernels.rs")]
mod kernels;
mod kumo;
mod kumo_recipe;
mod ops;
mod sdm;
#[cfg(target_arch = "aarch64")]
mod sme;
mod survivalpfn;
mod tabdpt;
mod tabicl;
mod team;
#[cfg(target_arch = "x86_64")]
#[path = "x86/vector.rs"]
mod vector;
