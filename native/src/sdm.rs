//! The transformer block of NVIDIA's sdm, which Kumo-Tabular and TabICLv2 are both made of.
//! `kumo.rs` and `tabicl.rs` arrange such blocks into their networks.
//!
//! Its layers have a bias. Kumo normalises rows by their RMS and also every head's queries
//! and keys; TabICL takes LayerNorms.
//!
//! Adapted from structured-data-models (Apache-2.0) and rewritten in Rust; see
//! THIRD_PARTY_NOTICES.md.

use crate::blas::{Matrix, multiply};
use crate::ops::*;
use crate::team::{Scratch, Shared, share, share_queries};
use std::ptr::null;

const LAYER_NORM_EPS: f32 = 1e-5;
const HEAD_NORM_EPS: f32 = 1e-6;
/// Hidden channels of the gate on the queries.
const GATE: usize = 64;

/// Weights are [inputs, outputs]. A null pointer is a step that the block does not have.
#[repr(C)]
pub struct Block {
    q_gain: *const f32,
    q_bias: *const f32,
    kv_gain: *const f32,
    kv_bias: *const f32,
    q_proj: *const f32,
    q_proj_bias: *const f32,
    /// [width, 2 * stored heads * channels]: keys, then values.
    kv_proj: *const f32,
    kv_proj_bias: *const f32,
    /// [width]: what the query scaling multiplies each channel by, for this context's length.
    factor: *const f32,
    gate_up: *const f32,
    gate_up_bias: *const f32,
    gate_down: *const f32,
    gate_down_bias: *const f32,
    out_proj: *const f32,
    out_proj_bias: *const f32,
    ff_gain: *const f32,
    ff_bias: *const f32,
    up: *const f32,
    up_bias: *const f32,
    down: *const f32,
    down_bias: *const f32,
    pub width: usize,
    pub heads: usize,
    pub stored_heads: usize,
    /// Kumo's norms, and not TabICL's.
    rms: bool,
}

/// Cosines and sines [tokens, channels / 2], by which row r turns as token `r % tokens`.
#[derive(Clone, Copy)]
pub struct Rotation {
    pub cos: *const f32,
    pub sin: *const f32,
    pub tokens: usize,
}

/// out = x * weight + bias
unsafe fn affine(
    x: *const f32,
    weight: *const f32,
    bias: *const f32,
    out: *mut f32,
    n: usize,
    inputs: usize,
    outputs: usize,
) {
    for r in 0..n {
        std::ptr::copy_nonoverlapping(bias, out.add(r * outputs), outputs);
    }
    linear(x, weight, 1.0, out, n, inputs, outputs);
}

impl Block {
    pub fn sizes(&self, rows: usize) -> Sizes {
        let channels = self.width / self.heads;
        Sizes {
            heads: self.heads,
            stored_heads: self.stored_heads,
            channels,
            rows,
            // `shape_heads` leaves numbers whose squares have a mean of 1 at most.
            key_length: if self.rms {
                (channels as f32).sqrt()
            } else {
                f32::INFINITY
            },
        }
    }

    /// Floats that any method takes for `n` rows that read `rows` others.
    pub fn scratch(&self, n: usize, rows: usize) -> usize {
        let gate = if self.gate_up.is_null() { 0 } else { GATE };
        n * (5 * self.width + self.heads * gate) + attend_scratch(n, self.sizes(rows))
    }

    unsafe fn norm(
        &self,
        x: *const f32,
        gain: *const f32,
        bias: *const f32,
        out: *mut f32,
        n: usize,
    ) {
        if self.rms {
            rms_norm(x, gain, f32::EPSILON, 1.0, out, n, self.width);
        } else {
            layer_norm(x, gain, bias, LAYER_NORM_EPS, out, n, self.width);
        }
    }

    unsafe fn shape_heads(&self, x: *mut f32, n: usize, heads: usize, turn: Option<Rotation>) {
        let channels = self.width / self.heads;
        if let Some(Rotation { cos, sin, tokens }) = turn {
            rotate(x, cos, sin, tokens, n, heads, channels);
        }
        if self.rms {
            rms_norm(x, null(), HEAD_NORM_EPS, 1.0, x, n * heads, channels);
        }
    }

    /// The scaled queries [n, width] of rows x [n, width], into q.
    pub unsafe fn queries(
        &self,
        x: *const f32,
        n: usize,
        turn: Option<Rotation>,
        q: *mut f32,
        mut scratch: Scratch,
    ) {
        let (d, heads) = (self.width, self.heads);
        let h = scratch.take(n * d);
        self.norm(x, self.q_gain, self.q_bias, h, n);
        affine(h, self.q_proj, self.q_proj_bias, q, n, d, d);
        self.shape_heads(q, n, heads, turn);
        if !self.gate_up.is_null() {
            // The gate reads the queries before any scaling.
            let (gate, up) = (h, scratch.take(n * heads * GATE));
            let c = d / heads;
            affine(q, self.gate_up, self.gate_up_bias, up, n * heads, c, GATE);
            gelu(up, n * heads * GATE);
            let (weight, bias) = (self.gate_down, self.gate_down_bias);
            affine(up, weight, bias, gate, n * heads, GATE, c);
            times_one_plus_tanh(q, gate, n * d);
        }
        if !self.factor.is_null() {
            for r in 0..n {
                for i in 0..d {
                    *q.add(r * d + i) *= *self.factor.add(i);
                }
            }
        }
    }

    /// Stores the keys and values of rows x [n, width], the first being the context's row
    /// `first`.
    pub unsafe fn store(
        &self,
        x: *const f32,
        first: usize,
        n: usize,
        turn: Option<Rotation>,
        to: Context,
        mut scratch: Scratch,
    ) {
        let d = self.width;
        let stored = self.stored_heads * d / self.heads;
        let h = scratch.take(n * d);
        self.norm(x, self.kv_gain, self.kv_bias, h, n);
        let side = [
            (0, to.keys.cast_mut(), true),
            (stored, to.values.cast_mut(), false),
        ];
        for (from, to_side, is_key) in side {
            let out = scratch.take(n * stored);
            for r in 0..n {
                let bias = self.kv_proj_bias.add(from);
                std::ptr::copy_nonoverlapping(bias, out.add(r * stored), stored);
            }
            let weight = Matrix {
                at: self.kv_proj.add(from),
                step: 2 * stored,
            };
            let sizes = (n, d, stored);
            multiply(1.0, dense(h, d), weight, 1.0, dense(out, stored), sizes, 1);
            if is_key {
                self.shape_heads(out, n, self.stored_heads, turn);
                store_keys(out, stored, to_side, first, n, to.sizes);
            } else {
                store_values(out, stored, to_side, first, n, to.sizes);
            }
        }
    }

    /// Completes the block for rows x [n, width], in place, given what they read.
    pub unsafe fn finish(&self, x: *mut f32, read: *const f32, n: usize, mut scratch: Scratch) {
        let d = self.width;
        let h = scratch.take(n * d);
        affine(read, self.out_proj, self.out_proj_bias, h, n, d, d);
        add(x, h, n * d);
        let up = scratch.take(2 * n * d);
        self.norm(x, self.ff_gain, self.ff_bias, h, n);
        affine(h, self.up, self.up_bias, up, n, d, 2 * d);
        gelu(up, 2 * n * d);
        affine(up, self.down, self.down_bias, h, n, 2 * d, d);
        add(x, h, n * d);
    }

    /// The whole block for rows x [n, width] that read a context, in place.
    pub unsafe fn run(
        &self,
        x: *mut f32,
        n: usize,
        context: Context,
        threads: usize,
        mut scratch: Scratch,
    ) {
        let q = scratch.take(n * self.width);
        let read = scratch.take(n * self.width);
        self.queries(x, n, None, q, scratch);
        self.read(q, context, read, n, threads, scratch);
        self.finish(x, read, n, scratch);
    }

    /// Attention of the `queries` q [n, width].
    pub unsafe fn read(
        &self,
        q: *const f32,
        context: Context,
        out: *mut f32,
        n: usize,
        threads: usize,
        scratch: Scratch,
    ) {
        let scale = 1.0 / (context.sizes.channels as f32).sqrt();
        attend(
            q,
            context,
            scale,
            null(),
            out,
            self.width,
            n,
            threads,
            scratch,
        );
    }
}

/// Stores the keys and values of context rows x [rows, width]: keys [stored heads, channels,
/// rows], values [stored heads, rows, channels]. The networks call `Block::store` themselves;
/// this and `sdm_block_run` hold single blocks against sdm's in the tests.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sdm_block_store(
    block: &Block,
    rows: usize,
    x: *const f32,
    keys: *mut f32,
    values: *mut f32,
    threads: usize,
) {
    const JOB: usize = 32;
    let shared = Shared::new((block, x, keys, values));
    let scratch = block.scratch(JOB, rows);
    share(threads, rows.div_ceil(JOB), scratch, |j, scratch| {
        let (block, x, keys, values) = shared.get();
        let (first, sizes) = (j * JOB, block.sizes(rows));
        let to = Context {
            keys,
            values,
            sizes,
        };
        let x = x.add(first * block.width);
        block.store(x, first, JOB.min(rows - first), None, to, scratch);
    });
}

/// Takes rows x [rows, width] through a block, in place, reading `context` others.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sdm_block_run(
    block: &Block,
    rows: usize,
    x: *mut f32,
    context: usize,
    keys: *const f32,
    values: *const f32,
    threads: usize,
) {
    let shared = Shared::new((block, x, keys, values));
    // The queries' scratch, theirs and what they read.
    let scratch = |n| block.scratch(n, context) + 2 * n * block.width;
    share_queries(threads, 1, rows, scratch, |some, scratch| {
        let (block, x, keys, values) = shared.get();
        let sizes = block.sizes(context);
        let context = Context {
            keys,
            values,
            sizes,
        };
        let x = x.add(some.first * block.width);
        block.run(x, some.rows, context, some.threads, scratch);
    });
}
