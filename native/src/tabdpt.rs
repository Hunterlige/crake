//! TabDPT: each row reads the context rows, first itself through a pre-norm attention with a
//! gate per head, then through a gated feed-forward (SwiGLU).
//!
//! Adapted from TabDPT (Apache-2.0) and rewritten in Rust; see THIRD_PARTY_NOTICES.md.

use crate::ops::*;
use crate::team::{Scratch, Shared, share, share_queries};

const NORM_EPS: f32 = 1e-5;
const HEAD_NORM_EPS: f32 = 1e-8;
/// Rows per job of a fit. More leave threads waiting for the last one of a layer.
const FIT_ROWS: usize = 32;

#[repr(C)]
pub struct Layer {
    attn_gain: *const f32,
    attn_bias: *const f32,
    q_proj: *const f32,
    q_gate: *const f32,
    q_gain: *const f32,
    k_proj: *const f32,
    k_gain: *const f32,
    /// [width + label width, width]
    v_proj: *const f32,
    out_proj: *const f32,
    ff_gain: *const f32,
    ff_bias: *const f32,
    up: *const f32,
    down: *const f32,
}

#[repr(C)]
pub struct Net {
    layers: *const Layer,
    depth: usize,
    width: usize,
    heads: usize,
    ff: usize,
    label: usize,
}

#[repr(C)]
pub struct Cache {
    /// Per layer, [passes, heads, channels, rows].
    keys: *const *mut f32,
    /// Per layer, [passes, heads, rows, channels].
    values: *const *mut f32,
    passes: usize,
    rows: usize,
    scale: f32,
}

impl Net {
    unsafe fn layer(&self, i: usize) -> &Layer {
        assert!(i < self.depth);
        &*self.layers.add(i)
    }

    fn sizes(&self, cache: &Cache) -> Sizes {
        Sizes {
            heads: self.heads,
            stored_heads: self.heads,
            channels: self.width / self.heads,
            rows: cache.rows,
            key_length: f32::INFINITY,
        }
    }

    unsafe fn context(&self, cache: &Cache, layer: usize, pass: usize) -> Context {
        let from = pass * cache.rows * self.width;
        Context {
            keys: (*cache.keys.add(layer)).add(from),
            values: (*cache.values.add(layer)).add(from),
            sizes: self.sizes(cache),
        }
    }

    fn scratch(&self, n: usize, cache: &Cache) -> usize {
        n * (3 * self.width + self.heads + 3 * self.ff) + attend_scratch(n, self.sizes(cache))
    }

    /// Takes rows x [n, width] through a layer.
    unsafe fn run_layer(
        &self,
        w: &Layer,
        context: Context,
        scale: f32,
        x: *mut f32,
        n: usize,
        threads: usize,
        mut scratch: Scratch,
    ) {
        let (d, heads, ff) = (self.width, self.heads, self.ff);
        let h = scratch.take(n * d);
        let q = scratch.take(n * d);
        let read = scratch.take(n * d);
        let gate = scratch.take(n * heads);
        layer_norm(x, w.attn_gain, w.attn_bias, NORM_EPS, h, n, d);
        linear(h, w.q_proj, 0.0, q, n, d, d);
        linear(q, w.q_gate, 0.0, gate, n, d, heads);
        sigmoid(gate, n * heads);
        rms_norm(q, w.q_gain, HEAD_NORM_EPS, 1.0, q, n * heads, d / heads);
        attend(q, context, scale, gate, h, d, n, threads, scratch);
        linear(h, w.out_proj, 0.0, read, n, d, d);
        add(x, read, n * d);

        layer_norm(x, w.ff_gain, w.ff_bias, NORM_EPS, h, n, d);
        let up = scratch.take(2 * n * ff);
        let gated = scratch.take(n * ff);
        linear(h, w.up, 0.0, up, n, d, 2 * ff);
        for r in 0..n {
            let gate = up.add(2 * r * ff);
            silu_times(gate, gate.add(ff), gated.add(r * ff), ff);
        }
        linear(gated, w.down, 1.0, x, n, ff, d);
    }

    /// Stores the keys and values of context rows x [n, width], the first being row `first`.
    unsafe fn store(
        &self,
        w: &Layer,
        to: Context,
        x: *const f32,
        labels: *const f32,
        first: usize,
        n: usize,
        mut scratch: Scratch,
    ) {
        let (d, heads) = (self.width, self.heads);
        let h = scratch.take(n * d);
        let out = scratch.take(n * d);
        layer_norm(x, w.attn_gain, w.attn_bias, NORM_EPS, h, n, d);
        linear(h, w.k_proj, 0.0, out, n, d, d);
        rms_norm(out, w.k_gain, HEAD_NORM_EPS, 1.0, out, n * heads, d / heads);
        store_keys(out, d, to.keys.cast_mut(), first, n, to.sizes);
        linear(h, w.v_proj, 0.0, out, n, d, d);
        linear(labels, w.v_proj.add(d * d), 1.0, out, n, self.label, d);
        store_values(out, d, to.values.cast_mut(), first, n, to.sizes);
    }
}

/// Takes embedded query rows x [cache.passes, rows, width] through every layer, in place.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tabdpt_predict_rows(
    net: &Net,
    cache: &Cache,
    rows: usize,
    x: *mut f32,
    threads: usize,
) {
    let shared = Shared::new((net, cache, x));
    let scratch = |n| net.scratch(n, cache);
    share_queries(threads, cache.passes, rows, scratch, |some, scratch| {
        let (net, cache, x) = shared.get();
        let x = x.add((some.pass * rows + some.first) * net.width);
        for i in 0..net.depth {
            let context = net.context(cache, i, some.pass);
            let (n, threads) = (some.rows, some.threads);
            net.run_layer(net.layer(i), context, cache.scale, x, n, threads, scratch);
        }
    });
}

/// One unit of a fit: brings context rows `first..first + rows` to layer `layer`, whose keys
/// and values it stores. x [cache.rows, width] holds all rows' states, and `labels`
/// [cache.rows, label width] their encoded labels for this layer.
///
/// Rows read the layer before, so all of them must have reached it. The cache has one pass.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tabdpt_fit_rows(
    net: &Net,
    cache: &Cache,
    layer: usize,
    first: usize,
    rows: usize,
    x: *mut f32,
    labels: *const f32,
    threads: usize,
) {
    let shared = Shared::new((net, cache, x, labels));
    let jobs = rows.div_ceil(FIT_ROWS);
    share(threads, jobs, net.scratch(FIT_ROWS, cache), |j, scratch| {
        let (net, cache, x, labels) = shared.get();
        let n = FIT_ROWS.min(rows - j * FIT_ROWS);
        let first = first + j * FIT_ROWS;
        let x = x.add(first * net.width);
        if let Some(before) = layer.checked_sub(1) {
            let context = net.context(cache, before, 0);
            net.run_layer(net.layer(before), context, cache.scale, x, n, 1, scratch);
        }
        let labels = labels.add(first * net.label);
        let to = net.context(cache, layer, 0);
        net.store(net.layer(layer), to, x, labels, first, n, scratch);
    });
}
