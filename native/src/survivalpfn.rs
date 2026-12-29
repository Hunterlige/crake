//! SurvivalPFN and CausalPFN, whose layers are the same but for the norms' epsilon: each row
//! reads the context rows through an attention, with a gated feed-forward (SwiGLU) beside it.
//! No layer has a bias, and heads normalise their queries and keys twice.
//!
//! Adapted from SurvivalPFN (Apache-2.0) and CausalPFN (CausalPFN License) and rewritten in
//! Rust; see THIRD_PARTY_NOTICES.md.

use crate::ops::*;
use crate::tabdpt::{attend_shared, crew_size, linear_shared, share_rows};
use crate::team::{Crew, Scratch, Shared, share, with_crew};

/// Rows per job of a fit, as for TabDPT.
const FIT_ROWS: usize = 32;

#[repr(C)]
pub struct Layer {
    attn_gain: *const f32,
    /// [width, 3 * width]: queries, and the feed-forward's inputs and gates.
    q_proj: *const f32,
    q_gain: *const f32,
    /// [width, 2 * width]
    kv_proj: *const f32,
    k_gain: *const f32,
    out_proj: *const f32,
    out_gain: *const f32,
}

#[repr(C)]
pub struct Net {
    layers: *const Layer,
    depth: usize,
    width: usize,
    heads: usize,
    eps: f32,
}

#[repr(C)]
pub struct Cache {
    /// Per layer, [heads, channels, rows].
    keys: *const *mut f32,
    /// Per layer, [heads, rows, channels].
    values: *const *mut f32,
    rows: usize,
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

    unsafe fn context(&self, cache: &Cache, layer: usize) -> Context {
        Context {
            keys: *cache.keys.add(layer),
            values: *cache.values.add(layer),
            sizes: self.sizes(cache),
        }
    }

    fn scratch(&self, n: usize, cache: &Cache) -> usize {
        n * 6 * self.width + attend_scratch(n, self.sizes(cache))
    }

    /// Normalises the heads of rows x [n, width], which start `step` floats apart, twice, and
    /// multiplies them by `scale` in between.
    unsafe fn normalize_heads(
        &self,
        x: *const f32,
        step: usize,
        gain: *const f32,
        scale: f32,
        out: *mut f32,
        n: usize,
    ) {
        let (heads, channels) = (self.heads, self.width / self.heads);
        for r in 0..n {
            let (x, out) = (x.add(r * step), out.add(r * self.width));
            rms_norm(x, gain, self.eps, scale, out, heads, channels);
            rms_norm(out, gain, self.eps, 1.0, out, heads, channels);
        }
    }

    /// Takes rows x [n, width] through a layer.
    unsafe fn run_layer(
        &self,
        w: &Layer,
        context: Context,
        x: *mut f32,
        n: usize,
        threads: usize,
        crew: &Crew,
        mut scratch: Scratch,
    ) {
        let d = self.width;
        let h = scratch.take(n * d);
        let q = scratch.take(n * d);
        let read = scratch.take(n * d);
        let parts = scratch.take(n * 3 * d);
        rms_norm(x, w.attn_gain, self.eps, 1.0, h, n, d);
        linear_shared(h, w.q_proj, 0.0, parts, (n, d, 3 * d), crew, scratch);
        let factor = (context.sizes.rows as f32).log2() / 10.0;
        self.normalize_heads(parts, 3 * d, w.q_gain, factor, q, n);
        let scale = 1.0 / (context.sizes.channels as f32).sqrt();
        let no_gate = std::ptr::null();
        if crew.threads > 1 {
            attend_shared(q, context, scale, no_gate, read, n, crew, scratch);
        } else {
            attend(q, context, scale, no_gate, read, d, n, threads, scratch);
        }
        for r in 0..n {
            let ff = parts.add((3 * r + 1) * d);
            silu_times(ff.add(d), ff, h.add(r * d), d);
        }
        add(read, h, n * d);
        linear_shared(read, w.out_proj, 0.0, h, (n, d, d), crew, scratch);
        rms_norm(h, w.out_gain, self.eps, 1.0, h, n, d);
        add(x, h, n * d);
    }

    /// Stores the keys and values of context rows x [n, width], the first being row `first`.
    unsafe fn store(
        &self,
        w: &Layer,
        to: Context,
        x: *const f32,
        first: usize,
        n: usize,
        mut scratch: Scratch,
    ) {
        let d = self.width;
        let h = scratch.take(n * d);
        let parts = scratch.take(n * 2 * d);
        rms_norm(x, w.attn_gain, self.eps, 1.0, h, n, d);
        linear(h, w.kv_proj, 0.0, parts, n, d, 2 * d);
        self.normalize_heads(parts, 2 * d, w.k_gain, 1.0, h, n);
        store_keys(h, d, to.keys.cast_mut(), first, n, to.sizes);
        let values = parts.add(d);
        store_values(values, 2 * d, to.values.cast_mut(), first, n, to.sizes);
    }
}

/// Takes embedded query rows x [rows, width] through every layer, in place.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn survivalpfn_predict_rows(
    net: &Net,
    cache: &Cache,
    rows: usize,
    x: *mut f32,
    threads: usize,
) {
    let shared = Shared::new((net, cache, x));
    let scratch = |n| net.scratch(n, cache);
    share_rows(threads, 1, rows, scratch, |some, scratch| {
        let (net, cache, x) = shared.get();
        let x = x.add(some.first * net.width);
        let (n, threads) = (some.rows, some.threads);
        with_crew(
            crew_size(threads, net.heads),
            net.scratch(n, cache),
            |crew| {
                for i in 0..net.depth {
                    let context = net.context(cache, i);
                    net.run_layer(net.layer(i), context, x, n, threads, crew, scratch);
                }
            },
        );
    });
}

/// One unit of a fit: brings context rows `first..first + rows` to layer `layer`, whose keys
/// and values it stores. x [cache.rows, width] holds all rows' states.
///
/// Rows read the layer before, so all of them must have reached it.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn survivalpfn_fit_rows(
    net: &Net,
    cache: &Cache,
    layer: usize,
    first: usize,
    rows: usize,
    x: *mut f32,
    threads: usize,
) {
    let shared = Shared::new((net, cache, x));
    let jobs = rows.div_ceil(FIT_ROWS);
    share(threads, jobs, net.scratch(FIT_ROWS, cache), |j, scratch| {
        let (net, cache, x) = shared.get();
        let n = FIT_ROWS.min(rows - j * FIT_ROWS);
        let first = first + j * FIT_ROWS;
        let x = x.add(first * net.width);
        if let Some(before) = layer.checked_sub(1) {
            let context = net.context(cache, before);
            net.run_layer(net.layer(before), context, x, n, 1, &Crew::ALONE, scratch);
        }
        let to = net.context(cache, layer);
        net.store(net.layer(layer), to, x, first, n, scratch);
    });
}
