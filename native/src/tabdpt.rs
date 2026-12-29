//! TabDPT: each row reads the context rows, first itself through a pre-norm attention with a
//! gate per head, then through a gated feed-forward (SwiGLU).
//!
//! Adapted from TabDPT (Apache-2.0) and rewritten in Rust; see THIRD_PARTY_NOTICES.md.

use crate::blas::{Matrix, multiply};
use crate::cpu::FEW_ROWS_THREADS;
use crate::ops::*;
use crate::team::{Crew, Queries, Scratch, Shared, clear_pages, share, share_queries, with_crew};

const NORM_EPS: f32 = 1e-5;
const HEAD_NORM_EPS: f32 = 1e-8;
/// Up to this many query rows, all threads take them through the network together on x86. With
/// 1,000 context rows and 8 threads, 100 rows took half as long as with `share_queries`.
const FEW: usize = 100;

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

/// Threads of the crew for a few query rows, which share every step on x86: a step's weights
/// are megabytes that one thread waits for. Elsewhere only `attend` shares them. Threads beyond
/// the heads find nothing to do in `attend_shared`, and with 8 for the 6 heads of SurvivalPFN
/// and CausalPFN a row took up to a half longer than with 6.
pub fn crew_size(threads: usize, heads: usize) -> usize {
    if cfg!(target_arch = "x86_64") {
        threads.min(FEW_ROWS_THREADS).min(heads)
    } else {
        1
    }
}

/// `share_queries`, but up to `FEW` rows go through the network together on x86, with all
/// threads as their crew.
pub fn share_rows(
    threads: usize,
    passes: usize,
    rows: usize,
    scratch: impl Fn(usize) -> usize,
    job: impl Fn(Queries, Scratch) + Sync,
) {
    if cfg!(not(target_arch = "x86_64")) || threads == 1 || passes > 1 || rows == 0 || rows > FEW {
        return share_queries(threads, passes, rows, scratch, job);
    }
    let all = Queries {
        pass: 0,
        first: 0,
        rows,
        threads,
    };
    share(1, 1, scratch(rows), |_, scratch| job(all, scratch));
}

/// Rows per job of a fit, `most` at most. On Apple silicon, more left threads waiting for a
/// layer's last one.
#[cfg(target_arch = "aarch64")]
pub fn fit_rows(_threads: usize, _passes: usize, _rows: usize, most: usize) -> usize {
    most.min(32)
}
#[cfg(target_arch = "x86_64")]
pub fn fit_rows(threads: usize, passes: usize, rows: usize, most: usize) -> usize {
    crate::team::fit_block(threads, passes, rows, most)
}

/// `linear` in a few jobs, each of which writes some of the outputs.
pub unsafe fn linear_shared(
    x: *const f32,
    weight: *const f32,
    beta: f32,
    out: *mut f32,
    (n, inputs, outputs): (usize, usize, usize),
    crew: &Crew,
    scratch: Scratch,
) {
    if crew.threads == 1 {
        return linear(x, weight, beta, out, n, inputs, outputs);
    }
    let some = outputs.div_ceil(crew.threads).next_multiple_of(64);
    let shared = Shared::new((x, weight, out));
    crew.share(outputs.div_ceil(some), scratch, |j, _| {
        let (x, weight, out) = shared.get();
        let from = j * some;
        let weight = Matrix {
            at: weight.add(from),
            step: outputs,
        };
        let out = Matrix {
            at: out.add(from),
            step: outputs,
        };
        let sizes = (n, inputs, some.min(outputs - from));
        multiply(1.0, dense(x, inputs), weight, beta, out, sizes, 1);
    });
}

/// `attend` with a job for each head.
pub unsafe fn attend_shared(
    q: *const f32,
    context: Context,
    scale: f32,
    gate: *const f32,
    out: *mut f32,
    n: usize,
    crew: &Crew,
    scratch: Scratch,
) {
    let (heads, channels) = (context.sizes.heads, context.sizes.channels);
    let d = heads * channels;
    let shared = Shared::new((q, context, gate, out));
    crew.share(heads, scratch, |head, scratch| {
        let (q, context, gate, out) = shared.get();
        let (q, out) = (q.add(head * channels), out.add(head * channels));
        attend_head(head, q, d, context, scale, gate, out, d, n, scratch);
    });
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
        crew: &Crew,
        mut scratch: Scratch,
    ) {
        let (d, heads, ff) = (self.width, self.heads, self.ff);
        let h = scratch.take(n * d);
        let q = scratch.take(n * d);
        let read = scratch.take(n * d);
        let gate = scratch.take(n * heads);
        layer_norm(x, w.attn_gain, w.attn_bias, NORM_EPS, h, n, d);
        linear_shared(h, w.q_proj, 0.0, q, (n, d, d), crew, scratch);
        linear_shared(q, w.q_gate, 0.0, gate, (n, d, heads), crew, scratch);
        sigmoid(gate, n * heads);
        rms_norm(q, w.q_gain, HEAD_NORM_EPS, 1.0, q, n * heads, d / heads);
        if crew.threads > 1 {
            attend_shared(q, context, scale, gate, h, n, crew, scratch);
        } else {
            attend(q, context, scale, gate, h, d, n, threads, scratch);
        }
        linear_shared(h, w.out_proj, 0.0, read, (n, d, d), crew, scratch);
        add(x, read, n * d);

        layer_norm(x, w.ff_gain, w.ff_bias, NORM_EPS, h, n, d);
        let up = scratch.take(2 * n * ff);
        let gated = scratch.take(n * ff);
        linear_shared(h, w.up, 0.0, up, (n, d, 2 * ff), crew, scratch);
        for r in 0..n {
            let gate = up.add(2 * r * ff);
            silu_times(gate, gate.add(ff), gated.add(r * ff), ff);
        }
        linear_shared(gated, w.down, 1.0, x, (n, ff, d), crew, scratch);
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
    share_rows(threads, cache.passes, rows, scratch, |some, scratch| {
        let (net, cache, x) = shared.get();
        let x = x.add((some.pass * rows + some.first) * net.width);
        let (n, threads) = (some.rows, some.threads);
        // One row that reads few others: on a Xeon 6438M, 8 threads took a third longer than 4
        // with 1,000 rows in the context, and less time from 2,500 on.
        let most = if n == 1 && cache.rows < 2048 {
            4
        } else {
            threads
        };
        with_crew(
            crew_size(threads.min(most), net.heads),
            net.scratch(n, cache),
            |crew| {
                for i in 0..net.depth {
                    let (w, context) = (net.layer(i), net.context(cache, i, some.pass));
                    net.run_layer(w, context, cache.scale, x, n, threads, crew, scratch);
                }
            },
        );
    });
}

/// `fit_rows` for the jobs of `tabdpt_fit_rows`.
#[unsafe(no_mangle)]
pub extern "C" fn tabdpt_fit_block(
    threads: usize,
    passes: usize,
    rows: usize,
    most: usize,
) -> usize {
    fit_rows(threads, passes, rows, most)
}

/// One unit of a fit: brings some context rows to layer `layer`, whose keys and values it
/// stores. x [cache.passes, cache.rows, width] holds all rows' states, and `labels`
/// [cache.passes, cache.rows, label width] their encoded labels for this layer.
///
/// A job has `block` rows of a pass, or its last ones, and this runs `first..first + jobs`
/// of all passes' jobs. Rows read the layer before, so all of them must have reached it.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tabdpt_fit_rows(
    net: &Net,
    cache: &Cache,
    layer: usize,
    block: usize,
    first: usize,
    jobs: usize,
    x: *mut f32,
    labels: *const f32,
    threads: usize,
) {
    if first == 0 {
        let to = net.context(cache, layer, 0);
        let floats = cache.passes * cache.rows * net.width;
        clear_pages(threads, [to.keys, to.values], floats);
    }
    let shared = Shared::new((net, cache, x, labels));
    share(threads, jobs, net.scratch(block, cache), |j, scratch| {
        let (net, cache, x, labels) = shared.get();
        let jobs_per_pass = cache.rows.div_ceil(block);
        let pass = (first + j) / jobs_per_pass;
        let first = (first + j) % jobs_per_pass * block;
        let n = block.min(cache.rows - first);
        let x = x.add((pass * cache.rows + first) * net.width);
        if let Some(before) = layer.checked_sub(1) {
            let context = net.context(cache, before, pass);
            net.run_layer(
                net.layer(before),
                context,
                cache.scale,
                x,
                n,
                1,
                &Crew::ALONE,
                scratch,
            );
        }
        let labels = labels.add((pass * cache.rows + first) * net.label);
        let to = net.context(cache, layer, pass);
        net.store(net.layer(layer), to, x, labels, first, n, scratch);
    });
}
