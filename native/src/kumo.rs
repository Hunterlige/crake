//! Kumo-Tabular. With `sdm::Block`s, C columns and 4 readout tokens per row:
//!
//! 1. Cell j embeds columns (j + {0, 1, 3}) % C: sines and cosines of 32 frequencies of each
//!    value, through a layer for numbers or one for categories. A missing value becomes the
//!    column's mean, and adds the output of `missing`.
//! 2. Several times: a column block, in which each cell reads its column's inducing points,
//!    and a row block, in which a row's tokens read each other, rotated. In the last one only
//!    the readout tokens ask.
//! 3. The normed readout tokens, one after another, are the row: `project`, which only the
//!    medium network has, then blocks that read the context rows, then norm and head.
//!
//! In a fit, every layer's inducing points first read the context's cells of their column.
//!
//! Adapted from structured-data-models (Apache-2.0) and rewritten in Rust; see
//! THIRD_PARTY_NOTICES.md.

use crate::blas::{Matrix, multiply};
use crate::kernels::softmax_row;
use crate::kumo_recipe::Column;
use crate::ops::*;
use crate::sdm::{Block, Rotation};
use crate::team::{Scratch, Shared, share, share_queries};
use std::f32::consts::LOG2_E;

/// Columns that a cell embeds.
const GROUP: usize = 3;
const FREQUENCIES: usize = 32;
const WAVES: usize = 2 * FREQUENCIES;
const READOUTS: usize = 4;

/// Tokens that go through the row embedding together. More no longer fit the L2 cache.
const TOKENS: usize = 512;
/// Rows per job of the blocks that read other rows.
const FIT_ROWS: usize = 32;

#[link(name = "Accelerate", kind = "framework")]
unsafe extern "C" {
    fn vvsincosf(sines: *mut f32, cosines: *mut f32, x: *const f32, n: *const i32);
}

/// Weights are [inputs, outputs]. Pairs are for numbers and for categories.
#[repr(C)]
pub struct Net {
    /// [GROUP, FREQUENCIES] each
    frequencies: [*const f32; 2],
    /// [WAVES, width] each
    embed: [*const f32; 2],
    embed_bias: [*const f32; 2],
    /// [GROUP, width]
    missing: *const f32,
    /// [READOUTS, width]
    readouts: *const f32,
    /// Per layer, [points, width]
    points_at: *const *const f32,
    gain: *const f32,
    /// Null where the readout tokens are as wide as a row.
    project: *const f32,
    project_bias: *const f32,
    head_gain: *const f32,
    head_up: *const f32,
    head_up_bias: *const f32,
    head_down: *const f32,
    head_down_bias: *const f32,
    layers: usize,
    row_layers: usize,
    points: usize,
    width: usize,
    row_width: usize,
    outputs: usize,
}

/// A context: what queries read, and the blocks with their queries scaled for its size. A
/// pass is an estimator, or with many classes one of its codes.
#[repr(C)]
pub struct Cache {
    /// Per layer: the inducing points' block, the cells' and the tokens'.
    inducing: *const Block,
    column: *const Block,
    token: *const Block,
    /// Per layer that reads the context rows.
    row: *const Block,
    /// [READOUTS + columns, channels / 2]
    cos: *const f32,
    sin: *const f32,
    /// [passes, columns]
    categorical: *const bool,
    means: *const f32,
    /// Per layer, [passes, columns, heads, channels, points] and [.., points, channels].
    column_keys: *const *mut f32,
    column_values: *const *mut f32,
    /// Per layer, [passes, stored heads, channels, rows] and [.., rows, channels].
    keys: *const *mut f32,
    values: *const *mut f32,
    passes: usize,
    columns: usize,
    rows: usize,
    stored_heads: usize,
}

/// A fit's working memory, for one pass.
#[repr(C)]
pub struct Fit {
    /// The prepared context [rows, columns].
    x: *const f32,
    /// [rows, width] and [rows, row width]
    cell_labels: *const f32,
    row_labels: *const f32,
    /// [rows, READOUTS + columns, width]
    tokens: *mut f32,
    /// [columns, heads, channels, rows] and [columns, heads, rows, channels]
    cell_keys: *mut f32,
    cell_values: *mut f32,
    /// What the points read, [columns, points, width].
    read: *mut f32,
    /// [rows, row width]
    x_rows: *mut f32,
    /// Per layer, for all heads: context rows read more of them than queries do.
    keys: *const *mut f32,
    values: *const *mut f32,
}

impl Cache {
    fn tokens(&self) -> usize {
        READOUTS + self.columns
    }

    /// Rows that go through the row embedding together.
    fn embed_rows(&self) -> usize {
        (TOKENS / self.tokens()).clamp(1, MAX_ROWS)
    }

    fn rotation(&self, tokens: usize) -> Option<Rotation> {
        Some(Rotation {
            cos: self.cos,
            sin: self.sin,
            tokens,
        })
    }
}

impl Net {
    fn embed_scratch(&self, n: usize, columns: usize) -> usize {
        n * columns * WAVES + columns * (3 * GROUP * FREQUENCIES + self.width)
    }

    /// Cells [n, READOUTS + columns, width] of prepared rows x [n, columns], the readout
    /// tokens first.
    unsafe fn embed(
        &self,
        cache: &Cache,
        pass: usize,
        x: *const f32,
        tokens: *mut f32,
        n: usize,
        mut scratch: Scratch,
    ) {
        let (d, columns) = (self.width, cache.columns);
        let categorical = cache.categorical.add(pass * columns);
        let means = cache.means.add(pass * columns);
        let source = |column: usize, g: usize| (column + (1 << g) - 1) % columns;
        let waves = scratch.take(n * columns * WAVES);
        let angles = scratch.take(columns * GROUP * FREQUENCIES);
        let sines = scratch.take(columns * GROUP * FREQUENCIES);
        let cosines = scratch.take(columns * GROUP * FREQUENCIES);
        let bias = scratch.take(columns * d);
        bias.write_bytes(0, columns * d);
        let mut any = [false; 2];
        for column in 0..columns {
            for g in 0..GROUP {
                let kind = *categorical.add(source(column, g)) as usize;
                any[kind] = true;
                add(bias.add(column * d), self.embed_bias[kind], d);
            }
        }
        for r in 0..n {
            let row = tokens.add(r * (READOUTS + columns) * d);
            std::ptr::copy_nonoverlapping(self.readouts, row, READOUTS * d);
            std::ptr::copy_nonoverlapping(bias, row.add(READOUTS * d), columns * d);
        }
        for kind in 0..2 {
            if !any[kind] {
                continue;
            }
            waves.write_bytes(0, n * columns * WAVES);
            for r in 0..n {
                let x = x.add(r * columns);
                for column in 0..columns {
                    for g in 0..GROUP {
                        let from = source(column, g);
                        let mut v = *x.add(from);
                        if v.is_nan() {
                            v = *means.add(from);
                        }
                        let f = self.frequencies[kind].add(g * FREQUENCIES);
                        let to = angles.add((column * GROUP + g) * FREQUENCIES);
                        for i in 0..FREQUENCIES {
                            *to.add(i) = v * *f.add(i);
                        }
                    }
                }
                let count = (columns * GROUP * FREQUENCIES) as i32;
                vvsincosf(sines, cosines, angles, &count);
                for column in 0..columns {
                    // All three values go through the same layer, so their waves add up.
                    let to = waves.add((r * columns + column) * WAVES);
                    for g in 0..GROUP {
                        if *categorical.add(source(column, g)) as usize == kind {
                            let from = (column * GROUP + g) * FREQUENCIES;
                            add(to, sines.add(from), FREQUENCIES);
                            add(to.add(FREQUENCIES), cosines.add(from), FREQUENCIES);
                        }
                    }
                }
            }
            for r in 0..n {
                let to = tokens.add((r * (READOUTS + columns) + READOUTS) * d);
                let waves = waves.add(r * columns * WAVES);
                linear(waves, self.embed[kind], 1.0, to, columns, WAVES, d);
            }
        }
        for r in 0..n {
            for column in 0..columns {
                for g in 0..GROUP {
                    if (*x.add(r * columns + source(column, g))).is_nan() {
                        let to = tokens.add((r * (READOUTS + columns) + READOUTS + column) * d);
                        add(to, self.missing.add(g * d), d);
                    }
                }
            }
        }
    }

    /// Floats that `run_layer` takes for `n` rows.
    unsafe fn layer_scratch(&self, cache: &Cache, n: usize) -> usize {
        let (all, d) = (n * cache.tokens(), self.width);
        let own = 5 * all * d + cache.tokens() * cache.tokens();
        own + (*cache.column).scratch(all, self.points)
            + (*cache.token).scratch(all, cache.tokens())
    }

    /// Takes tokens [n, READOUTS + columns, width] through a column and a row block, in place.
    /// The last layer leaves only the readout tokens, [n, READOUTS, width].
    unsafe fn run_layer(
        &self,
        cache: &Cache,
        pass: usize,
        layer: usize,
        x: *mut f32,
        n: usize,
        mut scratch: Scratch,
    ) {
        let (d, columns, tokens) = (self.width, cache.columns, cache.tokens());
        let block = &*cache.column.add(layer);
        let sizes = block.sizes(self.points);
        let (cells, q, read) = (
            scratch.take(n * columns * d),
            scratch.take(n * tokens * d),
            scratch.take(n * tokens * d),
        );
        for r in 0..n {
            let from = x.add((r * tokens + READOUTS) * d);
            std::ptr::copy_nonoverlapping(from, cells.add(r * columns * d), columns * d);
        }
        block.queries(cells, n * columns, None, q, scratch);
        let scale = 1.0 / (sizes.channels as f32).sqrt();
        for column in 0..columns {
            let from = (pass * columns + column) * self.points * d;
            let context = Context {
                keys: (*cache.column_keys.add(layer)).add(from),
                values: (*cache.column_values.add(layer)).add(from),
                sizes,
            };
            let (q, read) = (q.add(column * d), read.add(column * d));
            let none = std::ptr::null();
            attend(q, context, scale, none, read, columns * d, n, 1, scratch);
        }
        block.finish(cells, read, n * columns, scratch);
        for r in 0..n {
            let to = x.add((r * tokens + READOUTS) * d);
            std::ptr::copy_nonoverlapping(cells.add(r * columns * d), to, columns * d);
        }

        let block = &*cache.token.add(layer);
        let all = n * tokens;
        let sizes = block.sizes(all);
        let context = Context {
            keys: scratch.take(all * d),
            values: scratch.take(all * d),
            sizes,
        };
        block.store(x, 0, all, cache.rotation(tokens), context, scratch);
        let mut asking = tokens;
        if layer + 1 == self.layers {
            asking = READOUTS;
            for r in 1..n {
                std::ptr::copy(x.add(r * tokens * d), x.add(r * READOUTS * d), READOUTS * d);
            }
        }
        block.queries(x, n * asking, cache.rotation(asking), q, scratch);
        read_own_row(q, context, read, n, asking, tokens, scratch);
        block.finish(x, read, n * asking, scratch);
    }

    /// The input [n, row width] of the blocks that read rows, from the last readout tokens.
    /// `out` may not be `x`.
    unsafe fn join_readouts(&self, x: *const f32, out: *mut f32, n: usize, mut scratch: Scratch) {
        let joined = READOUTS * self.width;
        let normed = if self.project.is_null() {
            out
        } else {
            scratch.take(n * joined)
        };
        rms_norm(
            x,
            self.gain,
            f32::EPSILON,
            1.0,
            normed,
            n * READOUTS,
            self.width,
        );
        if !self.project.is_null() {
            for r in 0..n {
                let to = out.add(r * self.row_width);
                std::ptr::copy_nonoverlapping(self.project_bias, to, self.row_width);
            }
            linear(normed, self.project, 1.0, out, n, joined, self.row_width);
        }
    }

    unsafe fn head(&self, x: *const f32, out: *mut f32, n: usize, mut scratch: Scratch) {
        let d = self.row_width;
        let (h, up) = (scratch.take(n * d), scratch.take(2 * n * d));
        rms_norm(x, self.head_gain, f32::EPSILON, 1.0, h, n, d);
        for r in 0..n {
            std::ptr::copy_nonoverlapping(self.head_up_bias, up.add(2 * r * d), 2 * d);
            let to = out.add(r * self.outputs);
            std::ptr::copy_nonoverlapping(self.head_down_bias, to, self.outputs);
        }
        linear(h, self.head_up, 1.0, up, n, d, 2 * d);
        gelu(up, 2 * n * d);
        linear(up, self.head_down, 1.0, out, n, 2 * d, self.outputs);
    }
}

/// Attention within each of `n` rows, whose first `asking` of `tokens` tokens ask: q and out
/// [n, asking, width]. `context` holds the tokens of all rows, one row after another.
unsafe fn read_own_row(
    q: *const f32,
    context: Context,
    out: *mut f32,
    n: usize,
    asking: usize,
    tokens: usize,
    mut scratch: Scratch,
) {
    let c = context.sizes;
    let (all, d) = (c.rows, c.heads * c.channels);
    let scale = LOG2_E / (c.channels as f32).sqrt();
    let scores = scratch.take(asking * tokens);
    for r in 0..n {
        for head in 0..c.heads {
            let at = r * asking * d + head * c.channels;
            let q = Matrix {
                at: q.add(at),
                step: d,
            };
            let out = Matrix {
                at: out.add(at),
                step: d,
            };
            let keys = Matrix {
                at: context.keys.add(head * c.channels * all + r * tokens),
                step: all,
            };
            let values = context.values.add((head * all + r * tokens) * c.channels);
            let to = dense(scores, tokens);
            multiply(scale, q, keys, 0.0, to, (asking, c.channels, tokens), 1);
            for i in 0..asking {
                let row = scores.add(i * tokens);
                let share = 1.0 / softmax_row(row, tokens);
                for j in 0..tokens {
                    *row.add(j) *= share;
                }
            }
            let (scores, values) = (
                dense(scores.cast_const(), tokens),
                dense(values, c.channels),
            );
            multiply(
                1.0,
                scores,
                values,
                0.0,
                out,
                (asking, tokens, c.channels),
                1,
            );
        }
    }
}

/// Answers query rows x [rows, features], numbers and category codes with NaN where there is
/// none: out [cache.passes, rows, outputs]. Passes that follow each other share an
/// estimator's `recipe` [estimators, cache.columns].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kumo_predict_rows(
    net: &Net,
    cache: &Cache,
    recipe: *const Column,
    estimators: usize,
    rows: usize,
    features: usize,
    x: *const f64,
    out: *mut f32,
    threads: usize,
) {
    let shared = Shared::new((net, cache, recipe, x, out));
    let some = cache.embed_rows();
    let scratch = |n: usize| {
        let (few, tokens) = (some.min(n), some.min(n) * cache.tokens() * net.width);
        let embedding = net
            .embed_scratch(few, cache.columns)
            .max(net.layer_scratch(cache, few))
            .max(few * READOUTS * net.width);
        let reading = (*cache.row).scratch(n, cache.rows) + 3 * n * net.row_width;
        n * (cache.columns + net.row_width) + (tokens + embedding).max(reading)
    };
    share_queries(
        threads,
        cache.passes,
        rows,
        scratch,
        |some_rows, mut scratch| {
            let (net, cache, recipe, x, out) = shared.get();
            let (n, pass, columns) = (some_rows.rows, some_rows.pass, cache.columns);
            let recipe = recipe.add(pass * estimators / cache.passes * columns);
            let recipe = std::slice::from_raw_parts(recipe, columns);
            let prepared = scratch.take(n * columns);
            for r in 0..n {
                let x = x.add((some_rows.first + r) * features);
                for (i, column) in recipe.iter().enumerate() {
                    *prepared.add(r * columns + i) = column.prepare(x);
                }
            }
            let h = scratch.take(n * net.row_width);
            for first in (0..n).step_by(some) {
                let mut scratch = scratch;
                let few = some.min(n - first);
                let tokens = scratch.take(few * cache.tokens() * net.width);
                let x = prepared.add(first * columns);
                net.embed(cache, pass, x, tokens, few, scratch);
                for layer in 0..net.layers {
                    net.run_layer(cache, pass, layer, tokens, few, scratch);
                }
                net.join_readouts(tokens, h.add(first * net.row_width), few, scratch);
            }
            for layer in 0..net.row_layers {
                let block = &*cache.row.add(layer);
                let mut sizes = block.sizes(cache.rows);
                sizes.stored_heads = cache.stored_heads;
                let from = pass * cache.rows * sizes.stored_heads * sizes.channels;
                let context = Context {
                    keys: (*cache.keys.add(layer)).add(from),
                    values: (*cache.values.add(layer)).add(from),
                    sizes,
                };
                block.run(h, n, context, some_rows.threads, scratch);
            }
            let to = out.add((pass * rows + some_rows.first) * net.outputs);
            net.head(h, to, n, scratch);
        },
    );
}

/// Brings the context rows `first..first + rows` to column layer `layer`, and stores the keys
/// and values of their cells for its inducing points. After the last layer it stores the
/// rows' input of the blocks that read rows. The cache has one pass.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kumo_fit_cells(
    net: &Net,
    cache: &Cache,
    fit: &Fit,
    layer: usize,
    first: usize,
    rows: usize,
    threads: usize,
) {
    let some = cache.embed_rows().min(FIT_ROWS);
    let shared = Shared::new((net, cache, fit));
    let storing = (*cache.inducing).scratch(some, 0) + some * net.width;
    let scratch = net
        .embed_scratch(some, cache.columns)
        .max(net.layer_scratch(cache, some))
        .max(some * READOUTS * net.width)
        .max(storing);
    share(threads, rows.div_ceil(some), scratch, |j, mut scratch| {
        let (net, cache, fit) = shared.get();
        let (d, columns, tokens) = (net.width, cache.columns, cache.tokens());
        let n = some.min(rows - j * some);
        let first = first + j * some;
        let x = fit.tokens.add(first * tokens * d);
        if let Some(before) = layer.checked_sub(1) {
            net.run_layer(cache, 0, before, x, n, scratch);
        } else {
            net.embed(cache, 0, fit.x.add(first * columns), x, n, scratch);
            for r in 0..n {
                let label = fit.cell_labels.add((first + r) * d);
                for column in 0..columns {
                    add(x.add((r * tokens + READOUTS + column) * d), label, d);
                }
            }
        }
        if layer == net.layers {
            let out = fit.x_rows.add(first * net.row_width);
            net.join_readouts(x, out, n, scratch);
            add(
                out,
                fit.row_labels.add(first * net.row_width),
                n * net.row_width,
            );
            return;
        }
        let block = &*cache.inducing.add(layer);
        let cells = scratch.take(n * d);
        for column in 0..columns {
            for r in 0..n {
                let from = x.add((r * tokens + READOUTS + column) * d);
                std::ptr::copy_nonoverlapping(from, cells.add(r * d), d);
            }
            let to = Context {
                keys: fit.cell_keys.add(column * cache.rows * d),
                values: fit.cell_values.add(column * cache.rows * d),
                sizes: block.sizes(cache.rows),
            };
            block.store(cells, first, n, None, to, scratch);
        }
    });
}

/// How many jobs `kumo_fit_points` has.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kumo_fit_points_jobs(net: &Net, cache: &Cache) -> usize {
    cache.columns * (*cache.inducing).heads * net.points.div_ceil(MAX_ROWS)
}

/// The inducing points of layer `layer` read their columns' cells, which all rows must have
/// stored. Each of the jobs `first..first + jobs` is a column, a head and some points.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kumo_fit_points(
    net: &Net,
    cache: &Cache,
    fit: &Fit,
    layer: usize,
    first: usize,
    jobs: usize,
    threads: usize,
) {
    let block = &*cache.inducing.add(layer);
    let (d, points, heads) = (net.width, net.points, block.heads);
    // Every column's points ask the same.
    let mut asked = vec![0.0; points * d];
    let q = Shared::new(asked.as_mut_ptr());
    let asking = Shared::new((block, *net.points_at.add(layer), q.get()));
    share(1, 1, block.scratch(points, 0), |_, scratch| {
        let (block, at, q) = asking.get();
        block.queries(at, points, None, q, scratch);
    });
    let sizes = Sizes {
        heads: 1,
        stored_heads: 1,
        ..block.sizes(cache.rows)
    };
    let scale = 1.0 / (sizes.channels as f32).sqrt();
    let parts = points.div_ceil(MAX_ROWS);
    let shared = Shared::new(fit);
    let scratch = attend_scratch(MAX_ROWS.min(points), sizes);
    share(threads, jobs, scratch, |j, scratch| {
        let (fit, j) = (shared.get(), first + j);
        let (part, j) = (j % parts, j / parts);
        let (head, column) = (j % heads, j / heads);
        let stored = (column * d + head * sizes.channels) * sizes.rows;
        let context = Context {
            keys: fit.cell_keys.add(stored),
            values: fit.cell_values.add(stored),
            sizes,
        };
        let at = part * MAX_ROWS * d + head * sizes.channels;
        let out = fit.read.add(column * points * d + at);
        let n = MAX_ROWS.min(points - part * MAX_ROWS);
        let none = std::ptr::null();
        attend(q.get().add(at), context, scale, none, out, d, n, 1, scratch);
    });
}

/// Completes the inducing points of layer `layer`, once all of them have read their columns,
/// and stores the keys and values that the cells read.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kumo_fit_columns(
    net: &Net,
    cache: &Cache,
    fit: &Fit,
    layer: usize,
    threads: usize,
) {
    let (inducing, reading) = (&*cache.inducing.add(layer), &*cache.column.add(layer));
    let (d, points) = (net.width, net.points);
    let shared = Shared::new((*net.points_at.add(layer), inducing, reading, cache, fit));
    let scratch = points * d
        + inducing
            .scratch(points, 0)
            .max(reading.scratch(points, points));
    share(threads, cache.columns, scratch, |column, mut scratch| {
        let (points_at, inducing, reading, cache, fit) = shared.get();
        let from = column * points * d;
        let x = scratch.take(points * d);
        std::ptr::copy_nonoverlapping(points_at, x, points * d);
        inducing.finish(x, fit.read.add(from), points, scratch);
        let to = Context {
            keys: (*cache.column_keys.add(layer)).add(from),
            values: (*cache.column_values.add(layer)).add(from),
            sizes: reading.sizes(points),
        };
        reading.store(x, 0, points, None, to, scratch);
    });
}

/// Brings the context rows `first..first + rows` to layer `layer` of those that read rows, and
/// stores their keys and values. All rows must have reached the layer before.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kumo_fit_rows(
    net: &Net,
    cache: &Cache,
    fit: &Fit,
    layer: usize,
    first: usize,
    rows: usize,
    threads: usize,
) {
    let shared = Shared::new((net, cache, fit));
    let scratch = (*cache.row).scratch(FIT_ROWS, cache.rows) + 2 * FIT_ROWS * net.row_width;
    share(threads, rows.div_ceil(FIT_ROWS), scratch, |j, scratch| {
        let (net, cache, fit) = shared.get();
        let n = FIT_ROWS.min(rows - j * FIT_ROWS);
        let first = first + j * FIT_ROWS;
        let x = fit.x_rows.add(first * net.row_width);
        let context = |layer: usize| Context {
            keys: *fit.keys.add(layer),
            values: *fit.values.add(layer),
            sizes: (*cache.row.add(layer)).sizes(cache.rows),
        };
        if let Some(before) = layer.checked_sub(1) {
            (*cache.row.add(before)).run(x, n, context(before), 1, scratch);
        }
        (*cache.row.add(layer)).store(x, first, n, None, context(layer), scratch);
    });
}
