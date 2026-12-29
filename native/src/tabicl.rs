//! TabICLv2, from the recipe's numbers to the logits or quantiles.
//!
//! Adapted from structured-data-models (Apache-2.0) and TabICL (BSD-3-Clause), and rewritten
//! in Rust; see THIRD_PARTY_NOTICES.md.
//!
//! With `sdm::Block`s, C columns and 4 readout tokens of width 128:
//!
//! 1. Cell j embeds columns (j + {1, 2, 4}) % C through one layer with 3 inputs.
//! 2. Three column blocks, in which each cell reads its column's 128 inducing points. Then the
//!    readout tokens join, for three row blocks, in which a row's tokens read each other,
//!    rotated. In the last one only the readout tokens ask.
//! 3. The normed readout tokens, one after another, are the row, for blocks that read the
//!    context rows, then norm and head.
//!
//! With more than 10 classes the last blocks run once per node of a tree of classes, each
//! with its own context rows, and so with a `Cache` of its own. The cells go through the
//! column blocks once per digit of the classes, and the row blocks take their average.
//!
//! A pass is an estimator: it has columns in an order of its own, and keys of its own. For the
//! column blocks it is an estimator's digit.

use crate::blas::Matrix;
#[cfg(target_arch = "x86_64")]
use crate::blas::multiply;
use crate::kernels::softmax_row;
use crate::ops::*;
use crate::sdm::{Block, Rotation};
use crate::team::{Crew, Scratch, Shared, clear_pages, share, with_crew};
#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;
use std::f32::consts::LOG2_E;
use std::ptr::{copy_nonoverlapping, null};

const NORM_EPS: f32 = 1e-5;
/// Columns that a cell embeds, by their distance.
const GROUP: [usize; 3] = [1, 2, 4];
/// Rows of several passes that go through the layers together at most. With more, passes that
/// go one by one are faster.
const ROWS_TOGETHER: usize = 512;
/// A cell takes as long as attention to so many context rows, for up to 16 query rows and in
/// all layers. Measured with 14 to 100 columns and 1,000 to 4,000 context rows.
const CELL_ROWS: usize = 14;
/// Up to this many context rows, two blocks of one pass are as fast as one or faster.
const SHORT_CONTEXT: usize = 4000;
/// Tokens that go through the column and row blocks at once: about 1 MB for each of the
/// steps' buffers.
const TOKENS: usize = 2048;
/// Up to this many rows of cells read their points with `attend_short`.
const FEW: usize = 8;
/// Rows of up to this many tokens read each other with `attend_short`.
const SHORT: usize = 64;

/// Weights are [inputs, outputs].
#[repr(C)]
pub struct Net {
    embed: *const f32,
    embed_bias: *const f32,
    /// [column layers, points, width]
    points: *const f32,
    /// Per column layer: the block of its cells, which read the points.
    output: *const Block,
    /// As many as there are column layers.
    row: *const Block,
    readout: *const f32,
    readout_gain: *const f32,
    readout_bias: *const f32,
    final_gain: *const f32,
    final_bias: *const f32,
    up: *const f32,
    up_bias: *const f32,
    down: *const f32,
    down_bias: *const f32,
    column_layers: usize,
    layers: usize,
    inducing: usize,
    readouts: usize,
    outputs: usize,
}

/// What a context keeps. That of a node of a tree has only what the last blocks read, and
/// the one of the tree's cells has nothing for those.
#[repr(C)]
pub struct Cache {
    /// The blocks that read the context rows, scaled for their number.
    blocks: *const Block,
    /// [column layers, passes, columns, heads, channels, points]
    point_keys: *mut f32,
    /// [column layers, passes, columns, heads, points, channels]
    point_values: *mut f32,
    /// [layers, passes, heads, channels, rows]
    keys: *mut f32,
    /// [layers, passes, heads, rows, channels]
    values: *mut f32,
    /// The rotation of a row's tokens, [tokens, channels / 2] each.
    cos: *const f32,
    sin: *const f32,
    passes: usize,
    columns: usize,
    rows: usize,
}

/// What a fit needs beside what it leaves behind. `passes` of the context's estimators, from
/// `first_pass` on, go through the layers together.
#[repr(C)]
pub struct Fit {
    /// Per column layer: the block of the points, which read the context rows.
    points: *const Block,
    /// [passes, rows, columns]
    x: *const f32,
    /// [passes, rows]: a class, or a number.
    y: *const f32,
    cell_labels: Labels,
    row_labels: Labels,
    /// [passes, rows, columns, width]
    cells: *mut f32,
    /// [passes / digits, rows, readouts * width]
    states: *mut f32,
    first_pass: usize,
    passes: usize,
    /// Passes that make one row together, whose cells are averaged.
    digits: usize,
    /// Rows per job, while they are cells and after.
    cell_rows: usize,
    rows: usize,
}

/// Classes have a vector each, and numbers are multiplied by one, plus a bias.
#[repr(C)]
pub struct Labels {
    vectors: *const f32,
    bias: *const f32,
}

impl Labels {
    unsafe fn add_to(&self, x: *mut f32, y: f32, width: usize) {
        if self.bias.is_null() {
            add(x, self.vectors.add(y as usize * width), width);
        } else {
            for i in 0..width {
                *x.add(i) += y * *self.vectors.add(i) + *self.bias.add(i);
            }
        }
    }
}

impl Cache {
    unsafe fn block(&self, layer: usize) -> &Block {
        &*self.blocks.add(layer)
    }

    unsafe fn context(&self, layer: usize, pass: usize) -> Context {
        let block = self.block(layer);
        let from = (layer * self.passes + pass) * self.rows * block.width;
        Context {
            keys: self.keys.add(from),
            values: self.values.add(from),
            sizes: block.sizes(self.rows),
        }
    }

    unsafe fn points(&self, net: &Net, layer: usize, pass: usize, column: usize) -> Context {
        let block = &*net.output.add(layer);
        let from = ((layer * self.passes + pass) * self.columns + column) * net.inducing;
        Context {
            keys: self.point_keys.add(from * block.width),
            values: self.point_values.add(from * block.width),
            sizes: block.sizes(net.inducing),
        }
    }
}

impl Net {
    unsafe fn width(&self) -> usize {
        (*self.output).width
    }

    unsafe fn scale(&self) -> f32 {
        1.0 / ((self.width() / (*self.output).heads) as f32).sqrt()
    }

    /// One row's cells [columns, width].
    unsafe fn embed(&self, x: *const f32, columns: usize, out: *mut f32) {
        let d = self.width();
        for j in 0..columns {
            let [a, b, c] = GROUP.map(|step| *x.add((j + step) % columns));
            let (wa, wb, wc) = (self.embed, self.embed.add(d), self.embed.add(2 * d));
            let out = out.add(j * d);
            for i in 0..d {
                let cell = a * *wa.add(i) + b * *wb.add(i) + c * *wc.add(i);
                *out.add(i) = cell + *self.embed_bias.add(i);
            }
        }
    }

    unsafe fn column_scratch(&self, n: usize, columns: usize) -> usize {
        let (block, d) = (&*self.output, self.width());
        2 * n * columns * d
            + block.scratch(n * columns, 0)
            + attend_scratch(n, block.sizes(self.inducing))
    }

    /// Takes cells [passes, rows, columns, width] through a column block, in place.
    unsafe fn read_points(
        &self,
        cache: &Cache,
        layer: usize,
        passes: &[usize],
        rows: usize,
        cells: *mut f32,
        mut scratch: Scratch,
    ) {
        let (block, d, columns) = (&*self.output.add(layer), self.width(), cache.columns);
        let n = passes.len() * rows * columns;
        let (q, read) = (scratch.take(n * d), scratch.take(n * d));
        block.queries(cells, n, None, q, scratch);
        for (p, &pass) in passes.iter().enumerate() {
            for column in 0..columns {
                let at = (p * rows * columns + column) * d;
                attend_points(
                    q.add(at),
                    cache.points(self, layer, pass, column),
                    self.scale(),
                    read.add(at),
                    columns * d,
                    rows,
                    scratch,
                );
            }
        }
        block.finish(cells, read, n, scratch);
    }

    unsafe fn row_scratch(&self, n: usize, columns: usize) -> usize {
        let (block, d, tokens) = (&*self.row, self.width(), self.readouts + columns);
        n * (3 * tokens + 2 * tokens.next_multiple_of(4)) * d
            + block.scratch(n * tokens, 0)
            + attend_scratch(tokens.min(MAX_ROWS), block.sizes(tokens))
                .max(tokens * tokens.next_multiple_of(4))
    }

    /// Makes cells [rows, columns, width] rows [rows, readouts * width].
    unsafe fn read_rows(
        &self,
        cache: &Cache,
        cells: *const f32,
        rows: usize,
        out: *mut f32,
        mut scratch: Scratch,
    ) {
        let (d, columns, readouts) = (self.width(), cache.columns, self.readouts);
        let tokens = readouts + columns;
        let x = scratch.take(rows * tokens * d);
        for r in 0..rows {
            let to = x.add(r * tokens * d);
            copy_nonoverlapping(self.readout, to, readouts * d);
            let cells = cells.add(r * columns * d);
            copy_nonoverlapping(cells, to.add(readouts * d), columns * d);
        }
        for layer in 0..self.column_layers {
            let asking = if layer + 1 == self.column_layers {
                readouts
            } else {
                tokens
            };
            self.read_tokens(&*self.row.add(layer), cache, x, rows, asking, scratch);
        }
        let (gain, bias) = (self.readout_gain, self.readout_bias);
        layer_norm(x, gain, bias, NORM_EPS, out, rows * readouts, d);
    }

    /// Takes x [rows, tokens, width] through a row block, in place. Of each row the first
    /// `asking` tokens go on, one after another.
    unsafe fn read_tokens(
        &self,
        block: &Block,
        cache: &Cache,
        x: *mut f32,
        rows: usize,
        asking: usize,
        mut scratch: Scratch,
    ) {
        let d = block.width;
        let tokens = self.readouts + cache.columns;
        let turn = |tokens| {
            Some(Rotation {
                cos: cache.cos,
                sin: cache.sin,
                tokens,
            })
        };
        let n = rows * asking;
        let (q, read) = (scratch.take(n * d), scratch.take(n * d));
        let padded = tokens.next_multiple_of(4);
        let keys = scratch.take(rows * padded * d);
        let values = scratch.take(rows * padded * d);
        // Short rows share one set of products. Long ones have keys of their own, as
        // `attend` reads them.
        let shared = tokens <= SHORT;
        let context = |r: usize| {
            let from = if shared { 0 } else { r * tokens * d };
            Context {
                keys: keys.add(from),
                values: values.add(from),
                sizes: block.sizes(if shared { rows * tokens } else { tokens }),
            }
        };
        if shared {
            block.store(x, 0, rows * tokens, turn(tokens), context(0), scratch);
        } else {
            for r in 0..rows {
                let x = x.add(r * tokens * d);
                block.store(x, 0, tokens, turn(tokens), context(r), scratch);
            }
        }
        if asking < tokens {
            for r in 1..rows {
                std::ptr::copy(x.add(r * tokens * d), x.add(r * asking * d), asking * d);
            }
        }
        block.queries(x, n, turn(asking), q, scratch);
        let scale = self.scale();
        for r in 0..rows {
            let (q, read) = (q.add(r * asking * d), read.add(r * asking * d));
            if !shared {
                for first in (0..asking).step_by(MAX_ROWS) {
                    let (q, read) = (q.add(first * d), read.add(first * d));
                    let n = MAX_ROWS.min(asking - first);
                    attend(q, context(r), scale, null(), read, d, n, 1, scratch);
                }
                continue;
            }
            let Context {
                keys,
                values,
                sizes,
            } = context(0);
            let c = sizes.channels;
            for head in 0..sizes.heads {
                attend_short(
                    dense(q.add(head * c), d),
                    Matrix {
                        at: keys.add(head * c * sizes.rows + r * tokens),
                        step: sizes.rows,
                    },
                    values.add((head * sizes.rows + r * tokens) * c),
                    scale,
                    dense(read.add(head * c), d),
                    (asking, tokens, c),
                    scratch,
                );
            }
        }
        block.finish(x, read, n, scratch);
    }

    /// Rows of cells that go through the column and row blocks at once.
    fn rows_at_once(&self, columns: usize) -> usize {
        (TOKENS / (self.readouts + columns)).clamp(1, MAX_ROWS)
    }

    unsafe fn predict_scratch(&self, cache: &Cache, passes: usize, rows: usize) -> usize {
        let (d, block) = (self.width(), cache.block(0));
        let (n, w) = (passes * rows, block.width);
        // A team with fewer passes takes more rows of each at once.
        let few = n.min(self.rows_at_once(cache.columns).max(passes));
        let cells = few * cache.columns * d
            + (self.column_scratch(few, cache.columns)).max(self.row_scratch(few, cache.columns));
        n * w + cells.max(self.context_scratch(cache, passes, rows))
    }

    unsafe fn context_scratch(&self, cache: &Cache, passes: usize, rows: usize) -> usize {
        let block = cache.block(0);
        let (n, w) = (passes * rows, block.width);
        let layers =
            2 * n * w + block.scratch(n, 0) + attend_scratch(rows, block.sizes(cache.rows));
        layers.max(3 * n * w)
    }

    /// Predicts rows x [rows, columns] of each pass, `x(pass)` and `out(pass)` being where
    /// those of a pass are.
    unsafe fn predict(
        &self,
        cache: &Cache,
        passes: &[usize],
        rows: usize,
        x: impl Fn(usize) -> *const f32,
        out: impl Fn(usize) -> *mut f32,
        threads: usize,
        mut scratch: Scratch,
    ) {
        let (d, w, columns) = (self.width(), cache.block(0).width, cache.columns);
        let states = scratch.take(passes.len() * rows * w);
        let few = (self.rows_at_once(columns) / passes.len()).max(1);
        for first in (0..rows).step_by(few) {
            let few = few.min(rows - first);
            let mut scratch = scratch;
            let cells = scratch.take(passes.len() * few * columns * d);
            for (p, &pass) in passes.iter().enumerate() {
                for r in 0..few {
                    let to = cells.add((p * few + r) * columns * d);
                    self.embed(x(pass).add((first + r) * columns), columns, to);
                }
            }
            for layer in 0..self.column_layers {
                self.read_points(cache, layer, passes, few, cells, scratch);
            }
            // Passes do not differ from here to the end of the row blocks, but their rows are
            // not next to each other in `states`.
            if first == 0 && few == rows {
                self.read_rows(cache, cells, passes.len() * rows, states, scratch);
            } else {
                for p in 0..passes.len() {
                    let cells = cells.add(p * few * columns * d);
                    let to = states.add((p * rows + first) * w);
                    self.read_rows(cache, cells, few, to, scratch);
                }
            }
        }
        self.read_context(cache, passes, rows, states, out, threads, scratch);
    }

    /// Takes states [passes, rows, width] through the last blocks, in place, and to the
    /// outputs.
    unsafe fn read_context(
        &self,
        cache: &Cache,
        passes: &[usize],
        rows: usize,
        states: *mut f32,
        out: impl Fn(usize) -> *mut f32,
        threads: usize,
        scratch: Scratch,
    ) {
        let (n, w) = (passes.len() * rows, cache.block(0).width);
        if cfg!(target_arch = "x86_64") && threads > 1 && passes.len() == 1 {
            // Every step's weights are megabytes that one thread waits for, not only the
            // context.
            let block = cache.block(0);
            let helper = 2 * n * w + block.scratch(n, cache.rows);
            with_crew(threads, helper, |crew| {
                for layer in 0..self.layers {
                    let context = cache.context(layer, passes[0]);
                    cache.block(layer).run(states, n, context, crew, scratch);
                }
            });
            return self.finish(passes, rows, states, out, scratch);
        }
        for layer in 0..self.layers {
            let block = cache.block(layer);
            let mut scratch = scratch;
            let (q, read) = (scratch.take(n * w), scratch.take(n * w));
            block.queries(states, n, None, q, scratch);
            for (p, &pass) in passes.iter().enumerate() {
                let (q, read) = (q.add(p * rows * w), read.add(p * rows * w));
                block.read(q, cache.context(layer, pass), read, rows, threads, scratch);
            }
            block.finish(states, read, n, scratch);
        }
        self.finish(passes, rows, states, out, scratch);
    }

    /// The norm and head for the states [passes, rows, width] that the layers leave.
    unsafe fn finish(
        &self,
        passes: &[usize],
        rows: usize,
        states: *const f32,
        out: impl Fn(usize) -> *mut f32,
        mut scratch: Scratch,
    ) {
        let (n, w) = (passes.len() * rows, (*self.output).width * self.readouts);
        let (h, up) = (scratch.take(n * w), scratch.take(2 * n * w));
        let (gain, bias) = (self.final_gain, self.final_bias);
        layer_norm(states, gain, bias, NORM_EPS, h, n, w);
        repeat(self.up_bias, up, n, 2 * w);
        linear(h, self.up, 1.0, up, n, w, 2 * w);
        gelu(up, 2 * n * w);
        for (p, &pass) in passes.iter().enumerate() {
            let out = out(pass);
            repeat(self.down_bias, out, rows, self.outputs);
            let up = up.add(2 * p * rows * w);
            linear(up, self.down, 1.0, out, rows, 2 * w, self.outputs);
        }
    }
}

unsafe fn repeat(row: *const f32, out: *mut f32, n: usize, width: usize) {
    for r in 0..n {
        copy_nonoverlapping(row, out.add(r * width), width);
    }
}

/// `attend` for cells of one column, which few keys and heads make cheap.
unsafe fn attend_points(
    q: *const f32,
    context: Context,
    scale: f32,
    out: *mut f32,
    step: usize,
    n: usize,
    scratch: Scratch,
) {
    let c = context.sizes;
    if n > FEW {
        return attend(q, context, scale, null(), out, step, n, 1, scratch);
    }
    for head in 0..c.heads {
        let from = head * c.channels * c.rows;
        attend_short(
            dense(q.add(head * c.channels), step),
            dense(context.keys.add(from), c.rows),
            context.values.add(from),
            scale,
            dense(out.add(head * c.channels), step),
            (n, c.rows, c.channels),
            scratch,
        );
    }
}

/// One head for few rows and few keys, without BLAS.
/// Reads up to 3 keys past the last one.
unsafe fn attend_short(
    q: Matrix<*const f32>,
    keys: Matrix<*const f32>,
    values: *const f32,
    scale: f32,
    out: Matrix<*mut f32>,
    (n, m, c): (usize, usize, usize),
    mut scratch: Scratch,
) {
    let step = m.next_multiple_of(4);
    let scores = scratch.take(n * step);
    multiply_short(scale * LOG2_E, q, keys, dense(scores, step), (n, c, m));
    let mut sums = [0.0; SHORT];
    for r in 0..n {
        sums[r] = softmax_row(scores.add(r * step), m);
    }
    multiply_short(1.0, dense(scores, step), dense(values, c), out, (n, m, c));
    for r in 0..n {
        for i in 0..c {
            *out.at.add(r * out.step + i) /= sums[r];
        }
    }
}

#[cfg(target_arch = "x86_64")]
unsafe fn multiply_short(
    alpha: f32,
    a: Matrix<*const f32>,
    b: Matrix<*const f32>,
    out: Matrix<*mut f32>,
    sizes: (usize, usize, usize),
) {
    multiply(alpha, a, b, 0.0, out, sizes, 0);
}

#[cfg(target_arch = "aarch64")]
/// out [n, outputs] = alpha * a [n, inputs] * b [inputs, outputs]. Outputs are rounded up to a
/// multiple of 4.
unsafe fn multiply_short(
    alpha: f32,
    a: Matrix<*const f32>,
    b: Matrix<*const f32>,
    out: Matrix<*mut f32>,
    (n, inputs, outputs): (usize, usize, usize),
) {
    let fours = n / 4 * 4;
    for first in (0..n).step_by(4) {
        let a_at = a.at.add(first * a.step);
        let out_at = out.at.add(first * out.step);
        let (a, out) = (dense(a_at, a.step), dense(out_at, out.step));
        let mut j = 0;
        while j < outputs {
            let wide = j + 16 <= outputs;
            let b = dense(b.at.add(j), b.step);
            let to = |r: usize| dense(out.at.add(r * out.step + j), out.step);
            if first < fours {
                if wide {
                    tile::<4, 4>(alpha, a, b, to(0), inputs);
                } else {
                    tile::<4, 1>(alpha, a, b, to(0), inputs);
                }
            } else {
                for r in 0..n - fours {
                    let a = a.at.add(r * a.step);
                    if wide {
                        tile_of_one::<4>(alpha, a, b, to(r).at, inputs);
                    } else {
                        tile_of_one::<1>(alpha, a, b, to(r).at, inputs);
                    }
                }
            }
            j += if wide { 16 } else { 4 };
        }
    }
}

#[cfg(target_arch = "aarch64")]
/// R rows of 4 V outputs.
#[inline(always)]
unsafe fn tile<const R: usize, const V: usize>(
    alpha: f32,
    a: Matrix<*const f32>,
    b: Matrix<*const f32>,
    out: Matrix<*mut f32>,
    inputs: usize,
) {
    let mut sums = [[vdupq_n_f32(0.0); V]; R];
    for i in 0..inputs {
        for v in 0..V {
            let b = vld1q_f32(b.at.add(i * b.step + 4 * v));
            for r in 0..R {
                sums[r][v] = vfmaq_n_f32(sums[r][v], b, *a.at.add(r * a.step + i));
            }
        }
    }
    for r in 0..R {
        for v in 0..V {
            let sum = vmulq_n_f32(sums[r][v], alpha);
            vst1q_f32(out.at.add(r * out.step + 4 * v), sum);
        }
    }
}

#[cfg(target_arch = "aarch64")]
/// One row of 4 V outputs, in 4 sums, so that additions do not wait for each other.
#[inline(always)]
unsafe fn tile_of_one<const V: usize>(
    alpha: f32,
    a: *const f32,
    b: Matrix<*const f32>,
    out: *mut f32,
    inputs: usize,
) {
    let mut sums = [[vdupq_n_f32(0.0); V]; 4];
    let fours = inputs / 4 * 4;
    for i in (0..fours).step_by(4) {
        for u in 0..4 {
            for v in 0..V {
                let b = vld1q_f32(b.at.add((i + u) * b.step + 4 * v));
                sums[u][v] = vfmaq_n_f32(sums[u][v], b, *a.add(i + u));
            }
        }
    }
    for i in fours..inputs {
        for v in 0..V {
            let b = vld1q_f32(b.at.add(i * b.step + 4 * v));
            sums[0][v] = vfmaq_n_f32(sums[0][v], b, *a.add(i));
        }
    }
    for v in 0..V {
        let sum = vaddq_f32(
            vaddq_f32(sums[0][v], sums[1][v]),
            vaddq_f32(sums[2][v], sums[3][v]),
        );
        vst1q_f32(out.add(4 * v), vmulq_n_f32(sum, alpha));
    }
}

/// How a predict is cut into jobs: groups of passes that go through the layers together, each
/// with blocks of so many rows.
struct Plan {
    groups: usize,
    block: usize,
}

impl Plan {
    /// For at least one row.
    fn new(threads: usize, passes: usize, rows: usize, columns: usize, context: usize) -> Self {
        let threads = threads.max(1);
        let even = passes.is_multiple_of(threads) || threads.is_multiple_of(passes);
        let together = passes.div_ceil(threads) * rows;
        if passes > threads && together <= ROWS_TOGETHER && (even || rows < TOGETHER) {
            return Self {
                groups: threads,
                block: rows.min(MAX_ROWS),
            };
        }
        if cfg!(target_arch = "x86_64") {
            // Without matrix units to wait for, larger blocks read the weights and the context
            // less often: 32 rows each took half as long as 12. Fewer than 16 are slower than
            // one block whose steps the threads share.
            let jobs = if even { threads } else { 2 * threads };
            let each = rows.div_ceil(jobs.div_ceil(passes)).clamp(16, MAX_ROWS);
            return Self {
                groups: passes,
                block: rows.div_ceil(rows.div_ceil(each)),
            };
        }
        // Where passes do not divide the threads, smaller jobs leave fewer of them idle.
        let jobs = if even { threads } else { 2 * threads };
        let most = jobs.div_ceil(passes).min(rows);
        let each = rows.div_ceil(most);
        if each > TOGETHER {
            // There are 16 rows or more for every job. Whole panels of 16 are the fastest,
            // but not for 2 or 3 threads, which wait longest for an uneven part. One pass
            // keeps many threads busiest with the smallest blocks.
            let each = each.div_ceil(each.div_ceil(MAX_ROWS));
            let block = if threads < 4 {
                each
            } else if passes == 1 && threads >= 8 {
                TOGETHER
            } else {
                each.next_multiple_of(TOGETHER)
            };
            return Self {
                groups: passes,
                block,
            };
        }
        // One block gives each head a thread, which only a long context is worth.
        let short = context <= SHORT_CONTEXT && passes == 1 && threads >= 4 && rows >= 8;
        let least = 1 + usize::from(short);
        // What a pass takes, in quarters of a context row that 16 query rows read. The cells
        // are shared by the threads. Attention is by the matrix units, which every job waits
        // for, and for them a few rows take as long as 16.
        let time = |blocks: &usize| {
            let block = rows.div_ceil(*blocks);
            let turns = (passes * blocks).div_ceil(threads);
            let quarters = if block < 4 {
                block + 1
            } else {
                4 * block.div_ceil(TOGETHER)
            };
            4 * CELL_ROWS * columns * block * turns / passes + context * blocks * quarters
        };
        let blocks = (least..=most.max(least)).min_by_key(time).unwrap();
        Self {
            groups: passes,
            block: rows.div_ceil(blocks),
        }
    }
}

/// Predicts query rows x [passes, rows, columns] into out [passes, rows, outputs].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tabicl_predict_rows(
    net: &Net,
    cache: &Cache,
    rows: usize,
    x: *const f32,
    out: *mut f32,
    threads: usize,
) {
    if rows == 0 {
        return;
    }
    let passes = cache.passes;
    let Plan { groups, block } = Plan::new(threads, passes, rows, cache.columns, cache.rows);
    let blocks = rows.div_ceil(block);
    let teams = threads.clamp(1, groups * blocks);
    let scratch = net.predict_scratch(cache, passes.div_ceil(groups), block);
    let shared = Shared::new((net, cache, x, out));
    share(teams, groups * blocks, scratch, |job, scratch| {
        let (net, cache, x, out) = shared.get();
        let (group, first) = (job / blocks, job % blocks * block);
        let from = |group: usize| group * passes / groups;
        let some: Vec<usize> = (from(group)..from(group + 1)).collect();
        let x = |pass: usize| x.add((pass * rows + first) * cache.columns);
        let out = |pass: usize| out.add((pass * rows + first) * net.outputs);
        let n = block.min(rows - first);
        net.predict(cache, &some, n, x, out, threads / teams, scratch);
    });
}

/// Rows per job of a fit's step on so many passes, `most` at most.
#[unsafe(no_mangle)]
pub extern "C" fn tabicl_fit_block(
    #[cfg_attr(target_arch = "aarch64", expect(unused))] threads: usize,
    #[cfg_attr(target_arch = "aarch64", expect(unused))] passes: usize,
    #[cfg_attr(target_arch = "aarch64", expect(unused))] rows: usize,
    most: usize,
) -> usize {
    #[cfg(target_arch = "aarch64")]
    return most.min(64);
    #[cfg(target_arch = "x86_64")]
    crate::team::fit_block(threads, passes, rows, most)
}

/// Makes query rows x [passes / digits, rows, columns] states [passes / digits, rows, width],
/// for the nodes of a tree. An estimator has a pass for every digit.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tabicl_predict_states(
    net: &Net,
    cache: &Cache,
    digits: usize,
    rows: usize,
    x: *const f32,
    states: *mut f32,
    threads: usize,
) {
    if rows == 0 {
        return;
    }
    let (d, columns) = (net.width(), cache.columns);
    let estimators = cache.passes / digits;
    let most = (net.rows_at_once(columns) / digits).max(1);
    let block = rows.div_ceil(threads.div_ceil(estimators)).min(most);
    let blocks = rows.div_ceil(block);
    let scratch = digits * block * columns * d
        + (net.column_scratch(digits * block, columns)).max(net.row_scratch(block, columns));
    let shared = Shared::new((net, cache, x, states));
    share(threads, estimators * blocks, scratch, |job, mut scratch| {
        let (net, cache, x, states) = shared.get();
        let (estimator, first) = (job / blocks, job % blocks * block);
        let n = block.min(rows - first);
        let from = estimator * rows + first;
        let size = n * columns * d;
        let cells = scratch.take(digits * size);
        for r in 0..n {
            let x = x.add((from + r) * columns);
            net.embed(x, columns, cells.add(r * columns * d));
        }
        for digit in 1..digits {
            copy_nonoverlapping(cells, cells.add(digit * size), size);
        }
        let passes: Vec<usize> = (estimator * digits..(estimator + 1) * digits).collect();
        for layer in 0..net.column_layers {
            net.read_points(cache, layer, &passes, n, cells, scratch);
        }
        average(cells, size, digits, size);
        let to = states.add(from * net.readouts * d);
        net.read_rows(cache, cells, n, to, scratch);
    });
}

/// Takes the states [estimators, rows, width] of query rows through the last blocks once for
/// each of `count` nodes, into out [count, rows, outputs]. Every estimator has as many nodes,
/// one estimator's after another's.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tabicl_predict_nodes(
    net: &Net,
    nodes: *const Cache,
    count: usize,
    estimators: usize,
    rows: usize,
    states: *const f32,
    out: *mut f32,
    threads: usize,
) {
    if rows == 0 {
        return;
    }
    let nodes = std::slice::from_raw_parts(nodes, count);
    let w = net.width() * net.readouts;
    // As in `Plan`, blocks of fewer than 16 rows are not worth it.
    let block = rows.div_ceil(threads.div_ceil(count)).clamp(16, MAX_ROWS);
    let blocks = rows.div_ceil(block);
    let most = block.min(rows);
    let teams = threads.clamp(1, count * blocks);
    let needs = nodes.iter().map(|node| net.context_scratch(node, 1, most));
    let scratch = most * w + needs.max().unwrap_or(0);
    let shared = Shared::new((net, nodes, states, out));
    share(teams, count * blocks, scratch, |job, mut scratch| {
        let (net, nodes, states, out) = shared.get();
        let (node, first) = (job / blocks, job % blocks * block);
        let n = block.min(rows - first);
        let from = states.add((node / (count / estimators) * rows + first) * w);
        let own = scratch.take(n * w);
        copy_nonoverlapping(from, own, n * w);
        let out = |_| out.add((node * rows + first) * net.outputs);
        net.read_context(&nodes[node], &[0], n, own, out, threads / teams, scratch);
    });
}

/// Of `count` arrays that start `step` floats apart, into the first.
unsafe fn average(x: *mut f32, step: usize, count: usize, size: usize) {
    for i in 1..count {
        add(x, x.add(i * step), size);
    }
    for i in 0..size {
        *x.add(i) /= count as f32;
    }
}

/// Jobs `first..first + jobs` of one step of the cells of every pass: `fit.cell_rows` rows
/// each. Step 0 embeds them, and step i takes them through column block i - 1. The last one
/// has a job for all digits of the same rows, of which it then makes states.
///
/// A step reads what `tabicl_fit_points` left, so all jobs of the one before must be done.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tabicl_fit_cells(
    net: &Net,
    cache: &Cache,
    fit: &Fit,
    step: usize,
    first: usize,
    jobs: usize,
    threads: usize,
) {
    let columns = cache.columns;
    let most = fit.cell_rows.min(cache.rows);
    let scratch = net
        .column_scratch(most, columns)
        .max(net.row_scratch(most, columns));
    let shared = Shared::new((net, cache, fit));
    share(threads, jobs, scratch, |job, scratch| {
        let (net, cache, fit) = shared.get();
        let d = net.width();
        let (pass, row, n) = fit.part(first + job, fit.cell_rows, cache.rows);
        let from = pass * cache.rows + row;
        let cells = fit.cells.add(from * columns * d);
        let y = |r: usize| *fit.y.add(from + r);
        let Some(layer) = step.checked_sub(1) else {
            for r in 0..n {
                let cells = cells.add(r * columns * d);
                net.embed(fit.x.add((from + r) * columns), columns, cells);
                for column in 0..columns {
                    fit.cell_labels.add_to(cells.add(column * d), y(r), d);
                }
            }
            return;
        };
        if step < net.column_layers {
            net.read_points(cache, layer, &[fit.first_pass + pass], n, cells, scratch);
            return;
        }
        let (estimator, apart) = (pass, cache.rows * columns * d);
        let cells = fit
            .cells
            .add((estimator * fit.digits * cache.rows + row) * columns * d);
        for digit in 0..fit.digits {
            let pass = fit.first_pass + estimator * fit.digits + digit;
            net.read_points(cache, layer, &[pass], n, cells.add(digit * apart), scratch);
        }
        if fit.digits > 1 {
            average(cells, apart, fit.digits, n * columns * d);
        }
        let states = fit.states.add(from * net.readouts * d);
        net.read_rows(cache, cells, n, states, scratch);
    });
}

/// Jobs `first..first + jobs` of column layer `layer`, each a column of a pass: its points
/// read the context rows, and leave their keys and values for the cells.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tabicl_fit_points(
    net: &Net,
    cache: &Cache,
    fit: &Fit,
    layer: usize,
    first: usize,
    jobs: usize,
    threads: usize,
) {
    const ROWS: usize = 64;
    let (points, output) = (&*fit.points.add(layer), &*net.output.add(layer));
    let (d, m, rows) = (net.width(), net.inducing, cache.rows);
    let small = points.scratch(ROWS.max(m), 0).max(output.scratch(m, 0));
    let own = points.scratch(m, 0) + m * d;
    let scratch = ROWS * d
        + 2 * rows * d
        + 2 * m * d
        + small.max(attend_scratch(m, points.sizes(rows)) + points.scratch(m, 0));
    let shared = Shared::new((net, cache, fit, points, output));
    // The points ask every column of every pass the same.
    let mut asked = vec![0.0f32; m * d];
    let q = Shared::new(asked.as_mut_ptr());
    share(1, 1, own, |_, scratch| {
        let (net, _, _, points, _) = shared.get();
        let x = net.points.add(layer * m * d);
        points.queries(x, m, None, q.get(), scratch);
    });
    share(threads, jobs, scratch, |job, mut scratch| {
        let (net, cache, fit, points, output) = shared.get();
        let (pass, column) = ((first + job) / cache.columns, (first + job) % cache.columns);
        let own = Context {
            keys: scratch.take(rows * d),
            values: scratch.take(rows * d),
            sizes: points.sizes(rows),
        };
        let (read, h) = (scratch.take(m * d), scratch.take(m * d));
        {
            let mut scratch = scratch;
            let some = scratch.take(ROWS * d);
            for first in (0..rows).step_by(ROWS) {
                let n = ROWS.min(rows - first);
                for r in 0..n {
                    let cell = (pass * rows + first + r) * cache.columns + column;
                    copy_nonoverlapping(fit.cells.add(cell * d), some.add(r * d), d);
                }
                points.store(some, first, n, None, own, scratch);
            }
        }
        points.read(q.get(), own, read, m, 1, scratch);
        copy_nonoverlapping(net.points.add(layer * m * d), h, m * d);
        points.finish(h, read, m, scratch);
        let to = cache.points(net, layer, fit.first_pass + pass, column);
        output.store(h, 0, m, None, to, scratch);
    });
}

/// Jobs `first..first + jobs` of `count` nodes, or of all passes that are together, one node's
/// after another's and of `fit.rows` rows each. They bring the rows to layer `layer`, whose
/// keys and values they store. Layer 0 is where the states get their labels. All rows must
/// have reached the layer before.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tabicl_fit_rows(
    net: &Net,
    caches: *const Cache,
    fits: *const Fit,
    count: usize,
    layer: usize,
    first: usize,
    jobs: usize,
    threads: usize,
) {
    assert!(layer < net.layers);
    let caches = std::slice::from_raw_parts(caches, count);
    let fits = std::slice::from_raw_parts(fits, count);
    let mut parts = Vec::new();
    let mut scratch = 0;
    for (cache, fit) in caches.iter().zip(fits) {
        for job in 0..fit.passes * cache.rows.div_ceil(fit.rows) {
            parts.push((cache, fit, job));
        }
        let (block, most) = (cache.block(0), fit.rows.min(cache.rows));
        scratch = scratch.max(2 * most * block.width + block.scratch(most, cache.rows));
    }
    // The nodes of a tree are small, and each has buffers of its own.
    if let ([cache], [fit], 0) = (caches, fits, first) {
        fit.clear_pages(cache, layer, threads.min(jobs));
    }
    let shared = Shared::new(&parts[first..first + jobs]);
    share(threads, jobs, scratch, |job, scratch| {
        let (cache, fit, job) = shared.get()[job];
        let (pass, row, n) = fit.part(job, fit.rows, cache.rows);
        let block = cache.block(layer);
        let from = pass * cache.rows + row;
        let x = fit.states.add(from * block.width);
        let pass = fit.first_pass + pass;
        if let Some(before) = layer.checked_sub(1) {
            let context = cache.context(before, pass);
            cache
                .block(before)
                .run(x, n, context, &Crew::ALONE, scratch);
        } else {
            for r in 0..n {
                let x = x.add(r * block.width);
                fit.row_labels.add_to(x, *fit.y.add(from + r), block.width);
            }
        }
        block.store(x, row, n, None, cache.context(layer, pass), scratch);
    });
}

impl Fit {
    /// For the first job that stores the keys and values of `layer`.
    unsafe fn clear_pages(&self, cache: &Cache, layer: usize, threads: usize) {
        let (to, width) = (
            cache.context(layer, self.first_pass),
            cache.block(layer).width,
        );
        let floats = self.passes * cache.rows * width;
        clear_pages(threads, [to.keys, to.values], floats);
    }

    /// The pass, first row and number of rows of a job of `each` rows.
    fn part(&self, job: usize, each: usize, rows: usize) -> (usize, usize, usize) {
        let blocks = rows.div_ceil(each);
        let (pass, row) = (job / blocks, job % blocks * each);
        assert!(pass < self.passes);
        (pass, row, each.min(rows - row))
    }
}

#[cfg(all(test, target_arch = "aarch64"))]
mod tests {
    use super::*;

    // For blocks of Apple's 16 rows.
    #[test]
    fn predicts_are_cut_for_the_threads() {
        let plan = |threads, passes, rows, columns, context| {
            let Plan { groups, block } = Plan::new(threads, passes, rows, columns, context);
            (groups, block)
        };
        // Every thread has a part of one estimator's rows, in blocks of up to 16.
        assert_eq!(plan(2, 1, 24, 14, 1000), (1, 12));
        assert_eq!(plan(8, 1, 24, 14, 1000), (1, 12));
        assert_eq!(plan(8, 1, 128, 14, 1000), (1, 16));
        assert_eq!(plan(2, 1, 300, 14, 1000), (1, 75));
        assert_eq!(plan(10, 1, 300, 14, 1000), (1, 16));
        assert_eq!(plan(4, 1, 300, 14, 1000), (1, 80));
        // Many columns are worth smaller ones, and a long context is not.
        assert_eq!(plan(8, 1, 24, 100, 1000), (1, 4));
        assert_eq!(plan(8, 1, 24, 14, 4000), (1, 12));
        assert_eq!(plan(2, 1, 16, 14, 1000), (1, 8));
        assert_eq!(plan(2, 1, 16, 14, 4000), (1, 16));
        assert_eq!(plan(8, 1, 16, 14, 10_000), (1, 16));
        // Estimators go together when they fill the threads.
        assert_eq!(plan(2, 8, 17, 14, 1000), (2, 17));
        assert_eq!(plan(8, 8, 300, 14, 1000), (8, 112));
        assert_eq!(plan(8, 10, 64, 14, 1000), (10, 32));
        assert_eq!(plan(8, 128, 1000, 14, 1000), (128, 128));
    }
}
