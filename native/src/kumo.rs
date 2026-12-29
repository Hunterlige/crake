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

use crate::blas::{Matrix, multiply, sincos};
use crate::cpu::FEW_ROWS_THREADS;
use crate::kernels::softmax_row;
use crate::kumo_recipe::Column;
use crate::ops::*;
use crate::sdm::{Block, Rotation};
use crate::team::{
    Crew, Scratch, Shared, most_teams, share, share_queries_of, teams_with_crews, with_crew,
};
use std::f32::consts::LOG2_E;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering::AcqRel};
use std::time::{Duration, Instant};

/// Columns that a cell embeds.
const GROUP: usize = 3;
const FREQUENCIES: usize = 32;
const WAVES: usize = 2 * FREQUENCIES;
const READOUTS: usize = 4;

/// Tokens that go through a block of the row embedding together. More no longer fit the L2
/// cache.
const TOKENS: usize = 512;
/// Tokens from which a thread more makes up for waking it.
const TOKENS_PER_THREAD: usize = 32;
/// Tokens of a row from which more threads share the row embedding than the blocks after it.
const WIDE: usize = 64;
/// And from how many of all rows: one row of 100 columns was slower with 3 threads than with 2.
const MANY_TOKENS: usize = 256;
/// Rows per job of the blocks that read other rows.
const FIT_ROWS: usize = 32;
/// Jobs of a fit's attention between context rows that each thread should have, so that none
/// waits long for the last ones.
const JOBS_PER_THREAD: usize = 8;
/// Rows per job that stores the cells of some columns.
const STORED_ROWS: usize = 128;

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
    /// Whether `project`, `head_up` and `head_down` are as `ops::Weight` packs them.
    packed: bool,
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
    /// Of `some_columns` at a time: [some columns, heads, channels, rows] and [some columns,
    /// heads, rows, channels].
    cell_keys: *mut f32,
    cell_values: *mut f32,
    some_columns: usize,
    /// What the points read, [some columns, points, width].
    read: *mut f32,
    /// [rows, row width]
    x_rows: *mut f32,
    /// [rows of a call to `kumo_fit_rows`, row width]: the queries, and then what they read.
    asked: *mut f32,
    /// Per layer, for all heads: context rows read more of them than queries do.
    keys: *const *mut f32,
    values: *const *mut f32,
}

impl Cache {
    fn tokens(&self) -> usize {
        READOUTS + self.columns
    }

    /// Rows whose tokens go through a block together.
    fn rows_together(&self) -> usize {
        (TOKENS / self.tokens()).clamp(1, MAX_ROWS)
    }

    /// Rows that go through the row embedding together. However many columns there are, enough
    /// rows ask a column's points together to fill the matrix unit. Their tokens then no
    /// longer fit a cache, but those of `rows_together` do, or of all rows in a few columns.
    fn embed_rows(&self) -> usize {
        self.rows_together().max(TOGETHER)
    }

    /// By which rows turn that are tokens `first..tokens`, again and again.
    unsafe fn rotation(&self, block: &Block, first: usize, tokens: usize) -> Option<Rotation> {
        let half = block.width / block.heads / 2;
        Some(Rotation {
            cos: self.cos.add(first * half),
            sin: self.sin.add(first * half),
            tokens: tokens - first,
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
                sincos(sines, cosines, angles, columns * GROUP * FREQUENCIES);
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

    /// Floats that a job of `run_layer` takes, which has up to `TOKENS` tokens or one row's.
    unsafe fn part_scratch(&self, cache: &Cache, n: usize) -> usize {
        let tokens = cache.tokens();
        let some = (n * tokens).min(TOKENS.max(tokens).max(n));
        let rows = n.min(cache.rows_together());
        let reading = (tokens * tokens).max(attend_own_scratch(rows, tokens, self.width));
        let own = 5 * some * self.width + reading;
        // One block after the other. Together with `own` it is little enough for a thread to
        // keep, where new memory for every call would cost page faults.
        let column = (*cache.column).scratch(some, self.points);
        own + column.max((*cache.token).scratch(some, tokens))
    }

    /// Floats that `run_layer` takes for `n` rows.
    unsafe fn layer_scratch(&self, cache: &Cache, n: usize) -> usize {
        2 * n * cache.tokens() * self.width + self.part_scratch(cache, n)
    }

    /// Takes tokens [n, READOUTS + columns, width] through a column and a row block, in place.
    /// The last layer leaves only the readout tokens, [n, READOUTS, width].
    ///
    /// A crew shares the rows, or their tokens if there are fewer rows than threads. A few rows
    /// of a narrow table would better have a thread each through all layers.
    unsafe fn run_layer(
        &self,
        cache: &Cache,
        pass: usize,
        layer: usize,
        x: *mut f32,
        n: usize,
        crew: &Crew,
        mut scratch: Scratch,
    ) {
        let (d, columns, tokens) = (self.width, cache.columns, cache.tokens());
        let threads = crew.threads;
        let shared = Shared::new((self, cache, x));

        let some = (TOKENS / n).clamp(1, columns.div_ceil(threads));
        crew.share(columns.div_ceil(some), scratch, |j, scratch| {
            let (net, cache, x) = shared.get();
            let first = j * some;
            let count = some.min(columns - first);
            net.read_columns(cache, pass, layer, x, n, first, count, scratch);
        });

        let last = layer + 1 == self.layers;
        if threads <= n {
            // Every job has whole rows.
            let some = cache.rows_together().min(n.div_ceil(threads));
            crew.share(n.div_ceil(some), scratch, |j, mut scratch| {
                let (net, cache, x) = shared.get();
                let first = j * some;
                let count = some.min(n - first);
                let all = count * tokens;
                let context = Context {
                    keys: scratch.take(all * d),
                    values: scratch.take(all * d),
                    sizes: (*cache.token.add(layer)).sizes(all),
                };
                let x = x.add(first * tokens * d);
                net.store_tokens(cache, layer, x, context, 0, all, scratch);
                let asking = if last { READOUTS } else { tokens };
                net.ask_tokens(cache, layer, x, context, count, 0, asking, scratch);
            });
        } else {
            // Threads share the tokens of each row.
            let all = n * tokens;
            let context = Shared::new(Context {
                keys: scratch.take(all * d),
                values: scratch.take(all * d),
                sizes: (*cache.token.add(layer)).sizes(all),
            });
            let parts = threads.div_ceil(n);
            let share_tokens =
                |count: usize, job: &(dyn Fn(usize, usize, usize, Scratch) + Sync)| {
                    let some = count.div_ceil(parts);
                    let parts = count.div_ceil(some);
                    crew.share(n * parts, scratch, |j, scratch| {
                        let first = j % parts * some;
                        job(j / parts, first, some.min(count - first), scratch);
                    });
                };
            share_tokens(tokens, &|r, first, count, scratch| {
                let (net, cache, x) = shared.get();
                let at = r * tokens + first;
                net.store_tokens(
                    cache,
                    layer,
                    x.add(at * d),
                    context.get(),
                    at,
                    count,
                    scratch,
                );
            });
            share_tokens(
                if last { READOUTS } else { tokens },
                &|r, first, count, scratch| {
                    let (net, cache, x) = shared.get();
                    let mut context = context.get();
                    context.keys = context.keys.add(r * tokens);
                    context.values = context.values.add(r * tokens * context.sizes.channels);
                    let x = x.add(r * tokens * d);
                    net.ask_tokens(cache, layer, x, context, 1, first, count, scratch);
                },
            );
        }
        if last {
            for r in 1..n {
                std::ptr::copy(x.add(r * tokens * d), x.add(r * READOUTS * d), READOUTS * d);
            }
        }
    }

    /// Takes the cells of `count` columns, from `first` on, through the column block.
    unsafe fn read_columns(
        &self,
        cache: &Cache,
        pass: usize,
        layer: usize,
        x: *mut f32,
        n: usize,
        first: usize,
        count: usize,
        mut scratch: Scratch,
    ) {
        let (d, tokens) = (self.width, cache.tokens());
        let block = &*cache.column.add(layer);
        let sizes = block.sizes(self.points);
        let size = n * count * d;
        let (cells, q, read) = (scratch.take(size), scratch.take(size), scratch.take(size));
        for r in 0..n {
            let from = x.add((r * tokens + READOUTS + first) * d);
            std::ptr::copy_nonoverlapping(from, cells.add(r * count * d), count * d);
        }
        block.queries(cells, n * count, None, q, scratch);
        let scale = 1.0 / (sizes.channels as f32).sqrt();
        let from = (pass * cache.columns + first) * self.points * d;
        let context = Context {
            keys: (*cache.column_keys.add(layer)).add(from),
            values: (*cache.column_values.add(layer)).add(from),
            sizes,
        };
        attend_columns(q, context, scale, read, count, n, scratch);
        block.finish(cells, read, n * count, scratch);
        for r in 0..n {
            let to = x.add((r * tokens + READOUTS + first) * d);
            std::ptr::copy_nonoverlapping(cells.add(r * count * d), to, count * d);
        }
    }

    /// Stores `count` tokens x for their rows to read, the first being token `first`.
    unsafe fn store_tokens(
        &self,
        cache: &Cache,
        layer: usize,
        x: *const f32,
        context: Context,
        first: usize,
        count: usize,
        scratch: Scratch,
    ) {
        let (block, tokens) = (&*cache.token.add(layer), cache.tokens());
        let turn = cache.rotation(block, first % tokens, tokens);
        block.store(x, first, count, turn, context, scratch);
    }

    /// Takes `count` tokens of each of `n` rows, from `first` on, through the row block. x and
    /// `context` hold all of the rows' tokens.
    unsafe fn ask_tokens(
        &self,
        cache: &Cache,
        layer: usize,
        x: *mut f32,
        context: Context,
        n: usize,
        first: usize,
        count: usize,
        mut scratch: Scratch,
    ) {
        let (block, d, tokens) = (&*cache.token.add(layer), self.width, cache.tokens());
        let size = n * count * d;
        let (mut own, q, read) = (scratch.take(size), scratch.take(size), scratch.take(size));
        let at = |r: usize| x.add((r * tokens + first) * d);
        let apart = n > 1 && count < tokens;
        if !apart {
            own = at(0);
        }
        for r in 0..if apart { n } else { 0 } {
            std::ptr::copy_nonoverlapping(at(r), own.add(r * count * d), count * d);
        }
        let turn = cache.rotation(block, first, first + count);
        block.queries(own, n * count, turn, q, scratch);
        if attends_own(context.sizes.channels, tokens) {
            let longest = block.query_length();
            attend_own(q, longest, context, read, n, count, tokens, scratch);
        } else {
            read_own_row(q, context, read, n, count, tokens, scratch);
        }
        block.finish(own, read, n * count, scratch);
        for r in 0..if apart { n } else { 0 } {
            std::ptr::copy_nonoverlapping(own.add(r * count * d), at(r), count * d);
        }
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
            let weight = Weight::new(self.project, self.packed, joined, self.row_width);
            let bias = self.project_bias;
            affine(
                normed,
                weight,
                bias,
                out,
                n,
                joined,
                self.row_width,
                scratch,
            );
        }
    }

    unsafe fn head(&self, x: *const f32, out: *mut f32, n: usize, mut scratch: Scratch) {
        let d = self.row_width;
        let (h, up) = (scratch.take(n * d), scratch.take(2 * n * d));
        rms_norm(x, self.head_gain, f32::EPSILON, 1.0, h, n, d);
        let weight = Weight::new(self.head_up, self.packed, d, 2 * d);
        let bias = self.head_up_bias;
        affine(h, weight, bias, up, n, d, 2 * d, scratch);
        gelu(up, 2 * n * d);
        let weight = Weight::new(self.head_down, self.packed, 2 * d, self.outputs);
        let bias = self.head_down_bias;
        affine(up, weight, bias, out, n, 2 * d, self.outputs, scratch);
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

/// Threads for `n` query rows that go through the network together, of the `threads` they may
/// have. Few rows mostly wait for memory and for the matrix units, of which 10 performance
/// cores of an M4 Max share two: a third thread then cost more than it saved. It takes several
/// rows that read many others to keep 6 busy, and more were slower again.
///
/// On a Xeon 6438M, 8 threads were best for 1 to 16 rows and any context from 100 rows on.
fn crew_size(threads: usize, n: usize, context: usize) -> usize {
    if cfg!(target_arch = "x86_64") {
        return threads.min(FEW_ROWS_THREADS);
    }
    const PAIRS: usize = 1 << 14;
    let most = if threads >= 5 && n > 1 && n * context >= PAIRS {
        6
    } else {
        FEW_ROWS_THREADS
    };
    threads.min(most)
}

/// After a pause this long, macOS may start other threads on the efficiency cores, and a crew
/// that waits for one of them is slower than one thread.
const PAUSE: Duration = Duration::from_millis(5);

/// When a predict last ended.
static ENDED: Mutex<Option<Instant>> = Mutex::new(None);

/// Whether predicts follow each other without a pause, or a pause does not matter: on a Xeon,
/// 8 threads took a third of one thread's time after 30 ms too.
fn is_busy() -> bool {
    cfg!(target_arch = "x86_64") || follows_another()
}

fn follows_another() -> bool {
    ENDED.lock().unwrap().is_some_and(|t| t.elapsed() < PAUSE)
}

/// Teams for `rows` query rows. Larger ones pay on x86 where predicts follow each other: after
/// 20 ms, 96 rows that read 1,000 took a third longer with them. In a wide table, most of the
/// time goes to its cells, which read no context rows.
fn teams(threads: usize, rows: usize, cache: &Cache) -> usize {
    /// Context rows per column from which the keys are worth reading together.
    const LONG: usize = 32;
    let crews = cfg!(target_arch = "x86_64") && cache.rows >= LONG * cache.columns;
    if crews && follows_another() {
        let heads = unsafe { (*cache.row).heads };
        teams_with_crews(threads, heads, cache.passes, rows)
    } else {
        most_teams(threads, cache.passes, rows)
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
    let busy = is_busy();
    let shared = Shared::new((net, cache, recipe, x, out));
    let some = cache.embed_rows();
    // What a thread needs besides the rows' first and last state.
    let needs = |n: usize| {
        let (few, tokens) = (some.min(n), some.min(n) * cache.tokens() * net.width);
        let embedding = net
            .embed_scratch(few, cache.columns)
            .max(net.layer_scratch(cache, few))
            .max(few * READOUTS * net.width + affine_scratch(READOUTS * net.width));
        let reading = (*cache.row).scratch(n, cache.rows) + 3 * n * net.row_width;
        (tokens + embedding).max(reading)
    };
    let scratch = |n: usize| n * (cache.columns + net.row_width) + needs(n);
    let helper = Shared::new(needs);
    share_queries_of(
        teams(threads, rows, cache),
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
            let threads = if busy {
                crew_size(some_rows.threads, n, cache.rows)
            } else {
                1
            };
            // Rows each have a thread before the tokens of a row do.
            let mut wide = 0;
            let all = some.min(n) * cache.tokens();
            if cache.tokens() >= WIDE && all >= MANY_TOKENS {
                wide = some_rows.threads.min(all / TOKENS_PER_THREAD);
            }
            let shares_tokens = wide > threads;
            // On x86, rows that would leave half of the crew idle share it instead: 2 rows with
            // 4 or 8 threads then took a tenth less time.
            let fills = cfg!(target_arch = "aarch64") || 2 * n > threads;
            let apart = threads > 1 && n > 1 && fills && !shares_tokens;
            let some = if apart {
                some.min(n.div_ceil(threads))
            } else {
                some
            };
            let shared = Shared::new((net, cache, prepared.cast_const(), h));
            let embed = |j: usize, crew: &Crew, mut scratch: Scratch| {
                let (net, cache, prepared, h) = shared.get();
                let first = j * some;
                let few = some.min(n - first);
                let tokens = scratch.take(few * cache.tokens() * net.width);
                let x = prepared.add(first * columns);
                net.embed(cache, pass, x, tokens, few, scratch);
                for layer in 0..net.layers {
                    net.run_layer(cache, pass, layer, tokens, few, crew, scratch);
                }
                net.join_readouts(tokens, h.add(first * net.row_width), few, scratch);
            };
            let jobs = n.div_ceil(some);
            if shares_tokens {
                with_crew(wide, helper.get()(n), |crew| {
                    (0..jobs).for_each(|j| embed(j, crew, scratch));
                });
            }
            with_crew(threads, helper.get()(n), |crew| {
                if shares_tokens {
                    // Done above.
                } else if apart {
                    crew.share(jobs, scratch, |j, scratch| embed(j, &Crew::ALONE, scratch));
                } else {
                    (0..jobs).for_each(|j| embed(j, crew, scratch));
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
                    block.run(h, n, context, crew, scratch);
                }
            });
            let to = out.add((pass * rows + some_rows.first) * net.outputs);
            net.head(h, to, n, scratch);
        },
    );
    *ENDED.lock().unwrap() = Some(Instant::now());
}

/// Has the system clear the pages of buffers that all threads are about to write to, each
/// thread its own. Keys lie by channel, so that the threads write to the same pages, and all
/// of them would clear every new page: a tenth of a fit of 1,000 rows. Pages that are there
/// already keep what they hold.
#[cfg(target_arch = "x86_64")]
unsafe fn clear_pages(threads: usize, buffers: [*const f32; 2], floats: usize) {
    unsafe extern "C" {
        fn madvise(at: *mut std::ffi::c_void, bytes: usize, advice: i32) -> i32;
    }
    const MADV_HUGEPAGE: i32 = 14;
    const MADV_POPULATE_WRITE: i32 = 23;
    const PAGE: usize = 1 << 12;
    const PART: usize = 1 << 21;
    // A unit of a fit must stay short, also where it clears the pages of a whole layer: 32 MiB take
    // a thread 11 ms.
    if 2 * 4 * floats > threads * (32 << 20) {
        return;
    }
    let shared = Shared::new(buffers);
    let ends = |at: *const f32| {
        let (from, to) = (at.addr(), at.addr() + 4 * floats);
        (from.next_multiple_of(PAGE), to / PAGE * PAGE)
    };
    // Older kernels refuse, and then the pages are cleared as they are written to.
    let advise = |at: *const f32, from: usize, to: usize, advice| {
        if from < to {
            let at = at.wrapping_byte_add(from - at.addr());
            unsafe { madvise(at.cast_mut().cast(), to - from, advice) };
        }
    };
    for at in buffers {
        let (from, to) = ends(at);
        advise(
            at,
            from.next_multiple_of(PART),
            to / PART * PART,
            MADV_HUGEPAGE,
        );
    }
    // Parts end where large pages do, so that no two threads clear the same one.
    let parts = (4 * floats).div_ceil(PART) + 1;
    share(threads, 2 * parts, 0, |j, _| {
        let at = shared.get()[j / parts];
        let (from, to) = ends(at);
        let part = (from / PART + j % parts) * PART;
        advise(
            at,
            part.max(from),
            (part + PART).min(to),
            MADV_POPULATE_WRITE,
        );
    });
}
#[cfg(target_arch = "aarch64")]
unsafe fn clear_pages(_: usize, _: [*const f32; 2], _: usize) {}

/// Brings the context rows `first..first + rows` to column layer `layer`. After the last layer
/// it stores the rows' input of the blocks that read rows. The cache has one pass.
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
    let scratch = net
        .embed_scratch(some, cache.columns)
        .max(net.layer_scratch(cache, some))
        .max(some * READOUTS * net.width + affine_scratch(READOUTS * net.width));
    share(threads, rows.div_ceil(some), scratch, |j, scratch| {
        let (net, cache, fit) = shared.get();
        let (d, columns, tokens) = (net.width, cache.columns, cache.tokens());
        let n = some.min(rows - j * some);
        let first = first + j * some;
        let x = fit.tokens.add(first * tokens * d);
        if let Some(before) = layer.checked_sub(1) {
            net.run_layer(cache, 0, before, x, n, &Crew::ALONE, scratch);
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
        }
    });
}

/// Stores the keys and values of the context rows `first..first + rows` for the inducing points
/// of layer `layer`: their cells of the columns from `column` on, `fit.some_columns` or as many
/// as are left. It replaces those of the columns before, whose points must have read them.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kumo_fit_store(
    net: &Net,
    cache: &Cache,
    fit: &Fit,
    layer: usize,
    column: usize,
    first: usize,
    rows: usize,
    threads: usize,
) {
    if layer == 0 && column == 0 && first == 0 {
        let floats = fit.some_columns * cache.rows * net.width;
        clear_pages(threads, [fit.cell_keys, fit.cell_values], floats);
    }
    let block = &*cache.inducing.add(layer);
    let shared = Shared::new((net, cache, fit, block));
    let some = STORED_ROWS.min(rows);
    let scratch = block.scratch(some, 0) + some * net.width;
    share(threads, rows.div_ceil(some), scratch, |j, mut scratch| {
        let (net, cache, fit, block) = shared.get();
        let (d, tokens) = (net.width, cache.tokens());
        let n = some.min(rows - j * some);
        let first = first + j * some;
        let cells = scratch.take(n * d);
        for i in 0..fit.some_columns.min(cache.columns - column) {
            let x = fit.tokens.add((first * tokens + READOUTS + column + i) * d);
            for r in 0..n {
                std::ptr::copy_nonoverlapping(x.add(r * tokens * d), cells.add(r * d), d);
            }
            let to = Context {
                keys: fit.cell_keys.add(i * cache.rows * d),
                values: fit.cell_values.add(i * cache.rows * d),
                sizes: block.sizes(cache.rows),
            };
            block.store(cells, first, n, None, to, scratch);
        }
    });
}

/// Takes the inducing points of layer `layer` for the columns `first..first + columns` through
/// their block, once all rows have stored the columns' cells, and stores the keys and values
/// that the cells read.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kumo_fit_points(
    net: &Net,
    cache: &Cache,
    fit: &Fit,
    layer: usize,
    first: usize,
    columns: usize,
    threads: usize,
) {
    let (inducing, reading) = (&*cache.inducing.add(layer), &*cache.column.add(layer));
    let (d, points, heads) = (net.width, net.points, inducing.heads);
    // Every column's points ask the same.
    let mut asked = vec![0.0; points * d];
    let q = Shared::new(asked.as_mut_ptr());
    let asking = Shared::new((inducing, *net.points_at.add(layer), q.get()));
    share(1, 1, inducing.scratch(points, 0), |_, scratch| {
        let (inducing, at, q) = asking.get();
        inducing.queries(at, points, None, q, scratch);
    });
    let sizes = Sizes {
        heads: 1,
        stored_heads: 1,
        ..inducing.sizes(cache.rows)
    };
    let scale = 1.0 / (sizes.channels as f32).sqrt();
    // A job is a column, a head and some points. The last one of a column completes it, so
    // that no thread waits for the other columns.
    let parts = points.div_ceil(MAX_ROWS);
    let left: Vec<_> = (0..columns)
        .map(|_| AtomicUsize::new(parts * heads))
        .collect();
    let shared = Shared::new((*net.points_at.add(layer), inducing, reading, cache, fit));
    let completing = points * d
        + inducing
            .scratch(points, 0)
            .max(reading.scratch(points, points));
    let scratch = attend_scratch(MAX_ROWS.min(points), sizes).max(completing);
    let jobs = columns * heads * parts;
    share(threads, jobs, scratch, |j, mut scratch| {
        let (points_at, inducing, reading, cache, fit) = shared.get();
        let (part, j) = (j % parts, j / parts);
        let (head, some) = (j % heads, j / heads);
        let column = first + some;
        let stored = (column % fit.some_columns * d + head * sizes.channels) * sizes.rows;
        let context = Context {
            keys: fit.cell_keys.add(stored),
            values: fit.cell_values.add(stored),
            sizes,
        };
        let from = column * points * d;
        let read = fit.read.add(column % fit.some_columns * points * d);
        let at = part * MAX_ROWS * d + head * sizes.channels;
        let n = MAX_ROWS.min(points - part * MAX_ROWS);
        let (out, none) = (read.add(at), std::ptr::null());
        attend(q.get().add(at), context, scale, none, out, d, n, 1, scratch);

        // Whoever comes last sees what the others wrote.
        if left[some].fetch_sub(1, AcqRel) > 1 {
            return;
        }
        let x = scratch.take(points * d);
        std::ptr::copy_nonoverlapping(points_at, x, points * d);
        inducing.finish(x, read, points, scratch);
        let to = Context {
            keys: (*cache.column_keys.add(layer)).add(from),
            values: (*cache.column_values.add(layer)).add(from),
            sizes: reading.sizes(points),
        };
        reading.store(x, 0, points, None, to, scratch);
    });
}

/// Rows per job of a fit's steps that read no other rows.
#[cfg(target_arch = "aarch64")]
fn rows_per_job(rows: usize, threads: usize) -> usize {
    let part = (rows / (2 * threads)).next_multiple_of(TOGETHER);
    part.clamp(FIT_ROWS, MAX_ROWS)
}
/// Whole tiles of rows, in as many jobs per thread as leave the least to the busiest one: 1,000
/// rows on 8 threads are one job of up to 132 each, where two of 72 would be 144.
#[cfg(target_arch = "x86_64")]
fn rows_per_job(rows: usize, threads: usize) -> usize {
    let part = |jobs: usize| rows.div_ceil(threads * jobs).next_multiple_of(TOGETHER);
    let fewest = rows.div_ceil(threads * MAX_ROWS).max(1);
    let jobs = (fewest..fewest + 3).filter(|&jobs| jobs == fewest || part(jobs) >= FIT_ROWS);
    let jobs = jobs.min_by_key(|&jobs| jobs * part(jobs));
    part(jobs.unwrap_or(fewest)).max(FIT_ROWS)
}

/// Brings the context rows `first..first + rows` to layer `layer` of those that read rows, and
/// stores their keys and values. All rows must have reached the layer before.
///
/// A thread reads for a block of rows and one head at a time. Such jobs are small enough to
/// keep all threads busy to the end of a part of a layer, and threads that read the same head
/// find its keys in the cache that they share.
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
    let d = net.row_width;
    let context = |layer: usize| Context {
        keys: *fit.keys.add(layer),
        values: *fit.values.add(layer),
        sizes: (*cache.row.add(layer)).sizes(cache.rows),
    };
    if first == 0 {
        let to = context(layer);
        let floats = to.sizes.stored_heads * to.sizes.channels * cache.rows;
        clear_pages(threads, [to.keys, to.values], floats);
    }
    let block = &*cache.row.add(layer);
    let x = fit.x_rows.add(first * d);
    // Rows per job that reads no others: more of them share each copy that BLAS makes of the
    // weights.
    let part = rows_per_job(rows, threads.max(1));
    let small = block.scratch(part.min(rows), 0);
    let jobs = rows.div_ceil(part);
    let size = |j: usize| part.min(rows - j * part);
    let Some(before) = layer.checked_sub(1) else {
        let shared = Shared::new((block, x, context(layer)));
        share(threads, jobs, small, |j, scratch| {
            let (block, x, to) = shared.get();
            let (at, n) = (j * part, size(j));
            block.store(x.add(at * d), first + at, n, None, to, scratch);
        });
        return;
    };

    let reading = &*cache.row.add(before);
    let q = fit.asked;
    let shared = Shared::new((reading, block, x, q));
    share(threads, jobs, small, |j, scratch| {
        let (reading, _, x, q) = shared.get();
        let at = j * part * d;
        reading.queries(x.add(at), size(j), None, q.add(at), scratch);
    });

    let from = context(before);
    let (heads, channels) = (from.sizes.heads, from.sizes.channels);
    let sizes = Sizes {
        heads: 1,
        stored_heads: 1,
        ..from.sizes
    };
    // A job for every thread at least, and better some.
    let mut some = MAX_ROWS;
    while some > FIT_ROWS && rows.div_ceil(some) * heads < JOBS_PER_THREAD * threads {
        some /= 2;
    }
    let blocks = rows.div_ceil(some);
    let from = Shared::new(from);
    let scale = 1.0 / (channels as f32).sqrt();
    let scratch = attend_scratch(some.min(rows), sizes);
    share(threads, blocks * heads, scratch, |j, scratch| {
        let ((.., q), from) = (shared.get(), from.get());
        let (head, first) = (j / blocks, j % blocks * some);
        let stored = head * from.sizes.stored_heads / heads * channels * sizes.rows;
        let context = Context {
            keys: from.keys.add(stored),
            values: from.values.add(stored),
            sizes,
        };
        let (at, n) = (first * d + head * channels, some.min(rows - first));
        let (q, none) = (q.add(at), std::ptr::null());
        attend(q, context, scale, none, q, d, n, 1, scratch);
    });

    let to = Shared::new(context(layer));
    share(threads, jobs, small, |j, scratch| {
        let (reading, block, x, read) = shared.get();
        let (at, n) = (j * part, size(j));
        let x = x.add(at * d);
        reading.finish(x, read.add(at * d), n, scratch);
        block.store(x, first + at, n, None, to.get(), scratch);
    });
}
