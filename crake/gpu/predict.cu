// Kumo-Tabular's predict of few rows, in float32 and in one kernel: see predict.py, which
// launches it and defines the names in capitals that are not defined here.
//
// A row has next to nothing to compute, and what takes time is to wait: 5 microseconds and
// more for every kernel's launch and start, 0.4 for a number to come from memory. So this is
// a single kernel, whose blocks stay on the GPU's processors, share every step of the
// network, and wait for each other after it, which takes 1 microsecond. In that time the
// weights of the next step are on their way already.

#define CHANNELS (WIDTH / HEADS)
#define ROW_WIDTH (ROW_HEADS * ROW_CHANNELS)
#define SHARING (ROW_HEADS / STORED_HEADS)
#define WARPS (THREADS / 32)
#define READOUTS 4
#define SHIFTS 3
#define FREQUENCIES 32
#define GATE 64
#define HEAD_EPS 1e-6f
#define NORM_EPS 1.1920929e-07f
#define SUMS 4096
#define BATCH 4       // Loads of weights that a thread waits for at once.
#define READY 8       // Loads it asks for before a step begins,
#define KEYS_AHEAD 2  // and keys before their attention.
// Of a single row: more read each weight once, and fewer spread over more blocks.
#define TOKENS_AT_ONCE (WIDTH / 64)

#ifndef INFINITY
#define INFINITY __int_as_float(0x7f800000)
#endif
#define FOR(i, n) for (int i = 0; i < (n); ++i)
#define UNROLL _Pragma("unroll")
#define SYNC __syncthreads()
#define INLINE __device__ __forceinline__
// Once in the code, which must be small: what a processor has not run before, or not lately,
// it waits for as for any memory.
#define ONCE __device__ __noinline__

typedef unsigned short half;  // 16 bits, of which 11 are significant.

struct Linear { const float *weight, *bias; };  // [out, in], as in PyTorch.

struct Column {
  Linear query, out;
  const float *norm;
  const half *keys, *values;  // [passes, columns, POINTS, HEADS, CHANNELS]
};

struct Row {
  Linear gate_up, gate_down, out;
  const float *head_scale;
};

struct Layer {
  const float *head_scale;
  const half *keys, *values;  // [passes, context, STORED_HEADS, ROW_CHANNELS]
};

// What the blocks do between two times that they wait for each other. A step computes
// y = f(x / rms(x) * norm @ weight + bias) + x.
enum Kind { STEP, COLUMNS, ACROSS, GATHER, ROWS };
enum Option { NORMED = 1, ACTIVATED = 2, SHARES = 4 };
enum Which { CELLS, TOKENS, READ, LINES };

struct Work {
  int kind, layer;
  int options, which;    // For which vectors: some of every row's tokens, or the rows.
  int in, out;           // Channels
  int x, y, residual;    // Places in Args::memory. No residual is -1.
  int unused;
  Linear linear;
  const float *norm;     // Ones if there is none, or the weights have it already.
};

// Of the memory in which blocks tell each other what they computed. An item is a row of a pass.
enum Place {
  STATE,     // [items, tokens, WIDTH]
  TRIPLES,   // [items, tokens, 3, WIDTH]: queries, keys and values
  WIDE,      // [items, tokens, 2 * WIDTH]
  SUMMANDS,  // [items, tokens, HEADS, WIDTH]: what each head adds to a token
  ROW,       // [items, READOUTS, WIDTH]
  NEXT_ROW, QUERIES, ATTENDED,  // [items, ROW_WIDTH]
  WIDE_ROW,  // [items, 2 * ROW_WIDTH]
  PARTIAL,   // [passes * groups, STORED_HEADS, chunks, VECTORS, ROW_CHANNELS + 2]
  ANSWER,    // [items, OUTPUTS]
  PLACES
};

struct Args {
  int passes, rows, columns;  // Of the rows that ask.
  int context;                // How many rows they read, in each pass.
  int groups;                 // Into which the rows of a pass that ask are split,
  int chunks, each;           // and those they read, with how many in each chunk.
  int works;
  float log_tokens, log_context;
  const Work *program;
  const float *x;             // [passes, rows, columns]
  const float *means;         // [passes, columns]
  const unsigned char *categorical; // [passes, columns]
  int *counters;              // [1 + passes * groups * STORED_HEADS], all 0 before
  const float *turns;         // [tokens, 2, CHANNELS / 2]: cosines and sines
  const float *readout_token, *number_frequencies, *category_frequencies;
  Linear number, category;
  const float *missing;       // [WIDTH, SHIFTS]
  const float *readout_norm;
  float *memory[PLACES];
  Column column_layers[LAYERS];
  Row row_layers[LAYERS];
  Layer layers[ROW_LAYERS];
};

INLINE float wide(unsigned h) {
  float f;
  asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"((half)h));
  return f;
}

INLINE int least(int a, int b) { return a < b ? a : b; }
INLINE int most(int a, int b) { return a > b ? a : b; }

ONCE float gelu(float x) { return 0.5f * x * erfcf(-0.70710678118654752f * x); }

// The sum over neighbouring threads, so many of them as a power of 2 up to a warp.
INLINE float over(int threads, float x) {
  const unsigned mask = threads == 32 ? ~0u : ((1u << threads) - 1) << (threadIdx.x & 31 & -threads);
  for (int d = 1; d < threads; d *= 2) x += __shfl_xor_sync(mask, x, d);
  return x;
}

INLINE float most_of_warp(float x) {
  UNROLL for (int d = 1; d < 32; d *= 2) x = fmaxf(x, __shfl_xor_sync(~0u, x, d));
  return x;
}

template <int COUNT, int VECTORS> struct Shared {
  float sums[SUMS], squares[COUNT][WARPS];
  float q[VECTORS][ROW_CHANNELS], top[VECTORS], total[VECTORS];
  float highest[VECTORS][WARPS], weight[VECTORS][WARPS], parts[VECTORS][WARPS][ROW_CHANNELS];
  float logits[LOGITS];
  float x[SHIFTS * 2 * FREQUENCIES];
  int last;
};

// Blocks tell each other that they have done a work, and wait for the others: after it they
// see what those wrote. In between they get ready for the next.
INLINE void arrive(int *arrived) {
  SYNC;
  if (!threadIdx.x) asm volatile("red.release.gpu.global.add.u32 [%0], 1;" ::"l"(arrived));
}

INLINE void await(int *arrived, int times) {
  if (!threadIdx.x) {
    int now;
    do asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(now) : "l"(arrived));
    while (now < times * BLOCKS);
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(now) : "l"(arrived));
  }
  SYNC;
}

// For what is never negative and below 2^21. The hardware has no division of integers.
INLINE int divide(int a, int b) { return (int)((a + 0.5f) * (1.0f / b)); }
INLINE int divide_up(int a, int b) { return divide(a + b - 1, b); }

// All threads together ask for memory to come close, where it takes half of the time to read.
template <class T> INLINE void bring(const T *from, long long count) {
  constexpr int line = 128 / sizeof(T);
  const long long i = blockIdx.x * THREADS + threadIdx.x;
  if (from && i * line < count) asm volatile("prefetch.global.L2 [%0];" ::"l"(from + i * line));
}

// The weights of a product: `outs` rows, `stride` numbers apart, of `lines`, a power of 2,
// times 32 numbers. A warp has a run of lines, of which there may be less for the last ones.
struct Weights {
  const float *from;
  int stride, outs, lines, shift;
  int first, end;      // Of the warp's lines
  int parts, run;      // Of how many sums an output is the sum

  INLINE Weights() {}
  INLINE Weights(const float *from, int stride, int outs, int lines)
      : from(from), stride(stride), outs(outs), lines(lines) {
    shift = 31 - __clz(lines);
    const int all = outs * lines, each = (all + WARPS - 1) / WARPS;
    // Of whole outputs, or else a power of 2.
    run = each > lines / 2 ? ((each + lines - 1) >> shift) << shift
                           : each <= 1 ? 1 : 1 << (32 - __clz(each - 1));
    first = threadIdx.x / 32 * run;
    end = least(first + run, all);
    parts = most(1, lines / run);
  }

  // One of the warp's lines, the thread's number of it, and 0 behind the last.
  INLINE float load(int i) const {
    const int k = first + i;
    // Not by a branch, behind which the next load would wait for this one.
    const int at = k < end ? (k >> shift) * stride + (k & (lines - 1)) * 32 : 0;
    const float weight = from[at + (threadIdx.x & 31)];
    return k < end ? weight : 0.0f;
  }
};

// Sums over a warp, all at once, since each is a chain of waits.
template <int N> INLINE void over_warp(float (&x)[N]) {
  UNROLL for (int d = 1; d < 32; d *= 2) UNROLL FOR(i, N) x[i] += __shfl_xor_sync(~0u, x[i], d);
}

// COUNT vectors, times `norm`. If there are `summands`, these are still to be added.
template <int COUNT> struct Vectors {
  const float *x[COUNT], *summands[COUNT], *norm;
};

// The products of weights and vectors: for every output and vector, in turn, `parts` sums.
// These are of the next N of a warp's lines, whose weights are in w. All that is to be loaded
// is asked for before the first of it is awaited.
template <int N, bool SUMMED, int COUNT>
INLINE void multiply(const Weights &a, const float *w, const Vectors<COUNT> &x, int i,
                     float (&sum)[COUNT], float *sums) {
  const int lane = threadIdx.x & 31, k = a.first + i;
  float v[COUNT][N], more[COUNT][N][HEADS], by[N];
  UNROLL FOR(j, N) {
    const int at = (k + j & (a.lines - 1)) * 32 + lane;
    by[j] = x.norm[at];
    UNROLL FOR(c, COUNT) {
      v[c][j] = x.x[c][at];
      if (SUMMED) UNROLL FOR(h, HEADS) more[c][j][h] = x.summands[c][h * WIDTH + at];
    }
  }
  UNROLL FOR(j, N) UNROLL FOR(c, COUNT) {
    if (SUMMED) UNROLL FOR(h, HEADS) v[c][j] += more[c][j][h];
    v[c][j] *= by[j] * w[j];
  }
  UNROLL FOR(b, N / BATCH) {
    // Of one output, since a batch, its lines and a run are powers of 2.
    const int first = b * BATCH, now = k + first;
    UNROLL FOR(c, COUNT) UNROLL FOR(j, BATCH) sum[c] += v[c][first + j];
    if ((now + BATCH & (a.lines - 1)) && i + first + BATCH < a.run) continue;
    over_warp(sum);
    if (now < a.end && !lane) UNROLL FOR(c, COUNT)
      sums[((now >> a.shift) * COUNT + c) * a.parts + (now & (a.lines - 1)) / a.run] = sum[c];
    UNROLL FOR(c, COUNT) sum[c] = 0;
  }
}

template <bool SUMMED, int COUNT>
INLINE void multiply(const Weights &a, const float *ready, const Vectors<COUNT> &x, float *sums) {
  float sum[COUNT];
  UNROLL FOR(c, COUNT) sum[c] = 0;
  multiply<READY, SUMMED>(a, ready, x, 0, sum, sums);
  for (int i = READY; i < a.run; i += READY) {
    float w[READY];
    UNROLL FOR(j, READY) w[j] = a.load(i + j);
    multiply<READY, SUMMED>(a, w, x, i, sum, sums);
  }
}

INLINE float add_up(const float *sums, int parts) {
  float sum = 0;
  FOR(p, parts) sum += sums[p];
  return sum;
}

// For outputs of at most 2 lines: out = x @ weight + bias, where x and out are of the block.
template <class S>
ONCE void small_product(const float *weight, int stride, int outs, int lines, const float *bias,
                        const float *x, float *out, S &s) {
  const int t = threadIdx.x, lane = t & 31, all = outs * lines;
  float b = 0;
  if (t < outs && bias) b = bias[t];
  for (int k = t / 32; k < all; k += BATCH * WARPS) {
    float sum[BATCH];
    UNROLL FOR(j, BATCH) {
      const int i = least(k + j * WARPS, all - 1);
      sum[j] = weight[i / lines * stride + i % lines * 32 + lane] * x[i % lines * 32 + lane];
    }
    over_warp(sum);
    if (!lane) UNROLL FOR(j, BATCH) if (k + j * WARPS < all) s.sums[k + j * WARPS] = sum[j];
  }
  SYNC;
  if (t < outs) out[t] = b + s.sums[t * lines] + (lines > 1 ? s.sums[t * lines + 1] : 0.0f);
}

// A step's work, and all that a block reads for its first job but what others are still
// computing: that is on its way while the blocks wait for each other.
template <int COUNT> struct Step {
  int per, tokens, first_token;   // The first and next `per` tokens of every item.
  int count, groups, slices, each;
  // Of a job
  int first, begin;
  Weights weights;
  float w[READY];
  // Of the first outputs, one for each thread
  float bias, residual;
  float *y;

  INLINE size_t at(int i) const {
    const int item = divide(i, per);
    return (size_t)item * tokens + first_token + i - item * per;
  }

  // Of the job's outputs and vectors, the u-th.
  INLINE bool is_mine(int u) const {
    return u < weights.outs * COUNT && first + u % COUNT < count;
  }

  INLINE void prepare_output(const Args &a, const Work &work, int u) {
    bias = residual = 0;
    if (!is_mine(u)) return;
    const int o = begin + u / COUNT;
    const size_t i = at(first + u % COUNT), to = i * work.out + o;
    y = a.memory[work.y] + to;
    bias = work.linear.bias[o];
    if (work.residual < 0) return;
    residual = a.memory[work.residual][to];
    if (work.options & SHARES)
      UNROLL FOR(h, HEADS) residual += a.memory[SUMMANDS][(i * HEADS + h) * work.out + o];
  }

  INLINE void prepare(const Args &a, const Work &work, int job) {
    const int group = divide(job, slices);
    first = group * COUNT;
    begin = least((job - group * slices) * each, work.out);
    // None are left for some blocks if the split is uneven.
    const int outs = job < groups * slices ? least(each, work.out - begin) : 0;
    if (!outs) begin = 0;  // Since it loads some weights all the same.
    weights = Weights(work.linear.weight + (size_t)begin * work.in, work.in, outs, work.in / 32);
    UNROLL FOR(j, READY) w[j] = weights.load(j);
    prepare_output(a, work, threadIdx.x);
  }

  INLINE void prepare(const Args &a, const Work &work) {
    const int items = a.passes * a.rows;
    tokens = work.which == LINES ? 1 : READOUTS + a.columns;
    first_token = work.which == CELLS ? READOUTS : 0;
    per = work.which == READ ? READOUTS : tokens - first_token;
    count = items * per;
    groups = (count + COUNT - 1) / COUNT;
    // A slice has a sum of every output and vector, unless it has fewer outputs than warps.
    const int least_slices = (work.out * COUNT + SUMS - 1) / SUMS;
    slices = most(least(divide(BLOCKS, groups), work.out / 2), least_slices);
    each = divide_up(work.out, slices);
    prepare(a, work, blockIdx.x);
  }

  template <class S> INLINE void run(const Args &a, const Work &work, S &s) {
    const int t = threadIdx.x, lane = t & 31, warp = t / 32;
    const bool normed = work.options & NORMED;
    const bool summed = work.options & SHARES && work.residual < 0;
    for (int job = blockIdx.x; job < groups * slices; job += BLOCKS) {
      if (job >= BLOCKS) prepare(a, work, job);
      if (!weights.outs) continue;
      Vectors<COUNT> x;
      x.norm = work.norm;
      UNROLL FOR(c, COUNT) {
        // The last group may have a vector more than once, and writes it once.
        const size_t i = at(least(first + c, count - 1));
        x.x[c] = a.memory[work.x] + i * work.in;
        x.summands[c] = a.memory[SUMMANDS] + i * HEADS * WIDTH;
      }
      if (normed) {
        float squares[COUNT];
        UNROLL FOR(c, COUNT) {
          squares[c] = 0;
          for (int d = t; d < work.in; d += THREADS) {
            float v = x.x[c][d];
            if (summed) {
              float more[HEADS];
              UNROLL FOR(h, HEADS) more[h] = x.summands[c][h * WIDTH + d];
              UNROLL FOR(h, HEADS) v += more[h];
            }
            squares[c] += v * v;
          }
        }
        over_warp(squares);
        if (!lane) UNROLL FOR(c, COUNT) s.squares[c][warp] = squares[c];
      }
      if (summed) multiply<true>(weights, w, x, s.sums);
      else multiply<false>(weights, w, x, s.sums);
      SYNC;
      for (int u = t; u < weights.outs * COUNT; u += THREADS) {
        if (u >= THREADS) prepare_output(a, work, u);
        if (!is_mine(u)) continue;
        float sum = add_up(s.sums + u * weights.parts, weights.parts);
        if (normed) {
          float squares = 0;
          UNROLL FOR(i, WARPS) squares += s.squares[u % COUNT][i];
          sum *= rsqrtf(squares / work.in + NORM_EPS);
        }
        sum += bias;
        if (work.options & ACTIVATED) sum = gelu(sum);
        *y = sum + residual;
      }
      SYNC;
    }
  }
};

INLINE void load_8(const float *from, float *to) {
  const float4 a = ((const float4 *)from)[0], b = ((const float4 *)from)[1];
  to[0] = a.x; to[1] = a.y; to[2] = a.z; to[3] = a.w;
  to[4] = b.x; to[5] = b.y; to[6] = b.z; to[7] = b.w;
}

// Numbers as they are in memory, which take half of the registers while others are awaited.
template <class T> struct Eight;
template <> struct Eight<float> {
  float4 a, b;
  INLINE void load(const float *from) { a = ((const float4 *)from)[0]; b = ((const float4 *)from)[1]; }
  INLINE void unpack(float *to) const {
    to[0] = a.x; to[1] = a.y; to[2] = a.z; to[3] = a.w;
    to[4] = b.x; to[5] = b.y; to[6] = b.z; to[7] = b.w;
  }
};
template <> struct Eight<half> {
  uint4 a;
  INLINE void load(const half *from) { a = *(const uint4 *)from; }
  INLINE void unpack(float *to) const {
    to[0] = wide(a.x); to[1] = wide(a.x >> 16); to[2] = wide(a.y); to[3] = wide(a.y >> 16);
    to[4] = wide(a.z); to[5] = wide(a.z >> 16); to[6] = wide(a.w); to[7] = wide(a.w >> 16);
  }
};
template <class T> struct Four;
template <> struct Four<float> {
  float4 a;
  INLINE void load(const float *from) { a = *(const float4 *)from; }
  INLINE void unpack(float *to) const { to[0] = a.x; to[1] = a.y; to[2] = a.z; to[3] = a.w; }
};
template <> struct Four<half> {
  uint2 a;
  INLINE void load(const half *from) { a = *(const uint2 *)from; }
  INLINE void unpack(float *to) const {
    to[0] = wide(a.x); to[1] = wide(a.x >> 16); to[2] = wide(a.y); to[3] = wide(a.y >> 16);
  }
};

// Queries that read `count` keys and values of `size` numbers, `stride` numbers apart. If
// TURNED, the keys are turned, and divided by their rms, first.
template <int KEYS, int VALUES, bool TURNED, class T> struct Reading {
  const T *keys, *values;
  int stride, count, size;
  // A thread has 16 numbers of some of the keys, whose two halves are turned together, and 4
  // of some of the values. The first are asked for in advance.
  int low, high;
  Eight<T> k[KEYS][2];
  Four<T> v[VALUES];

  INLINE void ask_keys(int from) {
    UNROLL FOR(j, KEYS) {
      const T *key = keys + (size_t)least(from + j * (THREADS * 16 / size), count - 1) * stride;
      k[j][0].load(key + low);
      k[j][1].load(key + high);
    }
  }
  INLINE void ask_values(int from) {
    const T *value = values + threadIdx.x % (size / 4) * 4;
    UNROLL FOR(j, VALUES)
      v[j].load(value + (size_t)least(from + j * (THREADS * 4 / size), count - 1) * stride);
  }

  INLINE void prepare(const T *keys, const T *values, int stride, int count, int size) {
    this->keys = keys; this->values = values;
    this->stride = stride; this->count = count; this->size = size;
    const int part = threadIdx.x % (size / 16);
    low = TURNED ? part * 8 : part * 16;
    high = TURNED ? size / 2 + low : low + 8;
    ask_keys(threadIdx.x / (size / 16));
    ask_values(threadIdx.x / (size / 4));
  }

  // Leaves in s, for each of VECTORS queries s.q, the largest logit, the sum of
  // exp(logit - largest), and the values' sum weighted by that, in parts for `value`.
  template <int VECTORS, class S> INLINE void run(const float *turns, S &s) {
    constexpr int limit = LOGITS / VECTORS;
    const int t = threadIdx.x, lane = t & 31, warp = t / 32, team = size / 16;
    float top[VECTORS], total[VECTORS];
    UNROLL FOR(m, VECTORS) { top[m] = -INFINITY; total[m] = 0; }
    float q[VECTORS == 1 ? 1 : VECTORS][16];
    const bool kept = VECTORS == 1;
    if (kept) { load_8(s.q[0] + low, q[0]); load_8(s.q[0] + high, q[0] + 8); }
    for (int from = t / team; from < count; from += KEYS * (THREADS / team)) {
      if (from >= KEYS * (THREADS / team)) ask_keys(from);
      UNROLL FOR(j, KEYS) {
        const int r = from + j * (THREADS / team);
        if (r >= count) break;
        float key[16], by = 1;
        k[j][0].unpack(key);
        k[j][1].unpack(key + 8);
        if (TURNED) {
          float turn[16], squares = 0;
          load_8(turns + (size_t)r * size + low, turn);
          load_8(turns + (size_t)r * size + high, turn + 8);
          UNROLL FOR(i, 8) {
            const float a = key[i], b = key[8 + i];
            key[i] = a * turn[i] - b * turn[8 + i];
            key[8 + i] = b * turn[i] + a * turn[8 + i];
            squares += a * a + b * b;
          }
          by = rsqrtf(over(team, squares) / size + HEAD_EPS);
        }
        UNROLL FOR(m, VECTORS) {
          float own[16], sum = 0;
          if (!kept) { load_8(s.q[m] + low, own); load_8(s.q[m] + high, own + 8); }
          UNROLL FOR(i, 16) sum += key[i] * (kept ? q[0][i] : own[i]);
          sum = over(team, sum) * by;
          if (t % team == 0) s.logits[m * limit + r] = sum;
          top[m] = fmaxf(top[m], sum);
        }
      }
    }
    UNROLL FOR(m, VECTORS) {
      top[m] = most_of_warp(top[m]);
      if (!lane) s.highest[m][warp] = top[m];
    }
    SYNC;
    UNROLL FOR(m, VECTORS) UNROLL FOR(i, WARPS) top[m] = fmaxf(top[m], s.highest[m][i]);
    for (int r = t; r < count; r += THREADS) {
      UNROLL FOR(m, VECTORS) {
        float &logit = s.logits[m * limit + r];
        logit = expf(logit - top[m]);
        total[m] += logit;
      }
    }
    over_warp(total);
    if (!lane) UNROLL FOR(m, VECTORS) s.weight[m][warp] = total[m];
    if (t < VECTORS) s.top[t] = top[t % VECTORS];
    SYNC;
    if (t < VECTORS) {
      float sum = 0;
      UNROLL FOR(i, WARPS) sum += s.weight[t][i];
      s.total[t] = sum;
    }
    const int sharing = size / 4;
    float sum[VECTORS][4];
    UNROLL FOR(m, VECTORS) UNROLL FOR(i, 4) sum[m][i] = 0;
    for (int from = t / sharing; from < count; from += VALUES * (THREADS / sharing)) {
      if (from >= VALUES * (THREADS / sharing)) ask_values(from);
      UNROLL FOR(j, VALUES) {
        const int r = from + j * (THREADS / sharing);
        if (r >= count) break;
        float value[4];
        v[j].unpack(value);
        UNROLL FOR(m, VECTORS) {
          const float weight = s.logits[m * limit + r];
          UNROLL FOR(i, 4) sum[m][i] += weight * value[i];
        }
      }
    }
    // The threads of a warp that have the same numbers of others' values.
    UNROLL FOR(m, VECTORS) UNROLL FOR(i, 4) {
      if (sharing <= 16) sum[m][i] += __shfl_xor_sync(~0u, sum[m][i], 16);
      if (sharing <= 8) sum[m][i] += __shfl_xor_sync(~0u, sum[m][i], 8);
      if (lane < sharing) s.parts[m][warp][lane * 4 + i] = sum[m][i];
    }
    SYNC;
  }

  template <class S> static INLINE float value(S &s, int m, int d) {
    float sum = 0;
    UNROLL FOR(i, WARPS) sum += s.parts[m][i][d];
    return sum;
  }
};

// Divides a head, of which each of the first threads has a number q, by its rms, multiplies it,
// and puts it in s.q[0] too.
template <class S> INLINE float norm_head(float q, float by, S &s) {
  const int t = threadIdx.x;
  float squares[1] = {q * q};
  over_warp(squares);
  if (!(t & 31)) s.squares[0][t / 32] = squares[0];
  SYNC;
  const float all = s.squares[0][0] + (CHANNELS == 64 ? s.squares[0][1] : 0.0f);
  q *= rsqrtf(all / CHANNELS + HEAD_EPS) * by;
  if (t < CHANNELS) s.q[0][t] = q;
  SYNC;
  return q;
}

// A head's share of what the layer adds to a token, by the head's part of the weights. The
// bias goes with the first head.
template <class R, class S>
INLINE void add_head(R &reading, const float *turns, Linear out, int head, float *to, S &s) {
  const int t = threadIdx.x;
  reading.template run<1>(turns, s);
  if (t < CHANNELS) s.q[0][t] = R::value(s, 0, t) / s.total[0];
  SYNC;
  small_product(out.weight + head * CHANNELS, WIDTH, WIDTH, CHANNELS / 32,
                head ? 0 : out.bias, s.q[0], to, s);
  SYNC;  // Since a block's next job has other sums.
}

template <class S> INLINE void embed(const Args &a, S &s) {
  const int t = threadIdx.x, items = a.passes * a.rows, tokens = READOUTS + a.columns;
  // Every readout token is the same in all rows.
  for (int i = blockIdx.x; i < items; i += BLOCKS)
    for (int d = t; d < READOUTS * WIDTH; d += THREADS)
      a.memory[STATE][(size_t)i * tokens * WIDTH + d] = a.readout_token[d];

  constexpr int LINES = SHIFTS * 2;
  const int cells = items * a.columns;
  const int slices = most(1, least(BLOCKS / cells, WIDTH / 4)), each = (WIDTH + slices - 1) / slices;
  for (int job = blockIdx.x; job < cells * slices; job += BLOCKS) {
    const int cell = job / slices, item = cell / a.columns, own = cell % a.columns;
    const int begin = job % slices * each, outs = least(each, WIDTH - begin);
    if (outs <= 0) continue;
    const int pass = item / a.rows;
    int category[SHIFTS], missing[SHIFTS];
    float x[SHIFTS];
    UNROLL FOR(g, SHIFTS) {
      const int column = (own + (g == 2 ? 3 : g)) % a.columns;
      x[g] = a.x[(size_t)item * a.columns + column];
      missing[g] = isnan(x[g]);
      if (missing[g]) x[g] = a.means[pass * a.columns + column];
      category[g] = a.categorical[pass * a.columns + column];
    }
    if (t < SHIFTS * FREQUENCIES) {
      const int g = t / FREQUENCIES, f = t % FREQUENCIES;
      const float angle = x[g] * (category[g] ? a.category_frequencies : a.number_frequencies)[t];
      s.x[g * 64 + f] = sinf(angle);
      s.x[g * 64 + 32 + f] = cosf(angle);
    }
    // Threads for an output's inputs, of which there are 192.
    SYNC;
    for (int k = t / 32; k < outs * LINES; k += WARPS) {
      const float *weight = category[k % LINES / 2] ? a.category.weight : a.number.weight;
      weight += (begin + k / LINES) * 64 + k % 2 * 32;
      const float sum = over(32, weight[t & 31] * s.x[k % LINES * 32 + (t & 31)]);
      if (!(t & 31)) s.sums[k] = sum;
    }
    SYNC;
    if (t < outs) {
      const int o = begin + t;
      float sum = 0;
      UNROLL FOR(k, LINES) sum += s.sums[t * LINES + k];
      UNROLL FOR(g, SHIFTS) {
        sum += (category[g] ? a.category.bias : a.number.bias)[o];
        if (missing[g]) sum += a.missing[o * SHIFTS + g];
      }
      a.memory[STATE][((size_t)item * tokens + READOUTS + own) * WIDTH + o] = sum;
    }
    SYNC;
  }
}

#define PER_ROOT (CHANNELS == 64 ? 0.125f : 0.17677669529663687f)

// Each head of every cell reads its column's points.
template <class S> INLINE void columns(const Args &a, const Column &l, S &s) {
  const int t = threadIdx.x, tokens = READOUTS + a.columns;
  const int jobs = a.passes * a.rows * a.columns * HEADS;
  for (int job = blockIdx.x; job < jobs; job += BLOCKS) {
    const int head = job % HEADS, cell = job / HEADS, item = divide(cell, a.columns);
    const int own = cell - item * a.columns, pass = divide(item, a.rows);
    const size_t token = (size_t)item * tokens + READOUTS + own;
    const size_t at = (size_t)(pass * a.columns + own) * POINTS * WIDTH + head * CHANNELS;
    Reading<KEYS_AHEAD, 4, false, half> reading;
    reading.prepare(l.keys + at, l.values + at, WIDTH, POINTS, CHANNELS);
    const Weights weights(l.query.weight + head * CHANNELS * WIDTH, WIDTH, CHANNELS, WIDTH / 32);
    float w[READY];
    UNROLL FOR(j, READY) w[j] = weights.load(j);
    const float bias = l.query.bias[head * CHANNELS + t % CHANNELS];
    const float *x = a.memory[STATE] + token * WIDTH;
    float squares[1];
    squares[0] = t < WIDTH ? x[t] : 0.0f;
    squares[0] *= squares[0];
    over_warp(squares);
    if (!(t & 31)) s.squares[0][t / 32] = squares[0];
    const Vectors<1> state = {{x}, {0}, l.norm};
    multiply<false>(weights, w, state, s.sums);
    SYNC;
    float q = 0;
    if (t < CHANNELS) {
      float sum = 0;
      UNROLL FOR(i, WARPS) sum += s.squares[0][i];
      q = add_up(s.sums + t * weights.parts, weights.parts) * rsqrtf(sum / WIDTH + NORM_EPS) + bias;
    }
    SYNC;  // Or the next norm's sums could replace this one's before all have read them.
    norm_head(q, PER_ROOT, s);
    add_head(reading, 0, l.out, head, a.memory[SUMMANDS] + (token * HEADS + head) * WIDTH, s);
  }
}

// Each head of the first `asking` tokens of every row reads all of the row's.
template <class S> INLINE void across(const Args &a, const Row &l, int asking, S &s) {
  const int t = threadIdx.x, tokens = READOUTS + a.columns, half_size = CHANNELS / 2;
  for (int job = blockIdx.x; job < a.passes * a.rows * asking * HEADS; job += BLOCKS) {
    const int head = job % HEADS, item = divide(job / HEADS, asking), own = job / HEADS - item * asking;
    const float *triples = a.memory[TRIPLES] + (size_t)item * tokens * 3 * WIDTH + head * CHANNELS;
    Reading<1, 4, true, float> reading;
    reading.prepare(triples + WIDTH, triples + 2 * WIDTH, 3 * WIDTH, tokens, CHANNELS);
    float q = 0;
    if (t < CHANNELS) {
      const float *from = triples + own * 3 * WIDTH, *turn = a.turns + own * CHANNELS;
      const int d = t % half_size;
      const float u = from[d], v = from[half_size + d], cos = turn[d], sin = turn[half_size + d];
      q = t < half_size ? u * cos - v * sin : v * cos + u * sin;
    }
    q = norm_head(q, 1, s);
    small_product(l.gate_up.weight, CHANNELS, GATE, CHANNELS / 32, l.gate_up.bias, s.q[0], s.x, s);
    if (t < GATE) s.x[t] = gelu(s.x[t]);
    SYNC;
    small_product(l.gate_down.weight, GATE, CHANNELS, GATE / 32, l.gate_down.bias, s.x, s.q[0], s);
    if (t < CHANNELS)
      s.q[0][t] = q * (1 + tanhf(s.q[0][t])) * a.log_tokens * l.head_scale[head] * PER_ROOT;
    SYNC;
    const size_t token = (size_t)item * tokens + own;
    add_head(reading, a.turns, l.out, head, a.memory[SUMMANDS] + (token * HEADS + head) * WIDTH, s);
  }
}

INLINE void gather(const Args &a) {
  const int t = threadIdx.x, tokens = READOUTS + a.columns;
  static_assert(WIDTH <= THREADS, "");
  for (int job = blockIdx.x; job < a.passes * a.rows * READOUTS; job += BLOCKS) {
    const int item = job / READOUTS, token = job % READOUTS;
    __shared__ float sums[WARPS];
    const float v = t < WIDTH ? a.memory[STATE][((size_t)item * tokens + token) * WIDTH + t] : 0;
    const float norm = a.readout_norm[t % WIDTH];
    const float squares = over(32, v * v);
    if (!(t & 31)) sums[t / 32] = squares;
    SYNC;
    const float by = rsqrtf(over(WARPS, sums[t % WARPS]) / WIDTH + NORM_EPS);
    if (t < WIDTH) a.memory[ROW][((size_t)item * READOUTS + token) * WIDTH + t] = v * by * norm;
    SYNC;
  }
}

// VECTORS queries read one chunk of one head's keys and values. The last block to finish
// among the chunks joins them.
template <int COUNT, int VECTORS>
INLINE void rows(const Args &a, const Layer &l, Shared<COUNT, VECTORS> &s) {
  constexpr int size = ROW_CHANNELS, line = size + 2, together = VECTORS / SHARING;
  const int t = threadIdx.x;
  const size_t stride = STORED_HEADS * size;
  for (int job = blockIdx.x; job < a.passes * a.groups * STORED_HEADS * a.chunks; job += BLOCKS) {
    const int whole = divide(job, a.chunks), chunk = job - whole * a.chunks;
    const int head = whole % STORED_HEADS, asks = whole / STORED_HEADS;
    const int pass = divide(asks, a.groups), group = asks - pass * a.groups;
    const int first = chunk * a.each, count = least(a.each, a.context - first);
    const size_t base = ((size_t)pass * a.context + first) * stride + head * size;
    // Which head of which row that asks: the last group may have some more than once.
    auto place = [=](int m) {
      const int item = pass * a.rows + least(group * together + m / SHARING, a.rows - 1);
      return ((size_t)item * ROW_HEADS + head * SHARING + m % SHARING) * size;
    };
    Reading<KEYS_AHEAD, 8, false, half> reading;
    reading.prepare(l.keys + base, l.values + base, stride, count, size);
    if (t < VECTORS * 4 || t < 32) {
      const int m = t / 4 % VECTORS, part = t % 4;
      const float4 *from = (const float4 *)(a.memory[QUERIES] + place(m)) + part * 4;
      const float scale = l.head_scale[head * SHARING + m % SHARING];
      float4 v[4];
      float sum = 0;
      UNROLL FOR(d, 4) v[d] = from[d];
      UNROLL FOR(d, 4) sum += v[d].x * v[d].x + v[d].y * v[d].y + v[d].z * v[d].z + v[d].w * v[d].w;
      const float by = rsqrtf(over(4, sum) / size + HEAD_EPS) * a.log_context * scale * 0.125f;
      if (t < VECTORS * 4) UNROLL FOR(d, 4)
        ((float4 *)s.q[m])[part * 4 + d] = make_float4(v[d].x * by, v[d].y * by, v[d].z * by, v[d].w * by);
    }
    SYNC;
    reading.template run<VECTORS>(0, s);

    float *partial = a.memory[PARTIAL] + (size_t)whole * a.chunks * VECTORS * line;
    for (int i = t; i < VECTORS * size; i += THREADS) {
      const int m = i / size, e = i % size;
      const float sum = reading.value(s, m, e);
      if (a.chunks == 1) {
        a.memory[ATTENDED][place(m) + e] = sum / s.total[m];
        continue;
      }
      float *to = partial + (chunk * VECTORS + m) * line;
      to[e] = sum;
      if (!e) { to[size] = s.top[m]; to[size + 1] = s.total[m]; }
    }
    SYNC;
    if (a.chunks == 1) continue;
    if (!t) {
      int before;
      asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                   : "=r"(before) : "l"(a.counters + 1 + whole));
      s.last = before == a.chunks - 1;
      if (s.last) a.counters[1 + whole] = 0;
    }
    SYNC;
    if (s.last) {
      // The chunks' largest logits and sums first, for all threads.
      for (int i = t; i < VECTORS * a.chunks; i += THREADS) {
        s.logits[2 * i] = partial[i * line + size];
        s.logits[2 * i + 1] = partial[i * line + size + 1];
      }
      SYNC;
      for (int i = t; i < VECTORS * size; i += THREADS) {
        const int m = i / size, e = i % size;
        float highest = -INFINITY, sum = 0, weight = 0;
        FOR(c, a.chunks) highest = fmaxf(highest, s.logits[2 * (c * VECTORS + m)]);
        const float *from = partial + m * line + e;
#pragma unroll 8
        FOR(c, a.chunks) {
          const float share = expf(s.logits[2 * (c * VECTORS + m)] - highest);
          weight += share * s.logits[2 * (c * VECTORS + m) + 1];
          sum += share * from[c * VECTORS * line];
        }
        a.memory[ATTENDED][place(m) + e] = sum / weight;
      }
    }
    SYNC;
  }
}

INLINE void bring_work(const Args &a, const Work &work) {
  const int width = WIDTH;
  if (work.kind == STEP) {
    bring(work.linear.weight, work.in * work.out);
  } else if (work.kind == COLUMNS) {
    const Column &l = a.column_layers[work.layer];
    const long long count = (long long)a.passes * a.columns * POINTS * WIDTH;
    bring(l.keys, count);
    bring(l.values, count);
    bring(l.query.weight, width * width);
    bring(l.out.weight, width * width);
  } else if (work.kind == ACROSS) {
    bring(a.row_layers[work.layer].out.weight, width * width);
  } else if (work.kind == ROWS) {
    const long long count = (long long)a.passes * a.context * STORED_HEADS * ROW_CHANNELS;
    if (count > 1 << 20) return;
    bring(a.layers[work.layer].keys, count);
    bring(a.layers[work.layer].values, count);
  }
}

template <int COUNT, int VECTORS> INLINE void predict(const Args &a) {
  typedef Shared<COUNT, VECTORS> S;
  static_assert(sizeof(S) <= SHARED_BYTES, "too much for a block");
  extern __shared__ float memory[];
  S &s = *(S *)memory;
  Step<COUNT> step;
  bring_work(a, a.program[0]);
  bring_work(a, a.program[1]);
  bring_work(a, a.program[2]);
  embed(a, s);
  Work work = a.program[0];
  FOR(i, a.works) {
    arrive(a.counters);
    if (work.kind == STEP) step.prepare(a, work);
    await(a.counters, i + 1);
    const Work next = a.program[least(i + 1, a.works - 1)];
    bring_work(a, a.program[least(i + 3, a.works - 1)]);
    switch (work.kind) {
      case STEP: step.run(a, work, s); break;
      case COLUMNS: columns(a, a.column_layers[work.layer], s); break;
      case ACROSS: across(a, a.row_layers[work.layer], work.layer == LAYERS - 1 ? READOUTS : READOUTS + a.columns, s); break;
      case GATHER: gather(a); break;
      case ROWS: rows(a, a.layers[work.layer], s); break;
    }
    work = next;
  }
}

extern "C" __global__ __launch_bounds__(THREADS, 1) void predict_one(Args a) { predict<TOKENS_AT_ONCE, SHARING>(a); }
extern "C" __global__ __launch_bounds__(THREADS, 1) void predict_some(Args a) { predict<4, 8>(a); }
