"""Crake's own CUDA kernels: the steps between a network's products and its attention, each
fused into one pass over memory.

PyTorch norms many short vectors far more slowly than the memory allows, and takes a kernel
for every cast, sum and factor. Together those took most of a fit's time. NVRTC, the compiler
used here, is a library that PyTorch for CUDA brings along, so nothing else is needed.
"""

import ctypes
import struct
from functools import cache

import torch
from torch import Tensor

_LANES = 32
"""Threads in a warp. One warp reads 128 channels, four per thread."""
_CHANNELS = 4 * _LANES
_WARPS = 8
_BLOCKS = 4096

_SOURCE = """
typedef unsigned short half;  // 16 bits, converted by the two functions below.

__device__ __forceinline__ float wide(half h) {
  float f; asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h)); return f;
}
__device__ __forceinline__ half narrow(float f) {
  half h; asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f)); return h;
}
__device__ __forceinline__ float4 load(const half* at) {
  ushort4 h = *(const ushort4*)at;
  return make_float4(wide(h.x), wide(h.y), wide(h.z), wide(h.w));
}
__device__ __forceinline__ void store(half* at, float4 f, float by) {
  *(ushort4*)at = make_ushort4(
      narrow(f.x * by), narrow(f.y * by), narrow(f.z * by), narrow(f.w * by));
}
__device__ __forceinline__ float squares(float4 f) {
  return f.x * f.x + f.y * f.y + f.z * f.z + f.w * f.w;
}
// The sum over groups of so many neighbouring threads of a warp.
__device__ __forceinline__ float sum(float s, int threads) {
  for (int i = 1; i < threads; i *= 2) s += __shfl_xor_sync(~0u, s, i);
  return s;
}
#define LANE (threadIdx.x & 31)
#define EACH_BY_A_WARP(i, count)                                       \\
  for (long i = (long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5); \\
       i < (count); i += (long)gridDim.x * (blockDim.x >> 5))

// x += y, unless y is null, and out = x / rms(x), unless out is null. Of x's rows, `gap`
// channels apart, each has so many vectors; those of y and out follow each other.
extern "C" __global__ void add_norm(float* x, const half* y, half* out, long count,
                                    int vectors, long gap, int channels, float eps) {
  EACH_BY_A_WARP(i, count) {
    float* row = x + i / vectors * gap + i % vectors * channels;
    float4 kept[8];
    float s = 0;
    for (int part = 0; part < channels / 128; part++) {
      int at = part * 128 + LANE * 4;
      float4 f = *(float4*)(row + at);
      if (y) {
        float4 more = load(y + i * channels + at);
        f = make_float4(f.x + more.x, f.y + more.y, f.z + more.z, f.w + more.w);
        *(float4*)(row + at) = f;
      }
      kept[part] = f;
      s += squares(f);
    }
    if (!out) continue;
    float by = rsqrtf(sum(s, 32) / channels + eps);
    for (int part = 0; part < channels / 128; part++)
      store(out + i * channels + part * 128 + LANE * 4, kept[part], by);
  }
}

// Heads of `size` channels, in place: turned by their token's angles, unless cos is null,
// and divided by their rms. Vectors are `gap` channels apart. In each, `sets` sets of heads
// follow each other, of which the first is multiplied by each head's scale, unless null.
extern "C" __global__ void heads(half* x, long count, int gap, int channels, int size,
                                 int sets, const float* cos, const float* sin, int tokens,
                                 const float* scale, float eps) {
  int parts = channels / 128;
  EACH_BY_A_WARP(j, count * sets * parts) {
    long i = j / (sets * parts);
    int set = j / parts % sets, at = j % parts * 128 + LANE * 4;
    half* to = x + i * gap + set * channels + at;
    float4 f = load(to);
    if (cos) {
      int threads = size / 8, within = at % (size / 2);
      long from = i % tokens * (size / 2) + within;
      float4 c = *(const float4*)(cos + from), s = *(const float4*)(sin + from), g;
      g.x = __shfl_xor_sync(~0u, f.x, threads);
      g.y = __shfl_xor_sync(~0u, f.y, threads);
      g.z = __shfl_xor_sync(~0u, f.z, threads);
      g.w = __shfl_xor_sync(~0u, f.w, threads);
      float sign = at % size < size / 2 ? -1.f : 1.f;
      f = make_float4(f.x * c.x + sign * g.x * s.x, f.y * c.y + sign * g.y * s.y,
                      f.z * c.z + sign * g.z * s.z, f.w * c.w + sign * g.w * s.w);
    }
    float by = rsqrtf(sum(squares(f), size / 4) / size + eps);
    if (scale && !set) by *= scale[at / size];
    store(to, f, by);
  }
}

// Heads of queries x, times each head's scale and 1 + tanh(y).
extern "C" __global__ void gate(half* x, const half* y, long count, int gap, int channels,
                                int size, const float* scale) {
  int parts = channels / 128;
  EACH_BY_A_WARP(j, count * parts) {
    int at = j % parts * 128 + LANE * 4;
    half* to = x + j / parts * gap + at;
    float4 f = load(to), g = load(y + j / parts * channels + at);
    f = make_float4(f.x * (1 + tanhf(g.x)), f.y * (1 + tanhf(g.y)),
                    f.z * (1 + tanhf(g.z)), f.w * (1 + tanhf(g.w)));
    store(to, f, scale[at / size]);
  }
}

// What the network's first product reads of each cell: sines and cosines
// of it and of cells next to it, summed, in one set of `waves` for numbers and, if there are
// two `sets`, in another for categories; then how many of these cells are of either kind,
// and which are missing. Those stand for their column's mean. x is [passes, rows, columns],
// means and `categorical` [passes, columns], frequencies [2, near, waves / 2], and out
// [rows, passes, columns, sets x waves + 8].
extern "C" __global__ void waves(const float* x, const float* means,
                                 const bool* categorical, const float* frequencies,
                                 const int* shifts, float* out, int first, int rows,
                                 int all_rows, int passes, int columns, int sets) {
  const int near = 3, half_waves = 32;
  EACH_BY_A_WARP(i, (long)rows * passes * columns) {
    int column = i % columns, pass = i / columns % passes;
    long row = first + i / columns / passes;
    float sines[2] = {0, 0}, cosines[2] = {0, 0}, rest[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int n = 0; n < near; n++) {
      int c = (column + shifts[n]) % columns, kind = categorical[pass * columns + c];
      float cell = x[(pass * (long)all_rows + row) * columns + c], sine, cosine;
      if (isnan(cell)) cell = means[pass * columns + c], rest[2 + n] = 1;
      rest[kind] += 1;
      sincosf(cell * frequencies[(kind * near + n) * half_waves + LANE], &sine, &cosine);
      sines[kind] += sine;
      cosines[kind] += cosine;
    }
    float* to = out + i * (sets * 2 * half_waves + 8);
    for (int kind = 0; kind < sets; kind++) {
      to[LANE] = sines[kind];
      to[LANE + half_waves] = cosines[kind];
      to += 2 * half_waves;
    }
    if (LANE < 8) to[LANE] = rest[LANE];
  }
}
"""


_KERNELS = {
    "add_norm": "PPPqiqif",
    "heads": "PqiiiiPPiPf",
    "gate": "PPqiiiP",
    "waves": "PPPPPPiiiiii",
}
"""Every kernel's arguments, as `struct` lays them out: P a pointer, q a long, i an int and f
a float."""


def add_norm(x: Tensor, more: Tensor | None = None) -> Tensor:
    """Adds `more` to x [rows, vectors, channels] in place, and returns the sum over its rms,
    in half precision. Rows of x may be apart in memory, as when they are some columns of a
    wider table. The other tensors here must be in one piece."""
    out = x.new_empty(x.shape, dtype=torch.float16)
    _add_norm(x, more, out)
    return out


def add(x: Tensor, more: Tensor) -> None:
    """`add_norm` without the norm."""
    _add_norm(x, more, None)


def _add_norm(x: Tensor, more: Tensor | None, out: Tensor | None) -> None:
    rows, vectors, channels = x.shape
    count, eps = rows * vectors, torch.finfo(x.dtype).eps
    pointers = (x.data_ptr(), _pointer(more), _pointer(out))
    sizes = (count, vectors, x.stride(0), channels, eps)
    _launch("add_norm", x, count, *pointers, *sizes)


def heads(
    x: Tensor,
    channels: int,
    size: int,
    *,
    sets: int = 1,
    turn: tuple[Tensor, Tensor] | None = None,
    scale: Tensor | None = None,
) -> None:
    """Divides heads of `size` channels by their rms, in place. The first `channels` of the
    vectors x [..., channels] are one set of heads, the next may be another. `turn` turns
    them before by their token, the last but one dimension, and `scale` [heads] multiplies
    the first set after."""
    *_, tokens, gap = x.shape
    count = x.numel() // gap
    cos, sin = turn or (None, None)
    shape = (count, gap, channels, size, sets)
    rest = (_pointer(cos), _pointer(sin), tokens, _pointer(scale), 1e-6)
    _launch(
        "heads", x, count * sets * channels // _CHANNELS, x.data_ptr(), *shape, *rest
    )


def gate(x: Tensor, by: Tensor, scale: Tensor) -> None:
    """Multiplies heads of queries by their scale [heads] and by 1 + tanh(by), in place. They
    are the first channels of the vectors x, as many as `by` has."""
    channels, size = by.shape[-1], by.shape[-1] // len(scale)
    count = by.numel() // channels
    sizes = (count, x.shape[-1], channels, size, scale.data_ptr())
    _launch("gate", x, by.numel() // _CHANNELS, x.data_ptr(), by.data_ptr(), *sizes)


def waves(
    x: Tensor,
    rows: slice,
    means: Tensor,
    categorical: Tensor,
    frequencies: Tensor,
    shifts: Tensor,
    sets: int,
) -> Tensor:
    """[rows, passes, columns, sets x 64 + 8], of some rows of x [passes, rows, columns]. See
    the kernel."""
    passes, all_rows, columns = x.shape
    first, last, _ = rows.indices(all_rows)
    shape = (last - first, passes, columns, sets * 64 + 8)
    out = x.new_empty(shape)
    each = (x, means, categorical, frequencies, shifts, out)
    sizes = (first, last - first, all_rows, passes, columns, sets)
    _launch("waves", x, out.numel() // shape[-1], *map(_pointer, each), *sizes)
    return out


def _pointer(x: Tensor | None) -> int:
    return 0 if x is None else x.data_ptr()


def _launch(name: str, x: Tensor, warps: int, *args: float) -> None:
    """For so many units of a warp's work, on the current stream of x's device, as PyTorch's
    operations. Memory of a tensor that is freed after a launch is only taken again by what
    runs later."""
    if not warps:
        return
    device = x.get_device()
    values = struct.pack(_KERNELS[name], *args)
    packed = ctypes.create_string_buffer(values, len(values))
    size = ctypes.c_size_t(len(packed))
    # The driver's way to take all arguments in one piece: 1 is before their address, 2 before
    # that of their size, and 0 ends the list.
    extra = (ctypes.c_void_p * 5)(
        1, ctypes.addressof(packed), 2, ctypes.addressof(size), 0
    )
    blocks = min(_BLOCKS, -(-warps // _WARPS))
    stream = ctypes.c_void_p(torch._C._cuda_getCurrentRawStream(device))
    status = driver().cuLaunchKernel(
        _kernels(device)[name],
        *(blocks, 1, 1, _WARPS * _LANES, 1, 1, 0),
        *(stream, None, extra),
    )
    check(status)


@cache
def driver() -> ctypes.CDLL:
    return ctypes.CDLL("libcuda.so.1")


def check(status: int) -> None:
    if status:
        raise RuntimeError(f"CUDA's driver answered with error {status}")


@cache
def _kernels(device: int) -> dict[str, ctypes.c_void_p]:
    """Compiled for the current device, in some 0.3 s, or 0.02 s once CUDA has it on disk."""
    module = compiled(_SOURCE, device)
    return {name: kernel(module, name) for name in _KERNELS}


def compiled(source: str, device: int, **defines: int) -> ctypes.c_void_p:
    """The source as a module of the current device."""
    assert torch.version.cuda is not None
    nvrtc = ctypes.CDLL(f"libnvrtc.so.{torch.version.cuda.split('.')[0]}")
    program = ctypes.c_void_p()
    nvrtc.nvrtcCreateProgram(
        ctypes.byref(program), source.encode(), b"crake.cu", 0, None, None
    )
    major, minor = torch.cuda.get_device_capability(device)
    options = [f"--gpu-architecture=sm_{major}{minor}".encode()]
    options += [f"-D{name}={value}".encode() for name, value in defines.items()]
    failed = nvrtc.nvrtcCompileProgram(
        program, len(options), (ctypes.c_char_p * len(options))(*options)
    )
    size = ctypes.c_size_t()
    if failed:
        nvrtc.nvrtcGetProgramLogSize(program, ctypes.byref(size))
        log = ctypes.create_string_buffer(size.value)
        nvrtc.nvrtcGetProgramLog(program, log)
        raise RuntimeError(f"NVRTC could not compile Crake's kernels: {log.value}")
    nvrtc.nvrtcGetCUBINSize(program, ctypes.byref(size))
    binary = ctypes.create_string_buffer(size.value)
    nvrtc.nvrtcGetCUBIN(program, binary)
    nvrtc.nvrtcDestroyProgram(ctypes.byref(program))
    module = ctypes.c_void_p()
    check(driver().cuModuleLoadData(ctypes.byref(module), binary))
    return module


def kernel(module: ctypes.c_void_p, name: str) -> ctypes.c_void_p:
    found = ctypes.c_void_p()
    check(driver().cuModuleGetFunction(ctypes.byref(found), module, name.encode()))
    return found
