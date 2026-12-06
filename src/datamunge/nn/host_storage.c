/** @file host_storage.c
 *  @brief CPU tensor storage kernels using byte-exact loads and stores. */
#include <datamunge/base/alloc.h>
#include <datamunge/nn/host_storage.h>
#include <datamunge/nn/memory.h>
#include <datamunge/nn/parallel.h>
#include <string.h>

/* TinyCC uses the equivalent scalar conversion path. */
#if !defined(__TINYC__) && (defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2))
#include <emmintrin.h>
#define HOST_SSE2 1
#endif

#include "dtype_impl.h"
#include "host_storage_impl.h"
#include "shape_impl.h"

/** @brief First touched byte and extent of the enclosing byte interval. */
typedef struct HostRange {
  size_t first, extent;
} HostRange;

/** @brief Validate a layout and compute its enclosing interval without overflowing signed strides. */
static datamunge_status host_range(
    datamunge_nn_HostLayout layout, size_t count, size_t width,
    const int64_t* shape, size_t rank, bool packed, HostRange* out) {
  const unsigned shift = width == 8 ? 3 : width == 4 ? 2 : 0;
  const size_t capacity = layout.bytes >> shift;
  if (layout.offset < 0 || (uint64_t)layout.offset >= capacity)
    return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "host storage: offset out of range");
  const size_t origin = (size_t)layout.offset;
  if (packed) {
    if (count > capacity - origin)
      return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "host storage: packed extent out of range");
    *out = (HostRange){origin * width, count * width};
    return DATAMUNGE_OK;
  }
  size_t before = origin, after = capacity - 1 - origin;
  for (size_t i = 0; i < rank; ++i) {
    if (shape[i] == 1 || layout.strides[i] == 0)
      continue;
    const int64_t stride = layout.strides[i];
    const uint64_t step = stride < 0 ? 0 - (uint64_t)stride : (uint64_t)stride;
    const size_t steps = (size_t)shape[i] - 1;
    size_t* remaining = stride < 0 ? &before : &after;
    if (step > *remaining / steps)
      return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "host storage: strided extent out of range");
    *remaining -= (size_t)step * steps;
  }
  *out = (HostRange){before * width, (capacity - after - before) * width};
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_view_interval(
    datamunge_nn_HostLayout layout, size_t width, const int64_t* shape, size_t rank,
    size_t* begin, size_t* end) {
  if ((width != 1 && width != 4 && width != 8) || !begin || !end)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "tensor view: invalid width or interval output");
  int64_t elements = 0;
  DATAMUNGE_TRY(datamunge_nn_shape_numel(shape, rank, &elements));
  if (!elements) {
    *begin = *end = 0;
    return DATAMUNGE_OK;
  }
  if ((uint64_t)elements > SIZE_MAX)
    return datamunge_error(DATAMUNGE_OVERFLOW, "tensor view: element count exceeds address space");
  HostRange interval = {0};
  DATAMUNGE_TRY(host_range(layout, (size_t)elements, width, shape, rank, !layout.strides, &interval));
  *begin = interval.first;
  *end = interval.first + interval.extent;
  return DATAMUNGE_OK;
}

/** @brief Return whether two computed byte intervals overlap. */
static bool overlaps(const void* input, HostRange a, const void* output, HostRange b) {
  return datamunge_nn_host_ranges_overlap(
      (const unsigned char*)input + a.first, a.extent,
      (const unsigned char*)output + b.first, b.extent);
}

/** @brief Fill or copy one inner row, with fixed-width loads for strided elements. */
#define ROW(N)                                                                                    \
  static void row_##N(unsigned char* out, const unsigned char* in, size_t dst, size_t src,           \
                      size_t count, size_t step_out, size_t step_in) {                              \
    if (step_out == (N) && step_in == (N)) {                                                        \
      memcpy(out + dst, in + src, count * (N));                                                     \
    } else if (step_out == (N) && !step_in) {                                                       \
      unsigned char pattern[N];                                                                    \
      memcpy(pattern, in + src, (N));                                                              \
      if ((N) == 1) {                                                                              \
        memset(out + dst, pattern[0], count);                                                       \
      } else {                                                                                     \
        for (size_t j = 0; j < count; ++j) memcpy(out + dst + j * (N), pattern, (N));                \
      }                                                                                            \
    } else {                                                                                       \
      for (size_t j = 0; j < count; ++j)                                                           \
        memcpy(out + (dst + j * step_out), in + (src + j * step_in), (N));                           \
    }                                                                                              \
  }

ROW(1)
ROW(4)
ROW(8)
#undef ROW

/** @brief Accumulate in element order, including repeated destination addresses. */
#define ACCUMULATE(NAME, T, SUM)                                                                \
  static inline void NAME##_element(unsigned char* out, const unsigned char* in) {              \
    T a, b;                                                                                    \
    memcpy(&a, out, sizeof a);                                                                  \
    memcpy(&b, in, sizeof b);                                                                   \
    const T result = (SUM);                                                                     \
    memcpy(out, &result, sizeof result);                                                        \
  }                                                                                            \
  static void NAME(unsigned char* out, const unsigned char* in, size_t dst,  \
                   size_t src, size_t count, size_t step_out, size_t step_in) {                 \
    if (step_out == sizeof(T) && step_in == sizeof(T)) {                                        \
      for (size_t j = 0; j < count; ++j)                                                        \
        NAME##_element(out + dst + j * sizeof(T), in + src + j * sizeof(T));                     \
    } else {                                                                                   \
      for (size_t j = 0; j < count; ++j)                                                        \
        NAME##_element(out + (dst + j * step_out), in + (src + j * step_in));                     \
    }                                                                                          \
  }

ACCUMULATE(add_bool, uint8_t, a || b)
ACCUMULATE(add_i32, uint32_t, a + b)
ACCUMULATE(add_i64, uint64_t, a + b)
ACCUMULATE(add_f32, float, a + b)
ACCUMULATE(add_f64, double, a + b)
#undef ACCUMULATE

datamunge_nn_HostRow datamunge_nn_host_accumulator(int dtype) {
  switch (dtype) {
    case DATAMUNGE_NN_BOOL: return add_bool;
    case DATAMUNGE_NN_INT32: return add_i32;
    case DATAMUNGE_NN_INT64: return add_i64;
    case DATAMUNGE_NN_FLOAT32: return add_f32;
    case DATAMUNGE_NN_FLOAT64: return add_f64;
    default: return NULL;
  }
}

/** @brief Interpret the low word of a wide integer as signed two's complement. */
static inline int32_t narrow_i64(int64_t value) {
  const uint32_t low = (uint32_t)value;
  return low <= INT32_MAX ? (int32_t)low : (int32_t)((int64_t)low - INT64_C(4294967296));
}

/** @brief Truncate float32 without changing its input width on SSE2. */
static inline int32_t float32_to_i32(float value) {
#if defined(HOST_SSE2)
  return _mm_cvttss_si32(_mm_set_ss(value));
#else
  return datamunge_nn_i32_from_f64_inline(value);
#endif
}

/** @brief Truncate float32 to a signed 64-bit integer. */
static inline int64_t float32_to_i64(float value) {
#if defined(HOST_SSE2) && (defined(__x86_64__) || defined(_M_X64))
  return _mm_cvttss_si64(_mm_set_ss(value));
#else
  return datamunge_nn_i64_from_f64_inline(value);
#endif
}

/** @brief Generate a dtype pair with constant-width reads and writes. */
#define CAST(NAME, IN, OUT, CONVERT)                                                               \
  static void NAME(unsigned char* out, const unsigned char* in, size_t dst,      \
                   size_t src, size_t count, size_t step_out, size_t step_in) {                    \
    if (step_in == sizeof(IN) && step_out == sizeof(OUT)) {                                         \
      const unsigned char* first = in + src;                                                      \
      unsigned char* result = out + dst;                                                          \
      for (size_t j = 0; j < count; ++j) {                                                         \
        IN value;                                                                                \
        memcpy(&value, first + j * sizeof(IN), sizeof value);                                      \
        const OUT converted = (CONVERT);                                                         \
        memcpy(result + j * sizeof(OUT), &converted, sizeof converted);                           \
      }                                                                                           \
    } else {                                                                                      \
      for (size_t j = 0; j < count; ++j) {                                                         \
        IN value;                                                                                \
        memcpy(&value, in + (src + j * step_in), sizeof value);                                     \
        const OUT converted = (CONVERT);                                                         \
        memcpy(out + (dst + j * step_out), &converted, sizeof converted);                          \
      }                                                                                           \
    }                                                                                             \
  }

CAST(bool_i32, uint8_t, int32_t, value != 0)
CAST(bool_i64, uint8_t, int64_t, value != 0)
CAST(bool_f32, uint8_t, float, value != 0 ? 1.0f : 0.0f)
CAST(bool_f64, uint8_t, double, value != 0)
CAST(i32_bool, int32_t, uint8_t, value != 0)
CAST(i32_i64, int32_t, int64_t, (int64_t)value)
CAST(i32_f32, int32_t, float, (float)value)
CAST(i32_f64, int32_t, double, (double)value)
CAST(i64_bool, int64_t, uint8_t, value != 0)
CAST(i64_i32, int64_t, int32_t, narrow_i64(value))
CAST(i64_f32, int64_t, float, (float)value)
CAST(i64_f64, int64_t, double, (double)value)
CAST(f32_bool, float, uint8_t, value != 0.0f)
CAST(f32_i32_scalar, float, int32_t, float32_to_i32(value))
CAST(f32_i64, float, int64_t, float32_to_i64(value))
CAST(f32_f64, float, double, (double)value)
CAST(f64_bool, double, uint8_t, value != 0.0)
CAST(f64_i32_scalar, double, int32_t, datamunge_nn_i32_from_f64_inline(value))
CAST(f64_i64, double, int64_t, datamunge_nn_i64_from_f64_inline(value))
CAST(f64_f32, double, float, (float)value)
#undef CAST

/** @brief Convert four contiguous float32 values at once on SSE2. */
static void f32_i32(unsigned char* out, const unsigned char* in, size_t dst, size_t src,
                    size_t count, size_t step_out, size_t step_in) {
#if defined(HOST_SSE2)
  if (step_out == 4 && step_in == 4) {
    for (; count >= 4; count -= 4, src += 16, dst += 16) {
      __m128 values;
      memcpy(&values, in + src, sizeof values);
      const __m128i converted = _mm_cvttps_epi32(values);
      memcpy(out + dst, &converted, sizeof converted);
    }
  }
#endif
  f32_i32_scalar(out, in, dst, src, count, step_out, step_in);
}

/** @brief Convert two contiguous float64 values at once on SSE2. */
static void f64_i32(unsigned char* out, const unsigned char* in, size_t dst, size_t src,
                    size_t count, size_t step_out, size_t step_in) {
#if defined(HOST_SSE2)
  if (step_out == 4 && step_in == 8) {
    for (; count >= 2; count -= 2, src += 16, dst += 8) {
      __m128d values;
      memcpy(&values, in + src, sizeof values);
      const __m128i converted = _mm_cvttpd_epi32(values);
      memcpy(out + dst, &converted, 8);
    }
  }
#endif
  f64_i32_scalar(out, in, dst, src, count, step_out, step_in);
}

/** @brief Direct dtype-pair conversions. The diagonal copies representations. */
static const datamunge_nn_HostRow cast_rows[5][5] = {
    [DATAMUNGE_NN_BOOL]    = {row_1,    bool_i32, bool_i64, bool_f32, bool_f64},
    [DATAMUNGE_NN_INT32]   = {i32_bool, row_4,    i32_i64,  i32_f32,  i32_f64},
    [DATAMUNGE_NN_INT64]   = {i64_bool, i64_i32,  row_8,    i64_f32,  i64_f64},
    [DATAMUNGE_NN_FLOAT32] = {f32_bool, f32_i32,  f32_i64,  row_4,    f32_f64},
    [DATAMUNGE_NN_FLOAT64] = {f64_bool, f64_i32,  f64_i64,  f64_f32,  row_8},
};

/** @brief One scheduled range of complete, logical rows. */
typedef struct HostJob {
  const unsigned char* input; /**< Source base or repeated scalar bytes. */
  unsigned char* output;      /**< Destination base. */
  datamunge_nn_HostLayout source, target;
  const int64_t* shape;
  size_t rank, width, input_width, inner;
  bool fill, convert;
  datamunge_nn_HostRow row;
} HostJob;

/** @brief Compute coordinates of the first row, then advance with an odometer. */
static datamunge_status run_rows(void* userdata, int64_t first, int64_t end) {
  const HostJob* job = userdata;
  const size_t axes = job->rank ? job->rank - 1 : 0;
  size_t local[16];
  size_t* coordinates = axes <= sizeof local / sizeof local[0] ? local : datamunge_calloc(axes, sizeof *coordinates);
  if (!coordinates)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "host storage: row coordinates");
  size_t src = (size_t)job->source.offset, dst = (size_t)job->target.offset;
  size_t index = (size_t)first;
  for (size_t i = axes; i-- > 0;) {
    coordinates[i] = index % (size_t)job->shape[i];
    index /= (size_t)job->shape[i];
    if (job->source.strides)
      src += coordinates[i] * (size_t)job->source.strides[i];
    if (job->target.strides)
      dst += coordinates[i] * (size_t)job->target.strides[i];
  }
  if (!job->source.strides && !job->fill)
    src += (size_t)first * job->inner;
  if (!job->target.strides)
    dst += (size_t)first * job->inner;
  const size_t input_step = job->fill ? 0 :
      job->source.strides && job->rank ? (size_t)job->source.strides[axes] : 1;
  const size_t output_step = job->target.strides && job->rank ? (size_t)job->target.strides[axes] : 1;
  for (int64_t row = first; row < end; ++row) {
    job->row(job->output, job->input, dst * job->width, src * job->input_width, job->inner,
             output_step * job->width, input_step * job->input_width);
    if (row + 1 == end)
      break;
    if (!job->source.strides && !job->fill)
      src += job->inner;
    if (!job->target.strides)
      dst += job->inner;
    for (size_t i = axes; i-- > 0;) {
      ++coordinates[i];
      if (job->source.strides)
        src += (size_t)job->source.strides[i];
      if (job->target.strides)
        dst += (size_t)job->target.strides[i];
      if (coordinates[i] < (size_t)job->shape[i])
        break;
      if (job->source.strides)
        src -= (size_t)job->source.strides[i] * coordinates[i];
      if (job->target.strides)
        dst -= (size_t)job->target.strides[i] * coordinates[i];
      coordinates[i] = 0;
    }
  }
  if (coordinates != local)
    datamunge_free(coordinates);
  return DATAMUNGE_OK;
}

/** @brief Independent slices of a contiguous copy or a rank-one gather. */
typedef struct FlatPack {
  const HostJob* job;
  size_t src, dst, step_in;
} FlatPack;

/** @brief Copy a chunk of a packed destination from an affine source. */
static datamunge_status run_flat_pack(void* userdata, int64_t first, int64_t end) {
  const FlatPack* range = userdata;
  const HostJob* job = range->job;
  job->row(job->output, job->input, range->dst + (size_t)first * job->width,
           range->src + (size_t)first * range->step_in, (size_t)(end - first),
           job->width, range->step_in);
  return DATAMUNGE_OK;
}

enum { transpose_tile = 16 };

/** @brief Pack a tile of a transposed matrix with fixed-width byte copies. */
#define TRANSPOSE(N)                                                                                \
  static void transpose_##N(const HostJob* job, size_t first, size_t end) {                           \
    const size_t cols = (size_t)job->shape[1], pitch = (size_t)job->source.strides[1];                \
    const unsigned char* input = job->input + (size_t)job->source.offset * (N);                      \
    for (size_t c0 = 0; c0 < cols; c0 += transpose_tile) {                                            \
      const size_t cend = cols - c0 < transpose_tile ? cols : c0 + transpose_tile;                   \
      for (size_t r = first; r < end; ++r) {                                                        \
        unsigned char* output = job->output + (r * cols + c0) * (N);                               \
        const unsigned char* source = input + (c0 * pitch + r) * (N);                               \
        for (size_t c = 0; c < cend - c0; ++c)                                                      \
          memcpy(output + c * (N), source + c * pitch * (N), (N));                                 \
      }                                                                                             \
    }                                                                                               \
  }

TRANSPOSE(1)
TRANSPOSE(4)
TRANSPOSE(8)
#undef TRANSPOSE

/** @brief Convert tiled matrix rows using the selected dtype pair. */
static void transpose_cast(const HostJob* job, size_t first, size_t end) {
  const size_t cols = (size_t)job->shape[1];
  const size_t pitch = (size_t)job->source.strides[1];
  for (size_t c = 0; c < cols; c += transpose_tile) {
    const size_t count = cols - c < transpose_tile ? cols - c : transpose_tile;
    for (size_t row = first; row < end; ++row) {
      const size_t src = (size_t)job->source.offset + c * pitch + row;
      const size_t dst = row * cols + c;
      job->row(job->output, job->input, dst * job->width, src * job->input_width, count,
               job->width, pitch * job->input_width);
    }
  }
}

/** @brief Pack disjoint row tiles into the contiguous destination. */
static datamunge_status run_transpose(void* userdata, int64_t first, int64_t end) {
  const HostJob* job = userdata;
  const size_t rows = (size_t)job->shape[0];
  for (int64_t tile = first; tile < end; ++tile) {
    const size_t lo = (size_t)tile * transpose_tile;
    const size_t hi = rows - lo < transpose_tile ? rows : lo + transpose_tile;
    if (job->convert)
      transpose_cast(job, lo, hi);
    else if (job->width == 1)
      transpose_1(job, lo, hi);
    else if (job->width == 4)
      transpose_4(job, lo, hi);
    else
      transpose_8(job, lo, hi);
  }
  return DATAMUNGE_OK;
}

/** @brief Check an operation before dispatching to contiguous or strided row kernels. */
static datamunge_status host_run(HostJob* job, bool parallel) {
  if (job->width != 1 && job->width != 4 && job->width != 8)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "host storage: unsupported element width");
  if (!job->convert)
    job->input_width = job->width;
  if (job->rank && !job->shape)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "host storage: missing shape");
  int64_t elements = 0;
  DATAMUNGE_TRY(datamunge_nn_shape_numel_inline(job->shape, job->rank, &elements));
  if (!elements)
    return DATAMUNGE_OK;
  if ((uint64_t)elements > SIZE_MAX / 8 &&
      ((uint64_t)elements > SIZE_MAX / job->width ||
       (uint64_t)elements > SIZE_MAX / job->input_width))
    return datamunge_error(DATAMUNGE_OVERFLOW, "host storage: byte count overflow");
  if (!job->input || !job->output)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "host storage: missing input or output");

  const size_t count = (size_t)elements;
  const bool packed_target = !job->target.strides ||
      datamunge_nn_shape_is_contiguous_inline(job->shape, job->target.strides, job->rank, false);
  const bool packed_source = !job->source.strides ||
      datamunge_nn_shape_is_contiguous_inline(job->shape, job->source.strides, job->rank, false);
  HostRange dst, src = {0};
  DATAMUNGE_TRY(host_range(job->target, count, job->width, job->shape, job->rank, packed_target, &dst));
  unsigned char pattern[8];
  if (job->fill) {
    memcpy(pattern, job->input, job->width);
    job->input = pattern;
  } else {
    DATAMUNGE_TRY(host_range(job->source, count, job->input_width, job->shape, job->rank, packed_source, &src));
    if (overlaps(job->input, src, job->output, dst))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "host storage: source and destination overlap");
  }

  if (!job->row)
    job->row = job->width == 1 ? row_1 : job->width == 4 ? row_4 : row_8;
  if (parallel && count >= 65536 && (packed_source || job->rank == 1)) {
    const size_t source_step = packed_source ? job->input_width : (size_t)job->source.strides[0] * job->input_width;
    FlatPack range = {job, (size_t)job->source.offset * job->input_width, dst.first, source_step};
    return datamunge_nn_parallel_for(0, elements, 32768, run_flat_pack, &range);
  }
  if (packed_target && packed_source) {
    job->row(job->output, job->input, dst.first, job->fill ? 0 : src.first, count,
             job->width, job->fill ? 0 : job->input_width);
    return DATAMUNGE_OK;
  }
  if (parallel && (!job->convert || count >= 65536) && job->rank == 2 && job->source.strides &&
      job->source.strides[0] == 1 && job->source.strides[1] > 0) {
    const int64_t tiles = 1 + (job->shape[0] - 1) / transpose_tile;
    if (count >= 65536) {
      const size_t grain = 32768 / (size_t)job->shape[1] / transpose_tile;
      return datamunge_nn_parallel_for(0, tiles, grain ? (int64_t)grain : 1, run_transpose, job);
    }
    return run_transpose(job, 0, tiles);
  }
  job->inner = job->rank ? (size_t)job->shape[job->rank - 1] : 1;
  const int64_t rows = (int64_t)(count / job->inner);
  if (parallel && count >= 65536 && rows > 1) {
    const size_t grain = 32768 / job->inner;
    return datamunge_nn_parallel_for(0, rows, grain ? (int64_t)grain : 1, run_rows, job);
  }
  return run_rows(job, 0, rows);
}

datamunge_status datamunge_nn_host_pack(
    const void* input, datamunge_nn_HostLayout source, void* output, size_t output_bytes,
    size_t width, const int64_t* shape, size_t rank) {
  HostJob job = {.input = input, .output = output, .source = source, .target = {output_bytes, NULL, 0},
                 .shape = shape, .rank = rank, .width = width};
  return host_run(&job, true);
}

datamunge_status datamunge_nn_host_cast(
    const void* input, datamunge_nn_HostLayout source, int input_dtype,
    void* output, size_t output_bytes, int output_dtype, const int64_t* shape, size_t rank) {
  const size_t input_width = datamunge_nn_dtype_size_inline(input_dtype);
  const size_t output_width = datamunge_nn_dtype_size_inline(output_dtype);
  if (!input_width || !output_width)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "host storage: unknown dtype");
  if (input_dtype == output_dtype)
    return datamunge_nn_host_pack(input, source, output, output_bytes, input_width, shape, rank);
  HostJob job = {.input = input, .output = output, .source = source, .target = {output_bytes, NULL, 0},
                 .shape = shape, .rank = rank, .width = output_width, .input_width = input_width,
                 .convert = true, .row = cast_rows[input_dtype][output_dtype]};
  return host_run(&job, true);
}

datamunge_status datamunge_nn_host_read_f64(const void* input, int dtype, double* out) {
  const size_t width = datamunge_nn_dtype_size_inline(dtype);
  if (!width || !input || !out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "host storage: invalid scalar read");
  *out = datamunge_nn_dtype_read_f64_inline(input, dtype);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_host_copy(
    const void* input, datamunge_nn_HostLayout source, void* output, datamunge_nn_HostLayout target,
    size_t width, const int64_t* shape, size_t rank) {
  HostJob job = {.input = input, .output = output, .source = source, .target = target,
                 .shape = shape, .rank = rank, .width = width};
  return host_run(&job, false);
}

datamunge_status datamunge_nn_host_copy_snapshot(
    const void* input, datamunge_nn_HostLayout source, const int64_t* source_shape, size_t source_rank,
    void* output, datamunge_nn_HostLayout target, const int64_t* target_shape, size_t target_rank, size_t width) {
  if ((width != 1 && width != 4 && width != 8) || source_rank > target_rank ||
      (source_rank && !source_shape) || (target_rank && !target_shape))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "host storage: invalid snapshot layout");
  const size_t leading = target_rank - source_rank;
  for (size_t i = 0; i < source_rank; ++i)
    if (source_shape[i] != 1 && source_shape[i] != target_shape[leading + i])
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "host storage: incompatible broadcast");

  int64_t count = 0;
  DATAMUNGE_TRY(datamunge_nn_shape_numel_inline(source_shape, source_rank, &count));
  if ((uint64_t)count > SIZE_MAX / width || (uint64_t)count > INT64_MAX / width)
    return datamunge_error(DATAMUNGE_OVERFLOW, "host storage: snapshot byte count overflow");
  const size_t bytes = (size_t)count * width;
  int64_t local_strides[8] = {0};
  int64_t* strides = target_rank <= sizeof local_strides / sizeof *local_strides ? local_strides :
      datamunge_calloc(target_rank, sizeof *strides);
  if (!strides)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "host storage: snapshot strides");
  datamunge_status status = datamunge_nn_contiguous_strides_inline(source_shape, source_rank, strides + leading);
  if (status != DATAMUNGE_OK) {
    if (strides != local_strides)
      datamunge_free(strides);
    return status;
  }
  for (size_t i = 0; i < source_rank; ++i)
    if (source_shape[i] == 1)
      strides[leading + i] = 0;

  void* snapshot = datamunge_alloc(bytes);
  if (snapshot) {
    datamunge_nn_note_storage_alloc((int64_t)bytes);
    status = datamunge_nn_host_pack(input, source, snapshot, bytes, width, source_shape, source_rank);
    if (status == DATAMUNGE_OK)
      status = datamunge_nn_host_copy(snapshot, (datamunge_nn_HostLayout){bytes, strides, 0},
          output, target, width, target_shape, target_rank);
    datamunge_nn_note_storage_free((int64_t)bytes);
    datamunge_free(snapshot);
  } else {
    status = datamunge_error(DATAMUNGE_NO_MEMORY, "host storage: snapshot allocation");
  }
  if (strides != local_strides)
    datamunge_free(strides);
  return status;
}

datamunge_status datamunge_nn_host_fill(
    void* output, datamunge_nn_HostLayout target, const void* pattern, size_t width,
    const int64_t* shape, size_t rank) {
  HostJob job = {.input = pattern, .output = output, .target = target, .shape = shape,
                 .rank = rank, .width = width, .fill = true};
  return host_run(&job, false);
}

datamunge_status datamunge_nn_host_accumulate(
    const void* input, datamunge_nn_HostLayout source, void* output, datamunge_nn_HostLayout target,
    int dtype, const int64_t* shape, size_t rank) {
  const datamunge_nn_HostRow row = datamunge_nn_host_accumulator(dtype);
  if (!row)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "host storage: unknown dtype");
  HostJob job = {.input = input, .output = output, .source = source, .target = target,
                 .shape = shape, .rank = rank, .width = datamunge_nn_dtype_size_inline(dtype), .row = row};
  return host_run(&job, false);
}
