/** @file reduce.c
 *  @brief Packed CPU reductions preserving accumulation order and dtype promotion. */
#include <datamunge/base/alloc.h>
#include <datamunge/nn/parallel.h>
#include <datamunge/nn/reduce.h>
#include <stdlib.h>

#include "dtype_impl.h"
#include "shape_impl.h"
#include "vector_math.h"

datamunge_status datamunge_nn_reduce_plan(
    const int64_t*           shape,
    const int64_t*           strides,
    size_t                   rank,
    const int64_t*           axes,
    size_t                   count,
    int64_t*                 perm_shape,
    int64_t*                 perm_strides,
    int64_t*                 keep_shape,
    datamunge_nn_ReducePlan* out) {
  if (count > rank || !out || (count && !axes) ||
      (rank && (!shape || !strides || !perm_shape || !perm_strides || !keep_shape)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "reduction: missing layout or axes");
  if (rank > (size_t)INT64_MAX)
    return datamunge_error(DATAMUNGE_OVERFLOW, "reduction: tensor rank overflow");
  const size_t kept    = rank - count;
  bool         leading = count != 0, trailing = true;
  for (size_t i = 0; i < count; ++i) {
    if (axes[i] < 0 || (uint64_t)axes[i] >= rank || (i && axes[i - 1] >= axes[i]))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "reduction: invalid or repeated axis");
    leading  = leading && (size_t)axes[i] == i;
    trailing = trailing && (size_t)axes[i] == kept + i;
  }
  size_t free_axis = 0, reduced = 0;
  for (size_t i = 0; i < rank; ++i) {
    const bool   selected = reduced < count && (size_t)axes[reduced] == i;
    const size_t to       = selected ? kept + reduced++ : free_axis++;
    keep_shape[i]         = selected ? 1 : shape[i];
    perm_shape[to]        = shape[i];
    perm_strides[to]      = strides[i];
  }
  int64_t rows = 0, width = 0;
  DATAMUNGE_TRY(datamunge_nn_shape_numel_inline(perm_shape, kept, &rows));
  DATAMUNGE_TRY(
      datamunge_nn_shape_numel_inline(count ? perm_shape + kept : perm_shape, count, &width));
  *out = (datamunge_nn_ReducePlan){rows, width, kept, leading, trailing};
  return DATAMUNGE_OK;
}

/** @brief Arguments shared by independent row reduction or scan tasks. */
typedef struct PackedJob {
  const void* input;     /**< Packed input values. */
  const void* auxiliary; /**< Optional second input, used by the softmax VJP. */
  void*       output;    /**< Caller-owned packed result. */
  int64_t     rows;      /**< Number of independent groups. */
  int64_t     width;     /**< Elements along each reduction axis. */
  bool        exclusive; /**< Exclude the current element from its prefix. */
  bool        reverse;   /**< Read each prefix from the end of the axis. */
} PackedJob;

/** @brief Check addressable input and output extents before pointer arithmetic. */
static datamunge_status
check_packed(const PackedJob* job, size_t input_width, size_t output_width, bool result_rows) {
  if (job->rows < 0 || job->width < 0 || !input_width || !output_width)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "reduction: invalid dimensions or dtype");
  if (!job->rows)
    return DATAMUNGE_OK;
  const uint64_t rows  = (uint64_t)job->rows;
  const uint64_t width = (uint64_t)job->width;
  if ((width && (rows > SIZE_MAX / input_width / width || rows > INT64_MAX / width)) ||
      (result_rows ? rows > SIZE_MAX / output_width
                   : width && rows > SIZE_MAX / output_width / width))
    return datamunge_error(DATAMUNGE_OVERFLOW, "reduction: packed byte count overflow");
  if ((width && !job->input) || ((width || result_rows) && !job->output))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "reduction: missing row buffers");
  return DATAMUNGE_OK;
}

/** @brief Reuse the tensor pool and the original minimum number of elements per task. */
static datamunge_status run_rows(PackedJob* job, datamunge_nn_ParallelTask kernel) {
  const int64_t grain = job->width > 1 ? 32768 / job->width : 32768;
  return datamunge_nn_parallel_for(0, job->rows, grain > 1 ? grain : 1, kernel, job);
}

/** @brief Instantiate a simple row fold and a streamed column fold with the same update. */
#define FOLD_ROWS(NAME, T, ACC, OUT, INIT, STEP)                                     \
  static datamunge_status NAME##_rows(void* userdata, int64_t first, int64_t last) { \
    const PackedJob* job    = userdata;                                              \
    OUT* restrict dst       = job->output;                                           \
    const T* restrict input = job->input;                                            \
    const int64_t width     = job->width;                                            \
    for (int64_t row = first; row < last; ++row) {                                   \
      ACC      acc = (INIT);                                                         \
      const T* src = width ? input + row * width : input;                            \
      for (int64_t i = 0; i < width; ++i) {                                          \
        const T value = src[i];                                                      \
        acc           = (STEP);                                                      \
      }                                                                              \
      dst[row] = (OUT)acc;                                                           \
    }                                                                                \
    return DATAMUNGE_OK;                                                             \
  }

/** @brief Generate a fold over independent groups stored down columns. */
#define FOLD_COLUMNS(NAME, T, ACC, INIT, STEP)                   \
  static datamunge_status NAME##_columns(const PackedJob* job) { \
    const int64_t rows = job->rows, width = job->width;          \
    ACC* restrict accum     = job->output;                       \
    const T* restrict input = job->input;                        \
    for (int64_t row = 0; row < rows; ++row)                     \
      accum[row] = (INIT);                                       \
    for (int64_t i = 0; i < width; ++i) {                        \
      const T* src = input + i * rows;                           \
      for (int64_t row = 0; row < rows; ++row) {                 \
        const ACC acc   = accum[row];                            \
        const T   value = src[row];                              \
        accum[row]      = (STEP);                                \
      }                                                          \
    }                                                            \
    return DATAMUNGE_OK;                                         \
  }

/** @brief Generate kernels for both packed layouts. */
#define FOLD(NAME, T, ACC, OUT, INIT, STEP) \
  FOLD_ROWS(NAME, T, ACC, OUT, INIT, STEP)  \
  FOLD_COLUMNS(NAME, T, ACC, INIT, STEP)

/** @brief Promote the Float32 input before adding it to a widened accumulator. */
#define WIDE_ADD(acc, value) ((acc) + (double)(value))
/** @brief Promote the Float32 input before multiplying it into a widened accumulator. */
#define WIDE_MUL(acc, value) ((acc) * (double)(value))

/** @brief Stream four input slices per pass over the widened accumulators. */
#define FOLD_WIDE_COLUMNS(NAME, INIT, STEP)                                                       \
  static datamunge_status NAME##_columns(const PackedJob* job) {                                  \
    const int64_t rows = job->rows, width = job->width;                                           \
    const float* restrict input = job->input;                                                     \
    float* restrict dst         = job->output;                                                    \
    double local[128];                                                                            \
    if ((uint64_t)rows > SIZE_MAX / sizeof(double))                                               \
      return datamunge_error(DATAMUNGE_OVERFLOW, "reduction: column workspace size");             \
    double* restrict accum = rows <= 128 ? local : datamunge_alloc((size_t)rows * sizeof *accum); \
    if (!accum)                                                                                   \
      return datamunge_error(DATAMUNGE_NO_MEMORY, "reduction: column workspace");                 \
    for (int64_t row = 0; row < rows; ++row)                                                      \
      accum[row] = (INIT);                                                                        \
                                                                                                  \
    int64_t i = 0;                                                                                \
    for (; i <= width - 4; i += 4) {                                                              \
      const float* a = input + i * rows;                                                          \
      const float* b = a + rows;                                                                  \
      const float* c = b + rows;                                                                  \
      const float* d = c + rows;                                                                  \
      for (int64_t row = 0; row < rows; ++row)                                                    \
        accum[row] = STEP(STEP(STEP(STEP(accum[row], a[row]), b[row]), c[row]), d[row]);          \
    }                                                                                             \
    for (; i < width; ++i) {                                                                      \
      const float* src = input + i * rows;                                                        \
      for (int64_t row = 0; row < rows; ++row)                                                    \
        accum[row] = STEP(accum[row], src[row]);                                                  \
    }                                                                                             \
    for (int64_t row = 0; row < rows; ++row)                                                      \
      dst[row] = (float)accum[row];                                                               \
    if (accum != local)                                                                           \
      datamunge_free(accum);                                                                      \
    return DATAMUNGE_OK;                                                                          \
  }

FOLD(sum_b, uint8_t, int64_t, int64_t, 0, acc + (value != 0))
FOLD(sum_i32, uint32_t, uint32_t, uint32_t, 0, acc + value)
FOLD(sum_i64, uint64_t, uint64_t, uint64_t, 0, acc + value)
FOLD_WIDE_COLUMNS(sum_f32, 0, WIDE_ADD)
FOLD_COLUMNS(sum_f64, double, double, 0, acc + value)

FOLD(prod_b, uint8_t, int64_t, int64_t, 1, acc*(value != 0))
FOLD(prod_i32, uint32_t, uint32_t, uint32_t, 1, acc* value)
FOLD(prod_i64, uint64_t, uint64_t, uint64_t, 1, acc* value)
FOLD_ROWS(prod_f32, float, double, float, 1, acc*(double)value)
/* Keep the widened product kernel aligned when the surrounding GCC code changes. */
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC push_options
#pragma GCC optimize("align-functions=64")
#endif
FOLD_WIDE_COLUMNS(prod_f32, 1, WIDE_MUL)
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#endif
FOLD(prod_f64, double, double, double, 1, acc* value)
#undef FOLD_WIDE_COLUMNS
#undef WIDE_ADD
#undef WIDE_MUL

FOLD(max_b, uint8_t, uint8_t, uint8_t, 0, (acc || value))
FOLD(max_i32, int32_t, int32_t, int32_t, INT32_MIN, value > acc ? value : acc)
FOLD(max_i64, int64_t, int64_t, int64_t, INT64_MIN, value > acc ? value : acc)
FOLD_COLUMNS(max_f32, float, float, -INFINITY, isnan(value) || value > acc ? value : acc)
FOLD_COLUMNS(max_f64, double, double, -INFINITY, isnan(value) || value > acc ? value : acc)

FOLD(min_b, uint8_t, uint8_t, uint8_t, 1, (acc && value))
FOLD(min_i32, int32_t, int32_t, int32_t, INT32_MAX, value < acc ? value : acc)
FOLD(min_i64, int64_t, int64_t, int64_t, INT64_MAX, value < acc ? value : acc)
FOLD(min_f32, float, float, float, INFINITY, isnan(value) || value < acc ? value : acc)
FOLD(min_f64, double, double, double, INFINITY, isnan(value) || value < acc ? value : acc)

/** @brief Stop testing each contiguous row when its Boolean result is known. */
#define PREDICATE_ROWS(NAME, T, ALL)                                                 \
  static datamunge_status NAME##_rows(void* userdata, int64_t first, int64_t last) { \
    const PackedJob* job   = userdata;                                               \
    const T*         src   = job->input;                                             \
    uint8_t*         dst   = job->output;                                            \
    const int64_t    width = job->width;                                             \
    for (int64_t row = first; row < last; ++row) {                                   \
      const T* input = width ? src + row * width : src;                              \
      int64_t  i     = 0;                                                            \
      while (i < width && (input[i] != 0) == (ALL))                                  \
        ++i;                                                                         \
      dst[row] = (uint8_t)((i == width) == (ALL));                                   \
    }                                                                                \
    return DATAMUNGE_OK;                                                             \
  }

/** @brief Generate any, all, and count-nonzero kernels for one dtype. */
#define PREDICATES(KIND, T)                                     \
  PREDICATE_ROWS(any_##KIND, T, false)                          \
  PREDICATE_ROWS(all_##KIND, T, true)                           \
  FOLD_COLUMNS(any_##KIND, T, uint8_t, 0, (acc | (value != 0))) \
  FOLD_COLUMNS(all_##KIND, T, uint8_t, 1, (acc & (value != 0))) \
  FOLD(count_##KIND, T, int64_t, int64_t, 0, acc + (value != 0))

PREDICATES(b, uint8_t)
PREDICATES(i32, int32_t)
PREDICATES(i64, int64_t)
PREDICATES(f32, float)
PREDICATES(f64, double)
#undef PREDICATES
#undef PREDICATE_ROWS
#undef FOLD
#undef FOLD_ROWS
#undef FOLD_COLUMNS

/** @brief Reduce contiguous rows with the original architecture-specific vector kernels. */
#define VECTOR_ROWS(NAME, TYPE, FN)                                           \
  static datamunge_status NAME(void* userdata, int64_t first, int64_t last) { \
    const PackedJob* job = userdata;                                          \
    const TYPE*      src = job->input;                                        \
    TYPE*            dst = job->output;                                       \
    for (int64_t r = first; r < last; ++r)                                    \
      dst[r] = (TYPE)FN(job->width ? src + r * job->width : src, job->width); \
    return DATAMUNGE_OK;                                                      \
  }

VECTOR_ROWS(sum_fast_f32, float, datamunge_nn_sum_f32)
VECTOR_ROWS(sum_fast_f64, double, datamunge_nn_sum_f64)
VECTOR_ROWS(max_fast_f32, float, datamunge_nn_max_f32)
VECTOR_ROWS(max_fast_f64, double, datamunge_nn_max_f64)
#undef VECTOR_ROWS

/** @brief Select separate packed-row and streamed-column implementations. */
typedef struct FoldKernels {
  datamunge_nn_ParallelTask rows;                    /**< Kernel for groups stored contiguously. */
  datamunge_status (*columns)(const PackedJob* job); /**< Kernel for interleaved groups. */
} FoldKernels;

/** @brief Select the row and column kernels with the same stem. */
#define ENTRY(NAME) {NAME##_rows, NAME##_columns}
/** @brief Select a specialized row kernel with the standard column kernel. */
#define SPECIAL(ROWS, COLUMNS) {ROWS, COLUMNS##_columns}
/** @brief Reduction kernels indexed by operation and dtype. */
static const FoldKernels folds[7][5] = {
    [DATAMUNGE_NN_SUM] =
        {ENTRY(sum_b),
         ENTRY(sum_i32),
         ENTRY(sum_i64),
         SPECIAL(sum_fast_f32, sum_f32),
         SPECIAL(sum_fast_f64, sum_f64)},
    [DATAMUNGE_NN_PRODUCT] =
        {ENTRY(prod_b), ENTRY(prod_i32), ENTRY(prod_i64), ENTRY(prod_f32), ENTRY(prod_f64)},
    [DATAMUNGE_NN_MAXIMUM] =
        {ENTRY(max_b),
         ENTRY(max_i32),
         ENTRY(max_i64),
         SPECIAL(max_fast_f32, max_f32),
         SPECIAL(max_fast_f64, max_f64)},
    [DATAMUNGE_NN_MINIMUM] =
        {ENTRY(min_b), ENTRY(min_i32), ENTRY(min_i64), ENTRY(min_f32), ENTRY(min_f64)},
    [DATAMUNGE_NN_ANY] =
        {ENTRY(any_b), ENTRY(any_i32), ENTRY(any_i64), ENTRY(any_f32), ENTRY(any_f64)},
    [DATAMUNGE_NN_ALL] =
        {ENTRY(all_b), ENTRY(all_i32), ENTRY(all_i64), ENTRY(all_f32), ENTRY(all_f64)},
    [DATAMUNGE_NN_COUNT_NONZERO] =
        {ENTRY(count_b), ENTRY(count_i32), ENTRY(count_i64), ENTRY(count_f32), ENTRY(count_f64)},
};
#undef SPECIAL
#undef ENTRY

datamunge_status datamunge_nn_reduce_packed(
    const void*           input,
    void*                 output,
    int                   dtype,
    int64_t               rows,
    int64_t               width,
    bool                  columns,
    datamunge_nn_ReduceOp operation) {
  if ((unsigned int)operation > DATAMUNGE_NN_COUNT_NONZERO)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "reduction: invalid operation");
  const size_t input_width  = datamunge_nn_dtype_size_inline(dtype);
  size_t       output_width = input_width;
  if (operation == DATAMUNGE_NN_ANY || operation == DATAMUNGE_NN_ALL)
    output_width = 1;
  else if (
      operation == DATAMUNGE_NN_COUNT_NONZERO ||
      (dtype == DATAMUNGE_NN_BOOL &&
       (operation == DATAMUNGE_NN_SUM || operation == DATAMUNGE_NN_PRODUCT)))
    output_width = sizeof(int64_t);
  PackedJob job = {.input = input, .output = output, .rows = rows, .width = width};
  DATAMUNGE_TRY(check_packed(&job, input_width, output_width, true));
  if (!rows)
    return DATAMUNGE_OK;
  const FoldKernels kernel = folds[operation][dtype];
  return columns ? kernel.columns(&job) : run_rows(&job, kernel.rows);
}

/** @brief Find the earliest extreme value, stopping as soon as a NaN wins. */
#define ARG_ROWS(NAME, TYPE, NAN_TEST, CMP)                                   \
  static datamunge_status NAME(void* userdata, int64_t first, int64_t last) { \
    const PackedJob* job = userdata;                                          \
    const TYPE*      src = job->input;                                        \
    int64_t*         dst = job->output;                                       \
    for (int64_t r = first; r < last; ++r) {                                  \
      const TYPE* row   = src + r * job->width;                               \
      TYPE        value = row[0];                                             \
      int64_t     best  = 0;                                                  \
      for (int64_t i = 1; i < job->width && !NAN_TEST(value); ++i) {          \
        const TYPE candidate = row[i];                                        \
        if (NAN_TEST(candidate) || candidate CMP value) {                     \
          value = candidate;                                                  \
          best  = i;                                                          \
        }                                                                     \
      }                                                                       \
      dst[r] = best;                                                          \
    }                                                                         \
    return DATAMUNGE_OK;                                                      \
  }

/** @brief Generate argmax and argmin kernels for one dtype. */
#define ARG_PAIR(KIND, TYPE, NA)       \
  ARG_ROWS(argmax_##KIND, TYPE, NA, >) \
  ARG_ROWS(argmin_##KIND, TYPE, NA, <)

/** @brief Signal that integral dtypes have no NaN values. */
#define NEVER_NAN(x) false
ARG_PAIR(b, uint8_t, NEVER_NAN)
ARG_PAIR(i32, int32_t, NEVER_NAN)
ARG_PAIR(i64, int64_t, NEVER_NAN)
ARG_PAIR(f32, float, isnan)
ARG_PAIR(f64, double, isnan)
#undef NEVER_NAN
#undef ARG_PAIR
#undef ARG_ROWS

/** @brief Arg reduction kernels indexed by dtype and direction. */
static const datamunge_nn_ParallelTask arg_rows[5][2] = {
    {argmin_b, argmax_b},
    {argmin_i32, argmax_i32},
    {argmin_i64, argmax_i64},
    {argmin_f32, argmax_f32},
    {argmin_f64, argmax_f64},
};

datamunge_status datamunge_nn_arg_reduce_packed(
    const void* input,
    int64_t*    output,
    int         dtype,
    int64_t     rows,
    int64_t     width,
    bool        maximum) {
  if (!width)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, maximum ? "argmax: empty axis" : "argmin: empty axis");
  PackedJob job = {.input = input, .output = output, .rows = rows, .width = width};
  DATAMUNGE_TRY(check_packed(&job, datamunge_nn_dtype_size_inline(dtype), sizeof *output, true));
  return rows ? run_rows(&job, arg_rows[dtype][maximum]) : DATAMUNGE_OK;
}

/** @brief Scan each independent row without reordering its addition sequence. */
#define SCAN_ROWS(NAME, T, ACC, OUT, VALUE)                                   \
  static datamunge_status NAME(void* userdata, int64_t first, int64_t last) { \
    const PackedJob* job    = userdata;                                       \
    const T* restrict input = job->input;                                     \
    OUT* restrict output    = job->output;                                    \
    const int64_t width     = job->width;                                     \
    const bool    exclusive = job->exclusive, reverse = job->reverse;         \
    for (int64_t row = first; row < last; ++row) {                            \
      const T* src = input + row * width;                                     \
      OUT*     dst = output + row * width;                                    \
      ACC      acc = 0;                                                       \
      if (reverse) {                                                          \
        if (exclusive) {                                                      \
          for (int64_t i = width; i-- > 0;) {                                 \
            const T value = src[i];                                           \
            dst[i]        = (OUT)acc;                                         \
            acc += (VALUE);                                                   \
          }                                                                   \
        } else {                                                              \
          for (int64_t i = width; i-- > 0;) {                                 \
            const T value = src[i];                                           \
            acc += (VALUE);                                                   \
            dst[i] = (OUT)acc;                                                \
          }                                                                   \
        }                                                                     \
      } else if (exclusive) {                                                 \
        for (int64_t i = 0; i < width; ++i) {                                 \
          const T value = src[i];                                             \
          dst[i]        = (OUT)acc;                                           \
          acc += (VALUE);                                                     \
        }                                                                     \
      } else {                                                                \
        for (int64_t i = 0; i < width; ++i) {                                 \
          const T value = src[i];                                             \
          acc += (VALUE);                                                     \
          dst[i] = (OUT)acc;                                                  \
        }                                                                     \
      }                                                                       \
    }                                                                         \
    return DATAMUNGE_OK;                                                      \
  }

SCAN_ROWS(scan_b, uint8_t, int64_t, int64_t, value != 0)
SCAN_ROWS(scan_i32, uint32_t, uint32_t, uint32_t, value)
SCAN_ROWS(scan_i64, uint64_t, uint64_t, uint64_t, value)
SCAN_ROWS(scan_f32, float, double, float, (double)value)
SCAN_ROWS(scan_f64, double, double, double, value)
#undef SCAN_ROWS

/** @brief Prefix scan kernels for contiguous groups, indexed by dtype. */
static const datamunge_nn_ParallelTask scans[5] = {scan_b, scan_i32, scan_i64, scan_f32, scan_f64};

/** @brief Scan a strip of columns with independent, cache-local accumulators. */
enum { SCAN_STRIP = 64 /**< Independent columns visited in one scan tile. */ };
/** @brief Generate a prefix scan backend for interleaved groups. */
#define SCAN_COLUMNS(NAME, T, ACC, OUT, VALUE)                                                 \
  static datamunge_status NAME(void* userdata, int64_t first, int64_t last) {                  \
    const PackedJob* job    = userdata;                                                        \
    const T* restrict input = job->input;                                                      \
    OUT* restrict output    = job->output;                                                     \
    const int64_t rows      = job->rows;                                                       \
    for (int64_t strip = first; strip < last; ++strip) {                                       \
      const int64_t start             = strip * SCAN_STRIP;                                    \
      const int64_t count             = rows - start < SCAN_STRIP ? rows - start : SCAN_STRIP; \
      ACC           accum[SCAN_STRIP] = {0};                                                   \
      for (int64_t i = 0; i < job->width; ++i) {                                               \
        const int64_t k   = job->reverse ? job->width - 1 - i : i;                             \
        const T*      src = input + k * rows + start;                                          \
        OUT*          dst = output + k * rows + start;                                         \
        if (job->exclusive) {                                                                  \
          for (int64_t j = 0; j < count; ++j) {                                                \
            const T value = src[j];                                                            \
            dst[j]        = (OUT)accum[j];                                                     \
            accum[j] += (VALUE);                                                               \
          }                                                                                    \
        } else {                                                                               \
          for (int64_t j = 0; j < count; ++j) {                                                \
            const T value = src[j];                                                            \
            accum[j] += (VALUE);                                                               \
            dst[j] = (OUT)accum[j];                                                            \
          }                                                                                    \
        }                                                                                      \
      }                                                                                        \
    }                                                                                          \
    return DATAMUNGE_OK;                                                                       \
  }

SCAN_COLUMNS(scan_columns_b, uint8_t, int64_t, int64_t, value != 0)
SCAN_COLUMNS(scan_columns_i32, uint32_t, uint32_t, uint32_t, value)
SCAN_COLUMNS(scan_columns_i64, uint64_t, uint64_t, uint64_t, value)
SCAN_COLUMNS(scan_columns_f32, float, double, float, (double)value)
SCAN_COLUMNS(scan_columns_f64, double, double, double, value)
#undef SCAN_COLUMNS

/** @brief Prefix scan kernels for interleaved groups, indexed by dtype. */
static const datamunge_nn_ParallelTask column_scans[5] =
    {scan_columns_b, scan_columns_i32, scan_columns_i64, scan_columns_f32, scan_columns_f64};

datamunge_status datamunge_nn_cumsum_packed(
    const void* input,
    void*       output,
    int         dtype,
    int64_t     rows,
    int64_t     width,
    bool        columns,
    bool        exclusive,
    bool        reverse) {
  const size_t size = datamunge_nn_dtype_size_inline(dtype);
  PackedJob    job  = {
          .input     = input,
          .output    = output,
          .rows      = rows,
          .width     = width,
          .exclusive = exclusive,
          .reverse   = reverse};
  DATAMUNGE_TRY(
      check_packed(&job, size, dtype == DATAMUNGE_NN_BOOL ? sizeof(int64_t) : size, false));
  if (!rows || !width)
    return DATAMUNGE_OK;
  if (!columns)
    return run_rows(&job, scans[dtype]);
  const int64_t strips = 1 + (rows - 1) / SCAN_STRIP;
  const int64_t grain  = (32768 / SCAN_STRIP) / width;
  return datamunge_nn_parallel_for(0, strips, grain > 0 ? grain : 1, column_scans[dtype], &job);
}

/** @brief Normalize one row at a time, using the output for exponential scratch. */
#define NORMALIZE_ROWS(NAME, T, MAX, EXP, SUM, LOG, LOGARITHMIC)              \
  static datamunge_status NAME(void* userdata, int64_t first, int64_t last) { \
    const PackedJob* job    = userdata;                                       \
    const T*         source = job->input;                                     \
    T*               output = job->output;                                    \
    for (int64_t row = first; row < last; ++row) {                            \
      const T* src     = source + row * job->width;                           \
      T*       dst     = output + row * job->width;                           \
      const T  largest = MAX(src, job->width);                                \
      for (int64_t i = 0; i < job->width; ++i)                                \
        dst[i] = src[i] - largest;                                            \
      EXP(dst, dst, job->width);                                              \
      const T total = (T)SUM(dst, job->width);                                \
      if (LOGARITHMIC) {                                                      \
        const T log_total = LOG(total);                                       \
        for (int64_t i = 0; i < job->width; ++i)                              \
          dst[i] = (src[i] - largest) - log_total;                            \
      } else {                                                                \
        for (int64_t i = 0; i < job->width; ++i)                              \
          dst[i] /= total;                                                    \
      }                                                                       \
    }                                                                         \
    return DATAMUNGE_OK;                                                      \
  }

/** @cond */
NORMALIZE_ROWS(
    softmax_f32,
    float,
    datamunge_nn_max_f32,
    datamunge_nn_exp_f32,
    datamunge_nn_sum_f32,
    logf,
    false)
NORMALIZE_ROWS(
    softmax_f64,
    double,
    datamunge_nn_max_f64,
    datamunge_nn_exp_f64,
    datamunge_nn_sum_f64,
    log,
    false)
NORMALIZE_ROWS(
    log_softmax_f32,
    float,
    datamunge_nn_max_f32,
    datamunge_nn_exp_f32,
    datamunge_nn_sum_f32,
    logf,
    true)
NORMALIZE_ROWS(
    log_softmax_f64,
    double,
    datamunge_nn_max_f64,
    datamunge_nn_exp_f64,
    datamunge_nn_sum_f64,
    log,
    true)
#undef NORMALIZE_ROWS
/** @endcond */

/** @brief Packed normalization kernels indexed by dtype and logarithmic mode. */
static const datamunge_nn_ParallelTask normalize_rows[2][2] = {
    {softmax_f32, log_softmax_f32},
    {softmax_f64, log_softmax_f64},
};

datamunge_status datamunge_nn_softmax_packed(
    const void* input,
    void*       output,
    int         dtype,
    int64_t     rows,
    int64_t     width,
    bool        logarithmic) {
  if (!datamunge_nn_dtype_is_floating(dtype) || width <= 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "softmax: invalid dimension or dtype");
  PackedJob    job  = {.input = input, .output = output, .rows = rows, .width = width};
  const size_t size = datamunge_nn_dtype_size_inline(dtype);
  DATAMUNGE_TRY(check_packed(&job, size, size, false));
  return rows ? run_rows(&job, normalize_rows[dtype == DATAMUNGE_NN_FLOAT64][logarithmic])
              : DATAMUNGE_OK;
}

#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC optimize("fp-contract=off")
#endif

/** @brief Round products in the element dtype before summing in double precision. */
#define VJP_ROWS(NAME, T)                                                     \
  static datamunge_status NAME(void* userdata, int64_t first, int64_t last) { \
    const PackedJob* job   = userdata;                                        \
    const T*         g     = job->input;                                      \
    const T*         p     = job->auxiliary;                                  \
    T*               out   = job->output;                                     \
    const int64_t    width = job->width;                                      \
    for (int64_t row = first; row < last; ++row) {                            \
      const int64_t start    = row * width;                                   \
      double        lanes[8] = {0};                                           \
      int64_t       i        = 0;                                             \
      for (; width - i >= 8; i += 8)                                          \
        for (int lane = 0; lane < 8; ++lane) {                                \
          const T product = g[start + i + lane] * p[start + i + lane];        \
          lanes[lane] += (double)product;                                     \
        }                                                                     \
      double total = ((lanes[0] + lanes[1]) + (lanes[2] + lanes[3])) +        \
                     ((lanes[4] + lanes[5]) + (lanes[6] + lanes[7]));         \
      for (; i < width; ++i) {                                                \
        const T product = g[start + i] * p[start + i];                        \
        total += (double)product;                                             \
      }                                                                       \
      const T dot = (T)total;                                                 \
      for (i = 0; i < width; ++i) {                                           \
        const T difference = g[start + i] - dot;                              \
        out[start + i]     = p[start + i] * difference;                       \
      }                                                                       \
    }                                                                         \
    return DATAMUNGE_OK;                                                      \
  }

VJP_ROWS(vjp_f32, float)
VJP_ROWS(vjp_f64, double)
#undef VJP_ROWS

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#endif

datamunge_status datamunge_nn_softmax_vjp_packed(
    const void* seed,
    const void* probabilities,
    void*       output,
    int         dtype,
    int64_t     rows,
    int64_t     width) {
  if (!datamunge_nn_dtype_is_floating(dtype) || width <= 0 || (rows && !probabilities))
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "softmax backward: invalid dimension, dtype, or probabilities");
  PackedJob job = {
      .input = seed, .auxiliary = probabilities, .output = output, .rows = rows, .width = width};
  const size_t size = datamunge_nn_dtype_size_inline(dtype);
  DATAMUNGE_TRY(check_packed(&job, size, size, false));
  return rows ? run_rows(&job, dtype == DATAMUNGE_NN_FLOAT32 ? vjp_f32 : vjp_f64) : DATAMUNGE_OK;
}

datamunge_status
datamunge_nn_reduce_axis_last(size_t rank, size_t axis, int64_t* permutation, int64_t* inverse) {
  if (axis >= rank || rank > INT64_MAX || !permutation || !inverse)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "reduction: invalid axis or permutation buffers");
  size_t next = 0;
  for (size_t i = 0; i < rank; ++i)
    if (i != axis) {
      permutation[next] = (int64_t)i;
      inverse[i]        = (int64_t)next++;
    }
  permutation[next] = (int64_t)axis;
  inverse[axis]     = (int64_t)next;
  return DATAMUNGE_OK;
}

/** @brief Local cursor and first status for one formula's tensor workspace. */
typedef struct Formula {
  const datamunge_nn_ReduceBackend* backend; /**< Borrowed recording primitives. */
  size_t                            next;    /**< Next unused temporary slot. */
  datamunge_status                  status;  /**< First primitive error. */
} Formula;

/** @brief Apply a primitive only while every previous step has succeeded. */
static size_t step(Formula* f, datamunge_nn_ReduceStep op) {
  if (f->status != DATAMUNGE_OK)
    return 0;
  if (f->next == DATAMUNGE_NN_REDUCE_SLOTS) {
    f->status = datamunge_error(DATAMUNGE_LENGTH_ERROR, "reduction: formula workspace exhausted");
    return 0;
  }
  const size_t slot = f->next++;
  f->status         = f->backend->apply(f->backend->user, slot, op);
  return slot;
}

/** @brief Execute an elementwise unary primitive. */
#define UNARY(f, primitive, x) \
  step(f, (datamunge_nn_ReduceStep){.op = DATAMUNGE_NN_REDUCE_OP_##primitive, .a = x})
/** @brief Execute an elementwise binary primitive. */
#define BINARY(f, primitive, x, y) \
  step(f, (datamunge_nn_ReduceStep){.op = DATAMUNGE_NN_REDUCE_OP_##primitive, .a = x, .b = y})
/** @brief Execute a primitive with an optional directional reduction. */
#define REDUCE(f, primitive, x, keep) \
  step(                               \
      f,                              \
      (datamunge_nn_ReduceStep){      \
          .op = DATAMUNGE_NN_REDUCE_OP_##primitive, .a = x, .keepdims = keep})
/** @brief Execute a primitive with a scalar operand. */
#define SCALAR(f, primitive, x, y, n) \
  step(                               \
      f,                              \
      (datamunge_nn_ReduceStep){      \
          .op = DATAMUNGE_NN_REDUCE_OP_##primitive, .a = x, .b = y, .number = n})

/** @brief Notify the backend when a successful temporary will no longer be read. */
static void discard(Formula* f, size_t slot) {
  if (f->status == DATAMUNGE_OK && f->backend->discard)
    f->backend->discard(f->backend->user, slot);
}

/** @brief Redistribute a seed uniformly over the original values tied at the extremum. */
static size_t extremum_vjp(Formula* f) {
  const size_t value = UNARY(f, RESHAPE, 1);
  const size_t mask  = BINARY(f, EQUAL, 0, value);
  discard(f, value);
  const size_t typed = BINARY(f, CAST_LIKE, mask, 0);
  const size_t count = REDUCE(f, SUM, typed, true);
  discard(f, typed);
  const size_t seed  = UNARY(f, RESHAPE, 2);
  const size_t share = BINARY(f, DIV, seed, count);
  discard(f, seed);
  const size_t expanded = UNARY(f, BROADCAST, share);
  return SCALAR(f, WHERE_ELSE, mask, expanded, 0);
}

/** @brief Compute product derivatives separately for groups with zero, one or multiple zeros. */
static size_t product_vjp(Formula* f) {
  const size_t zero       = SCALAR(f, EQUAL_SCALAR, 0, 0, 0);
  const size_t indicators = UNARY(f, CAST_INT64, zero);
  const size_t zeros      = REDUCE(f, SUM, indicators, true);
  discard(f, indicators);
  const size_t detached = UNARY(f, DETACH, 0);
  const size_t replaced = step(
      f,
      (datamunge_nn_ReduceStep){.op      = DATAMUNGE_NN_REDUCE_OP_WHERE_THEN,
                                .a       = zero,
                                .b       = detached,
                                .number  = 1,
                                .no_grad = true});
  const size_t product = step(
      f,
      (datamunge_nn_ReduceStep){
          .op = DATAMUNGE_NN_REDUCE_OP_PRODUCT, .a = replaced, .keepdims = true, .no_grad = true});
  discard(f, replaced);
  const size_t safe     = SCALAR(f, WHERE_THEN, zero, 0, 1);
  const size_t no_zero  = SCALAR(f, EQUAL_SCALAR, zeros, 0, 0);
  const size_t one_zero = SCALAR(f, EQUAL_SCALAR, zeros, 0, 1);
  const size_t out      = UNARY(f, RESHAPE, 1);
  const size_t quotient = BINARY(f, DIV, out, safe);
  const size_t nonzero  = SCALAR(f, WHERE_ELSE, no_zero, quotient, 0);
  const size_t expanded = UNARY(f, BROADCAST, product);
  const size_t at_zero  = SCALAR(f, WHERE_ELSE, one_zero, expanded, 0);
  const size_t local    = step(
      f,
      (datamunge_nn_ReduceStep){
             .op = DATAMUNGE_NN_REDUCE_OP_WHERE, .a = zero, .b = at_zero, .c = nonzero});
  const size_t seed  = UNARY(f, RESHAPE, 2);
  const size_t tiled = UNARY(f, BROADCAST, seed);
  return BINARY(f, MUL, tiled, local);
}

/** @brief Operand slots are passed by value in the C workspace. */
typedef size_t ReduceOperand;
/** @brief Results identify newly computed slots in the C workspace. */
typedef size_t ReduceValue;
/** @brief Forward formulas use the same status and primitives as the backward workspace. */
typedef Formula ReduceContext;

/** @brief Request the backend floating conversion. */
static size_t reduce_float(Formula* f, size_t x) {
  return UNARY(f, FLOAT, x);
}

/** @brief Request the backend tensor sum. */
static size_t reduce_sum(Formula* f, size_t x, bool keepdims) {
  return REDUCE(f, SUM, x, keepdims);
}

/** @brief Request the sum of the axes already selected by the mean caller. */
static size_t reduce_mean_sum(Formula* f, size_t x, bool keepdims) {
  return reduce_sum(f, x, keepdims);
}

/** @brief Request the backend tensor average. */
static size_t reduce_average(Formula* f, size_t x, bool keepdims) {
  return REDUCE(f, MEAN, x, keepdims);
}

/** @brief Request division by the reduced extent in the backend dtype. */
static size_t reduce_count_div(Formula* f, size_t x, int64_t count) {
  return SCALAR(f, COUNT_DIV, x, 0, (double)count);
}

/** @brief Request the backend elementwise difference. */
static size_t reduce_sub(Formula* f, size_t x, size_t y) {
  return BINARY(f, SUB, x, y);
}

/** @brief Request the backend elementwise square. */
static size_t reduce_square(Formula* f, size_t x) {
  return UNARY(f, SQUARE, x);
}

/** @brief Request the backend elementwise square root. */
static size_t reduce_sqrt(Formula* f, size_t x) {
  return UNARY(f, SQRT, x);
}

/** @brief Request a detached handle to the input. */
static size_t reduce_detach(Formula* f, size_t x) {
  return UNARY(f, DETACH, x);
}

/** @brief Request the maximum along the backend reduction axes. */
static size_t reduce_max(Formula* f, size_t x) {
  return REDUCE(f, MAX, x, true);
}

/** @brief Compute the stabilization shift without recording it for autodiff. */
static size_t reduce_finite_max(Formula* f, size_t x) {
  const size_t source  = reduce_detach(f, x);
  const size_t maximum = step(
      f,
      (datamunge_nn_ReduceStep){
          .op = DATAMUNGE_NN_REDUCE_OP_MAX, .a = source, .keepdims = true, .no_grad = true});
  discard(f, source);
  const size_t finite = step(
      f,
      (datamunge_nn_ReduceStep){
          .op = DATAMUNGE_NN_REDUCE_OP_IS_FINITE, .a = maximum, .no_grad = true});
  const size_t result = step(
      f,
      (datamunge_nn_ReduceStep){
          .op = DATAMUNGE_NN_REDUCE_OP_WHERE_ELSE, .a = finite, .b = maximum, .no_grad = true});
  discard(f, finite);
  discard(f, maximum);
  return result;
}

/** @brief Request an elementwise exponential. */
static size_t reduce_exp(Formula* f, size_t x) {
  return UNARY(f, EXP, x);
}

/** @brief Request an elementwise logarithm. */
static size_t reduce_log(Formula* f, size_t x) {
  return UNARY(f, LOG, x);
}

/** @brief Request the backend elementwise sum. */
static size_t reduce_add(Formula* f, size_t x, size_t y) {
  return BINARY(f, ADD, x, y);
}

/** @brief Request the backend elementwise product. */
static size_t reduce_mul(Formula* f, size_t x, size_t y) {
  return BINARY(f, MUL, x, y);
}

/** @brief Request the backend elementwise quotient. */
static size_t reduce_div(Formula* f, size_t x, size_t y) {
  return BINARY(f, DIV, x, y);
}

/** @brief Remove the reduced axes from the returned tensor. */
static size_t reduce_squeeze(Formula* f, size_t x) {
  return UNARY(f, SQUEEZE, x);
}

#include "reduce_impl.h"

datamunge_status datamunge_nn_reduce_axes(
    size_t         rank,
    const int64_t* axes,
    size_t         count,
    const char*    operation,
    int64_t*       out) {
  if (!operation || rank > INT64_MAX || (count && !axes) || ((rank || count) && !out))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "reduction: missing axis buffers");
  return datamunge_nn_reduce_axes_inline(rank, axes, count, operation, out);
}

datamunge_status datamunge_nn_reduce_elements(
    const int64_t* shape,
    size_t         rank,
    const int64_t* axes,
    size_t         count,
    const char*    operation,
    int64_t*       out) {
  if ((rank && !shape) || (count && !axes) || !out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "reduction: missing shape, axes or count");
  return datamunge_nn_reduce_elements_inline(shape, rank, axes, count, operation, out);
}

/** @brief Schedule each reduction formula using the supplied primitives. */
static size_t
evaluate(Formula* f, datamunge_nn_ReduceFormula formula, bool keepdims, int64_t count) {
  switch (formula) {
    case DATAMUNGE_NN_REDUCE_MEAN:
      return reduce_mean(f, 0, keepdims, count);
    case DATAMUNGE_NN_REDUCE_VARIANCE:
      return reduce_variance(f, 0, keepdims, false);
    case DATAMUNGE_NN_REDUCE_STD_DEV:
      return reduce_variance(f, 0, keepdims, true);
    case DATAMUNGE_NN_REDUCE_NORM:
      return reduce_norm(f, 0, keepdims);
    case DATAMUNGE_NN_REDUCE_LOGSUMEXP:
      return reduce_logsumexp(f, 0, keepdims);
    case DATAMUNGE_NN_REDUCE_SOFTMAX:
      return reduce_normalize(f, 0, false);
    case DATAMUNGE_NN_REDUCE_LOGSOFTMAX:
      return reduce_normalize(f, 0, true);
    case DATAMUNGE_NN_REDUCE_EXTREMUM_VJP:
      return extremum_vjp(f);
    case DATAMUNGE_NN_REDUCE_PRODUCT_VJP:
      return product_vjp(f);
    case DATAMUNGE_NN_REDUCE_SOFTMAX_VJP:
      return reduce_normalization_vjp(f, 0, 1, false);
    case DATAMUNGE_NN_REDUCE_LOGSOFTMAX_VJP:
      return reduce_normalization_vjp(f, 0, 1, true);
  }
  f->status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "reduction: unrecognized formula");
  return 0;
}

datamunge_status datamunge_nn_reduce_formula(
    datamunge_nn_ReduceFormula        formula,
    const datamunge_nn_ReduceBackend* backend,
    bool                              keepdims,
    int64_t                           count,
    size_t*                           out) {
  if (!backend || !backend->apply || !out)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "reduction: missing formula backend or output");
  Formula      f      = {backend, 3, DATAMUNGE_OK};
  const size_t result = evaluate(&f, formula, keepdims, count);
  if (f.status == DATAMUNGE_OK)
    *out = result;
  return f.status;
}

#undef SCALAR
#undef REDUCE
#undef BINARY
#undef UNARY
