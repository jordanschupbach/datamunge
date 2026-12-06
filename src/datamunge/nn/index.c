/** @file index.c
 *  @brief Native CPU block gathering, scattering and coordinate translation. */
#include <datamunge/base/alloc.h>
#include <datamunge/nn/index.h>
#include <inttypes.h>
#include <math.h>
#include <string.h>

#include "dtype_impl.h"
#include "host_storage_impl.h"

/** @brief Match the tensor API's out-of-range diagnostics. */
static datamunge_status invalid_index(int64_t index, int64_t extent, const char* operation) {
  return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "%s: index %" PRId64 " out of range for axis of size %" PRId64,
                         operation, index, extent);
}

datamunge_status datamunge_nn_resolve_indices(
    const int64_t* indices, int64_t* out, size_t count, int64_t extent, bool drop, const char* operation) {
  if ((count && (!indices || !out)) || extent < 0 || !operation)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "resolve_indices: invalid arguments");
  for (size_t k = 0; k < count; ++k) {
    const int64_t index = indices[k];
    const int64_t resolved = index < 0 && !drop ? index + extent : index;
    if (resolved < 0 || resolved >= extent) {
      if (!drop)
        return invalid_index(index, extent, operation);
      out[k] = -1;
    } else {
      out[k] = resolved;
    }
  }
  return DATAMUNGE_OK;
}

/** @brief Validate sizes once per call before using unchecked packed block offsets. */
static datamunge_status block_size(size_t outer, size_t max_axis, size_t inner, size_t width, size_t* bytes) {
  if (width != 1 && width != 4 && width != 8)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "index: unsupported element width");
  *bytes = 0;
  if (!outer || !max_axis || !inner)
    return DATAMUNGE_OK;
  if (inner > SIZE_MAX / width || max_axis > SIZE_MAX / (inner * width) ||
      outer > SIZE_MAX / (max_axis * inner * width))
    return datamunge_error(DATAMUNGE_OVERFLOW, "index: tensor byte count overflow");
  *bytes = inner * width;
  return DATAMUNGE_OK;
}

/** @brief Check resolved positions supplied by a C caller. */
static datamunge_status check_positions(const int64_t* indices, size_t count, size_t extent) {
  if (count && !indices)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "index: missing positions");
  for (size_t k = 0; k < count; ++k)
    if (indices[k] < -1 || (indices[k] >= 0 && (uint64_t)indices[k] >= extent))
      return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "index: resolved position out of range");
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_gather_blocks(
    const void* input, void* output, size_t outer, size_t extent, size_t inner,
    const int64_t* indices, size_t count, size_t width) {
  size_t bytes = 0;
  DATAMUNGE_TRY(block_size(outer, extent > count ? extent : count, inner, width, &bytes));
  DATAMUNGE_TRY(check_positions(indices, count, extent));
  if (!bytes || !count)
    return DATAMUNGE_OK;
  if (!output || (extent && !input))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "gather: missing buffer");
  const unsigned char* src = input;
  unsigned char* dst = output;
  for (size_t o = 0; o < outer; ++o) {
    for (size_t k = 0; k < count; ++k) {
      const int64_t j = indices[k];
      if (j < 0)
        memset(dst, 0, bytes);
      else
        memcpy(dst, src + (o * extent + (size_t)j) * bytes, bytes);
      dst += bytes;
    }
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_scatter_blocks(
    const void* input, void* output, size_t outer, size_t extent, size_t inner,
    const int64_t* indices, size_t count, int dtype) {
  const size_t width = datamunge_nn_dtype_size_inline(dtype);
  const datamunge_nn_HostRow row = datamunge_nn_host_accumulator(dtype);
  size_t bytes = 0;
  DATAMUNGE_TRY(block_size(outer, extent > count ? extent : count, inner, width, &bytes));
  DATAMUNGE_TRY(check_positions(indices, count, extent));
  if (!bytes || !count || !extent)
    return DATAMUNGE_OK;
  if (!input || !output)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "scatter: missing buffer");
  for (size_t o = 0; o < outer; ++o)
    for (size_t k = 0; k < count; ++k) {
      const int64_t j = indices[k];
      if (j >= 0)
        row(output, input, (o * extent + (size_t)j) * bytes, (o * count + k) * bytes, inner, width, width);
    }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_flatten_indices(
    const int64_t* indices, const int64_t* shape, size_t rows, size_t depth, int64_t* out, const char* operation) {
  if ((!out && rows) || (depth && (!shape || (!indices && rows))) || !operation)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "flatten_indices: invalid arguments");
  if (rows > SIZE_MAX / sizeof *out || (depth && rows > SIZE_MAX / sizeof *indices / depth))
    return datamunge_error(DATAMUNGE_OVERFLOW, "flatten_indices: coordinate count overflow");
  for (size_t r = 0; r < rows; ++r) {
    int64_t position = 0;
    for (size_t j = 0; j < depth; ++j) {
      const int64_t ix = indices[r * depth + j], extent = shape[j];
      if (ix < 0 || ix >= extent)
        return invalid_index(ix, extent, operation);
      if (position > (INT64_MAX - ix) / extent)
        return datamunge_error(DATAMUNGE_OVERFLOW, "flatten_indices: position overflow");
      position = position * extent + ix;
    }
    out[r] = position;
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_write_one_hot(
    const int64_t* indices, size_t count, size_t depth, double value, int dtype, void* output) {
  const size_t width = datamunge_nn_dtype_size_inline(dtype);
  size_t bytes = 0;
  DATAMUNGE_TRY(block_size(count, depth, 1, width, &bytes));
  if (!bytes)
    return DATAMUNGE_OK;
  if (!indices || !output)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "one_hot: missing buffer");
  unsigned char encoded[8];
  DATAMUNGE_TRY(datamunge_nn_host_cast(
      &value, (datamunge_nn_HostLayout){sizeof value, NULL, 0}, DATAMUNGE_NN_FLOAT64,
      encoded, sizeof encoded, dtype, NULL, 0));
  unsigned char* dst = output;
  for (size_t i = 0; i < count; ++i) {
    const int64_t j = indices[i];
    if (j >= 0 && (uint64_t)j < depth)
      memcpy(dst + (i * depth + (size_t)j) * width, encoded, width);
  }
  return DATAMUNGE_OK;
}

/** @brief Work shared by one dtype specialization, reused across rows. */
typedef struct Order {
  const unsigned char* input;
  int64_t* out;
  int64_t* scratch;
  size_t rows, width, keep;
  bool descending;
} Order;

/** @brief Define typed comparisons, a bounded heap for top-k, and stable merging for full order. */
#define ORDER_ROWS(NAME, T, HAS_NAN)                                                              \
  static inline bool NAME##_before(const unsigned char* row, int64_t ia, int64_t ib, bool desc) {   \
    T a, b;                                                                                       \
    memcpy(&a, row + (size_t)ia * sizeof a, sizeof a);                                              \
    memcpy(&b, row + (size_t)ib * sizeof b, sizeof b);                                              \
    if (a < b) return !desc;                                                                       \
    if (b < a) return desc;                                                                        \
    if ((HAS_NAN(a)) != (HAS_NAN(b))) return !HAS_NAN(a);                                           \
    return ia < ib;                                                                               \
  }                                                                                               \
  static inline bool NAME##_full_before(const unsigned char* row, int64_t ia, int64_t ib,        \
                                         bool desc, bool has_nan) {                               \
    T a, b;                                                                                       \
    memcpy(&a, row + (size_t)ia * sizeof a, sizeof a);                                              \
    memcpy(&b, row + (size_t)ib * sizeof b, sizeof b);                                              \
    return has_nan && HAS_NAN(b) ? !HAS_NAN(a) : desc ? a > b : a < b;                              \
  }                                                                                               \
  static void NAME##_sift(const unsigned char* row, int64_t* order, size_t n, size_t parent,       \
                          int64_t value, bool desc) {                                             \
    while (parent < n / 2) {                                                                      \
      size_t child = parent * 2 + 1;                                                               \
      if (child + 1 < n && NAME##_before(row, order[child], order[child + 1], desc))                \
        ++child;                                                                                 \
      if (!NAME##_before(row, value, order[child], desc))                                           \
        break;                                                                                   \
      order[parent] = order[child];                                                              \
      parent = child;                                                                            \
    }                                                                                             \
    order[parent] = value;                                                                        \
  }                                                                                               \
  static void NAME##_partial(const unsigned char* row, int64_t* order, size_t n, size_t k,        \
                             bool desc) {                                                        \
    for (size_t i = k / 2; i-- > 0;)                                                              \
      NAME##_sift(row, order, k, i, order[i], desc);                                               \
    for (size_t i = k; i < n; ++i)                                                               \
      if (NAME##_before(row, (int64_t)i, order[0], desc))                                           \
        NAME##_sift(row, order, k, 0, (int64_t)i, desc);                                            \
    for (size_t i = k - 1; i > 0; --i) {                                                         \
      const int64_t tail = order[i];                                                              \
      order[i] = order[0];                                                                        \
      NAME##_sift(row, order, i, 0, tail, desc);                                                   \
    }                                                                                             \
  }                                                                                               \
  static inline void NAME##_full(const unsigned char* row, int64_t* out, int64_t* work, size_t n,  \
                                 bool desc, bool has_nan) {                                                            \
    const size_t run = 8;                                                                         \
    for (size_t lo = 0; lo < n; lo += run) {                                                      \
      const size_t hi = n - lo < run ? n : lo + run;                                               \
      for (size_t i = lo + 1; i < hi; ++i) {                                                       \
        const int64_t value = out[i];                                                             \
        size_t j = i;                                                                             \
        while (j > lo && NAME##_full_before(row, value, out[j - 1], desc, has_nan)) {                             \
          out[j] = out[j - 1];                                                                     \
          --j;                                                                                    \
        }                                                                                         \
        out[j] = value;                                                                           \
      }                                                                                           \
    }                                                                                             \
    int64_t* from = out;                                                                          \
    int64_t* to = work;                                                                           \
    for (size_t span = run; span < n; span *= 2) {                                                 \
      for (size_t lo = 0; lo < n; lo += 2 * span) {                                                \
        const size_t mid = n - lo < span ? n : lo + span;                                         \
        const size_t hi = n - mid < span ? n : mid + span;                                        \
        if (mid == hi || !NAME##_full_before(row, from[mid], from[mid - 1], desc, has_nan)) {                    \
          memcpy(to + lo, from + lo, (hi - lo) * sizeof *to);                                      \
        } else {                                                                                  \
          size_t a = lo, b = mid, i = lo;                                                         \
          while (a < mid && b < hi) {                                                             \
            if (NAME##_full_before(row, from[b], from[a], desc, has_nan)) to[i++] = from[b++];                  \
            else to[i++] = from[a++];                                                            \
          }                                                                                       \
          if (a < mid) memcpy(to + i, from + a, (mid - a) * sizeof *to);                           \
          if (b < hi) memcpy(to + i, from + b, (hi - b) * sizeof *to);                             \
        }                                                                                         \
      }                                                                                           \
      int64_t* swap = from;                                                                       \
      from = to;                                                                                  \
      to = swap;                                                                                  \
    }                                                                                             \
    if (from != out) memcpy(out, from, n * sizeof *out);                                            \
  }                                                                                               \
  static void NAME(const Order* job) {                                                            \
    for (size_t r = 0; r < job->rows; ++r) {                                                       \
      const unsigned char* input = job->input + r * job->width * sizeof(T);                       \
      int64_t* out = job->out + r * job->keep;                                                     \
      for (size_t j = 0; j < job->keep; ++j) out[j] = (int64_t)j;                                   \
      if (job->keep < job->width)                                                                \
        NAME##_partial(input, out, job->width, job->keep, job->descending);                        \
      else {                                                                                      \
        bool has_nan = false;                                                                     \
        for (size_t i = 0; i < job->width; ++i) {                                                  \
          T value;                                                                                \
          memcpy(&value, input + i * sizeof value, sizeof value);                                 \
          has_nan |= HAS_NAN(value);                                                              \
        }                                                                                         \
        if (has_nan) NAME##_full(input, out, job->scratch, job->width, job->descending, true);      \
        else NAME##_full(input, out, job->scratch, job->width, job->descending, false);             \
      }                                                                                           \
    }                                                                                             \
  }

#define NO_NAN(value) false
ORDER_ROWS(sort_b, uint8_t, NO_NAN)
ORDER_ROWS(sort_i32, int32_t, NO_NAN)
ORDER_ROWS(sort_i64, int64_t, NO_NAN)
ORDER_ROWS(sort_f32, float, isnan)
ORDER_ROWS(sort_f64, double, isnan)
#undef NO_NAN
#undef ORDER_ROWS

datamunge_status datamunge_nn_sort_indices(
    const void* input, size_t rows, size_t width, size_t keep, int dtype, bool descending, int64_t* out) {
  const size_t element = datamunge_nn_dtype_size_inline(dtype);
  if (!element || keep > width)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "sort: invalid dtype or selection width");
  if (!rows || !keep)
    return DATAMUNGE_OK;
  if (!input || !out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "sort: missing input or output");
  if (width > INT64_MAX || rows > SIZE_MAX / element / width || rows > SIZE_MAX / sizeof *out / keep)
    return datamunge_error(DATAMUNGE_OVERFLOW, "sort: tensor extent overflow");

  int64_t local[128];
  int64_t* scratch = local;
  if (keep == width && width > sizeof local / sizeof local[0]) {
    scratch = datamunge_calloc(width, sizeof *scratch);
    if (!scratch)
      return datamunge_error(DATAMUNGE_NO_MEMORY, "sort: index workspace");
  }
  const Order job = {input, out, scratch, rows, width, keep, descending};
  switch (dtype) {
    case DATAMUNGE_NN_BOOL: sort_b(&job); break;
    case DATAMUNGE_NN_INT32: sort_i32(&job); break;
    case DATAMUNGE_NN_INT64: sort_i64(&job); break;
    case DATAMUNGE_NN_FLOAT32: sort_f32(&job); break;
    case DATAMUNGE_NN_FLOAT64: sort_f64(&job); break;
  }
  if (scratch != local)
    datamunge_free(scratch);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_rebase_indices(
    const int64_t* indices, size_t rows, size_t width, size_t keep, int64_t* out) {
  if (!rows || !keep)
    return DATAMUNGE_OK;
  if (!indices || !out || keep > width)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "index: missing buffer or invalid selection width");
  if ((uint64_t)rows > (uint64_t)INT64_MAX / width || rows > SIZE_MAX / sizeof *out / keep)
    return datamunge_error(DATAMUNGE_OVERFLOW, "index: matrix extent overflow");
  for (size_t r = 0; r < rows; ++r)
    for (size_t k = 0; k < keep; ++k) {
      const int64_t column = *indices++;
      if (column < 0 || (uint64_t)column >= width)
        return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "index: column out of range");
      *out++ = (int64_t)((uint64_t)r * width) + column;
    }
  return DATAMUNGE_OK;
}
