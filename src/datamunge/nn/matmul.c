/** @file matmul.c
 *  @brief Native broadcast geometry and host/device matrix product execution. */
#include <datamunge/base/alloc.h>
#include <datamunge/nn/parallel.h>
#include <string.h>

#include "dtype_impl.h"
#include "gemm.h"
#include "matmul_impl.h"
#include "shape_impl.h"

/** @brief Size of each matrix, checked together with the packed batch extent. */
static datamunge_status matrix_extent(int64_t rows, int64_t columns, int64_t count, int64_t* elements) {
  *elements = 0;
  if (!rows || !columns || !count)
    return DATAMUNGE_OK;
  if ((rows | columns) > INT32_MAX && rows > INT64_MAX / columns)
    return datamunge_error(DATAMUNGE_OVERFLOW, "tensor element count overflow");
  const int64_t size = rows * columns;
  if (count > 1 && size > INT64_MAX / count)
    return datamunge_error(DATAMUNGE_OVERFLOW, "tensor element count overflow");
  *elements = size;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_matmul_plan(
    const int64_t* left, size_t left_rank, const int64_t* right, size_t right_rank,
    bool transpose_left, bool transpose_right, int64_t* shape, datamunge_nn_MatmulPlan* out) {
  if (!left || !right || !shape || !out || left_rank < 2 || right_rank < 2)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "matmul: inputs need rank >= 2");

  const size_t ar = left_rank - 2, br = right_rank - 2, rank = ar > br ? ar : br;
  const int64_t au = left[ar], av = left[ar + 1], bu = right[br], bv = right[br + 1];
  if ((au | av | bu | bv) < 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "negative tensor dimension");
  const int64_t rows = transpose_left ? av : au, inner = transpose_left ? au : av;
  const int64_t columns = transpose_right ? bu : bv;
  if (inner != (transpose_right ? bv : bu))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "matmul: inner dimensions differ");
  DATAMUNGE_TRY(datamunge_nn_broadcast_shapes_inline(left, ar, right, br, shape));
  shape[rank] = rows;
  shape[rank + 1] = columns;

  datamunge_nn_MatmulPlan p = {
      .left_batch = left, .right_batch = right, .batch = shape,
      .left_rank = ar, .right_rank = br, .rank = rank,
      .rows = rows, .columns = columns, .inner = inner,
      .left_columns = av, .right_columns = bv,
      .transpose_left = transpose_left, .transpose_right = transpose_right,
      .matching_left = ar == rank && memcmp(left, shape, ar * sizeof *shape) == 0,
      .matching_right = br == rank && memcmp(right, shape, br * sizeof *shape) == 0};
  DATAMUNGE_TRY(datamunge_nn_shape_numel_inline(left, ar, &p.left_count));
  DATAMUNGE_TRY(datamunge_nn_shape_numel_inline(right, br, &p.right_count));
  DATAMUNGE_TRY(datamunge_nn_shape_numel_inline(shape, rank, &p.count));
  DATAMUNGE_TRY(matrix_extent(au, av, p.left_count, &p.left_elements));
  DATAMUNGE_TRY(matrix_extent(bu, bv, p.right_count, &p.right_elements));
  DATAMUNGE_TRY(matrix_extent(rows, columns, p.count, &p.output_elements));
  *out = p;
  return DATAMUNGE_OK;
}

/** @brief Map a logical batch position to a matrix in a right-aligned packed operand. */
static int64_t batch_index(
    int64_t flat, const int64_t* batch, size_t rank, const int64_t* source, size_t source_rank,
    int64_t source_count, bool matching) {
  if (source_count == 1) return 0;
  if (matching) return flat;
  const size_t lead = rank - source_rank;
  int64_t index = 0, stride = 1;
  for (size_t axis = rank; axis-- > lead;) {
    const int64_t coordinate = flat % batch[axis];
    flat /= batch[axis];
    const int64_t dim = source[axis - lead];
    if (dim != 1)
      index += coordinate * stride;
    stride *= dim;
  }
  return index;
}

/** @brief Number of native workers for GEMM calls large enough to use the pool. */
static datamunge_status workers(int64_t* out) {
  int count = 1;
  DATAMUNGE_TRY(datamunge_nn_get_num_threads(&count));
  *out = count;
  return DATAMUNGE_OK;
}

/** @brief Submit BLAS ranges to the same pool as tensor batch jobs. */
static datamunge_status execute(int64_t count, int64_t grain, datamunge_nn_BlasRange run, void* data, void* user) {
  (void)user;
  return datamunge_nn_parallel_for(0, count, grain, run, data);
}

/** @brief A CPU product over the prepared packed matrices. */
typedef struct BatchJob {
  const datamunge_nn_MatmulPlan* plan;
  int dtype;
  const void *left, *right;
  void* output;
  const datamunge_nn_BlasMemory* memory;
} BatchJob;

/** @brief Multiply one matrix or a batch folded into the left rows. */
static datamunge_status multiply_float(
    const BatchJob* job, int64_t ai, int64_t bi, int64_t oi, int64_t rows) {
  const datamunge_nn_MatmulPlan* p = job->plan;
  const datamunge_nn_BlasExecutor executor = {execute, NULL, 1};
  if (job->dtype == DATAMUNGE_NN_FLOAT32) {
    return datamunge_nn_sgemm_work(
        p->transpose_left, p->transpose_right, rows, p->columns, p->inner, 1,
        (const float*)job->left + ai * p->left_elements, p->left_columns,
        (const float*)job->right + bi * p->right_elements, p->right_columns,
        0, (float*)job->output + oi * p->output_elements, p->columns, &executor, job->memory, workers, GEMM_PARALLEL);
  }
  return datamunge_nn_dgemm_work(
      p->transpose_left, p->transpose_right, rows, p->columns, p->inner, 1,
      (const double*)job->left + ai * p->left_elements, p->left_columns,
      (const double*)job->right + bi * p->right_elements, p->right_columns,
      0, (double*)job->output + oi * p->output_elements, p->columns, &executor, job->memory, workers, GEMM_PARALLEL);
}

/** @brief Execute a range of independent packed floating-point products. */
static datamunge_status float_batch(void* data, int64_t first, int64_t last) {
  const BatchJob* job = data;
  const datamunge_nn_MatmulPlan* p = job->plan;
  for (int64_t i = first; i < last; ++i) {
    const int64_t ai = batch_index(i, p->batch, p->rank, p->left_batch, p->left_rank,
                                   p->left_count, p->matching_left);
    const int64_t bi = batch_index(i, p->batch, p->rank, p->right_batch, p->right_rank,
                                   p->right_count, p->matching_right);
    DATAMUNGE_TRY(multiply_float(job, ai, bi, i, p->rows));
  }
  return DATAMUNGE_OK;
}

/** @brief Accumulate a strip of four right rows for Int64 products. */
static void accumulate_i64(uint64_t* restrict sums, const int64_t* left, int64_t step,
                           const int64_t* right, int64_t n, int64_t k) {
  int64_t l = 0;
  for (; l <= k - 4; l += 4) {
    const uint64_t a = (uint64_t)left[l * step], b = (uint64_t)left[(l + 1) * step];
    const uint64_t c = (uint64_t)left[(l + 2) * step], d = (uint64_t)left[(l + 3) * step];
    const int64_t* r0 = right + l * n;
    const int64_t* r1 = r0 + n;
    const int64_t* r2 = r1 + n;
    const int64_t* r3 = r2 + n;
    int64_t j = 0;
    for (; j < n - 1; j += 2) {
      sums[j] += a * (uint64_t)r0[j] + b * (uint64_t)r1[j] + c * (uint64_t)r2[j] + d * (uint64_t)r3[j];
      sums[j + 1] += a * (uint64_t)r0[j + 1] + b * (uint64_t)r1[j + 1] +
                     c * (uint64_t)r2[j + 1] + d * (uint64_t)r3[j + 1];
    }
    if (j < n)
      sums[j] += a * (uint64_t)r0[j] + b * (uint64_t)r1[j] + c * (uint64_t)r2[j] + d * (uint64_t)r3[j];
  }
  for (; l < k; ++l) {
    const uint64_t value = (uint64_t)left[l * step];
    const int64_t* row = right + l * n;
    for (int64_t j = 0; j < n; ++j)
      sums[j] += value * (uint64_t)row[j];
  }
}

/** @brief Accumulate Int32 products directly in their output width. */
static void accumulate_i32(uint32_t* restrict sums, const int32_t* left, int64_t step,
                           const int32_t* right, int64_t n, int64_t k) {
  for (int64_t l = 0; l < k; ++l) {
    const uint32_t value = (uint32_t)left[l * step];
    const int32_t* row = right + l * n;
    for (int64_t j = 0; j < n; ++j)
      sums[j] += value * (uint32_t)row[j];
  }
}

/* Use modular arithmetic for signed inputs and keep a contiguous right row in the inner loop. */
#define INTEGER_PRODUCT(NAME, T, U, ACCUMULATE)                                                         \
  static void NAME(const datamunge_nn_MatmulPlan* p, const void* left, const void* right,               \
                   void* interleaved, void* accumulator, void* output) {                              \
    const T* a = left;                                                                                  \
    const T* b = right;                                                                                \
    U* restrict c = output;                                                                           \
    U* restrict sums = accumulator;                                                                    \
    T* packed = interleaved;                                                                           \
    const int64_t m = p->rows, n = p->columns, k = p->inner;                                            \
    const int64_t row_step = p->transpose_left ? 1 : k;                                                 \
    const int64_t inner_step = p->transpose_left ? m : 1;                                               \
    int64_t previous_b = -1;                                                                           \
    for (int64_t batch = 0; batch < p->count; ++batch) {                                                \
      const int64_t ai = batch_index(batch, p->batch, p->rank, p->left_batch, p->left_rank,             \
                                     p->left_count, p->matching_left);                                 \
      const int64_t bi = batch_index(batch, p->batch, p->rank, p->right_batch, p->right_rank,           \
                                     p->right_count, p->matching_right);                               \
      const T* matrix_a = a + ai * p->left_elements;                                                   \
      const T* matrix_b = b + bi * p->right_elements;                                                  \
      if (packed) {                                                                                    \
        if (bi != previous_b)                                                                         \
          for (int64_t l = 0; l < k; ++l)                                                               \
            for (int64_t j = 0; j < n; ++j)                                                             \
              packed[l * n + j] = matrix_b[j * k + l];                                                 \
        matrix_b = packed;                                                                             \
      }                                                                                                \
      previous_b = bi;                                                                                 \
      U* plane = c + batch * p->output_elements;                                                       \
      for (int64_t i = 0; i < m; ++i) {                                                                 \
        memset(sums, 0, (size_t)n * sizeof *sums);                                                     \
        ACCUMULATE(sums, matrix_a + i * row_step, inner_step, matrix_b, n, k);                          \
        for (int64_t j = 0; j < n; ++j) plane[i * n + j] = (U)sums[j];                                 \
      }                                                                                                \
    }                                                                                                  \
  }

INTEGER_PRODUCT(product_i32, int32_t, uint32_t, accumulate_i32)
INTEGER_PRODUCT(product_i64, int64_t, uint64_t, accumulate_i64)
#undef INTEGER_PRODUCT

/** @brief Allocate integer accumulation and optional transposed-right scratch. */
static datamunge_status integer_batch(const BatchJob* job, size_t width) {
  const datamunge_nn_MatmulPlan* p = job->plan;
  if ((uint64_t)p->columns > SIZE_MAX / width)
    return datamunge_error(DATAMUNGE_OVERFLOW, "matmul: accumulator extent");
  union {uint32_t i32[64]; uint64_t i64[64];} local;
  void* sums = p->columns <= 64 ? (void*)&local : datamunge_alloc((size_t)p->columns * width);
  if (!sums)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "matmul: integer accumulator");

  union {int32_t i32[64]; int64_t i64[64];} temporary;
  void* packed = NULL;
  if (p->transpose_right)
    packed = p->right_elements <= 64 ? (void*)&temporary :
        datamunge_alloc((size_t)p->right_elements * width);
  datamunge_status status = DATAMUNGE_OK;
  if (p->transpose_right && !packed)
    status = datamunge_error(DATAMUNGE_NO_MEMORY, "matmul: integer transpose workspace");
  else if (job->dtype == DATAMUNGE_NN_INT32)
    product_i32(p, job->left, job->right, packed, sums, job->output);
  else
    product_i64(p, job->left, job->right, packed, sums, job->output);
  if (sums != &local)
    datamunge_free(sums);
  if (packed != &temporary)
    datamunge_free(packed);
  return status;
}

/** @brief Check the byte extents of valid planned buffers for one element type. */
static datamunge_status byte_extents(const datamunge_nn_MatmulPlan* p, size_t width) {
  if ((uint64_t)(p->left_count * p->left_elements) > SIZE_MAX / width ||
      (uint64_t)(p->right_count * p->right_elements) > SIZE_MAX / width ||
      (uint64_t)(p->count * p->output_elements) > SIZE_MAX / width)
    return datamunge_error(DATAMUNGE_OVERFLOW, "matmul: byte extent overflow");
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_matmul_work(
    const datamunge_nn_MatmulPlan* p, int dtype, const void* left, const void* right, void* output,
    const datamunge_nn_BlasMemory* memory) {
  if (!p || dtype < DATAMUNGE_NN_INT32 || dtype > DATAMUNGE_NN_FLOAT64)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "matmul: unsupported host layout or dtype");
  const size_t width = datamunge_nn_dtype_size_inline(dtype);
  DATAMUNGE_TRY(byte_extents(p, width));
  if (!p->count || !p->output_elements)
    return DATAMUNGE_OK;
  if (!output || (p->inner && (!left || !right)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "matmul: missing host storage");
  if (!p->inner) {
    memset(output, 0, (size_t)p->count * (size_t)p->output_elements * width);
    return DATAMUNGE_OK;
  }
  BatchJob job = {p, dtype, left, right, output, memory};
  if (dtype == DATAMUNGE_NN_INT32 || dtype == DATAMUNGE_NN_INT64)
    return integer_batch(&job, width);
  if (p->right_count == 1 && !p->transpose_left && p->matching_left)
    return multiply_float(&job, 0, 0, 0, p->count * p->rows);
  if (p->count > 1 && p->output_elements <= 32767 / p->inner)
    return datamunge_nn_parallel_for(0, p->count, 1, float_batch, &job);
  return float_batch(&job, 0, p->count);
}

datamunge_status datamunge_nn_matmul_packed(
    const datamunge_nn_MatmulPlan* plan, int dtype, const void* left, const void* right, void* output) {
  return datamunge_nn_matmul_work(plan, dtype, left, right, output, NULL);
}

datamunge_status datamunge_nn_matmul_device(
    const datamunge_nn_MatmulPlan* p, int dtype, datamunge_compute_Context* context,
    datamunge_compute_Buffer left, datamunge_compute_Buffer right, datamunge_compute_Buffer output) {
  if (!p || !context || (dtype != DATAMUNGE_NN_FLOAT32 && dtype != DATAMUNGE_NN_FLOAT64))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "matmul: unsupported device layout or dtype");
  if (!p->count)
    return DATAMUNGE_OK;
  const size_t width = datamunge_nn_dtype_size_inline(dtype);
  DATAMUNGE_TRY(byte_extents(p, width));
  const size_t a_bytes = (size_t)p->left_elements * width;
  const size_t b_bytes = (size_t)p->right_elements * width;
  const size_t c_bytes = (size_t)p->output_elements * width;
  const datamunge_compute_MatrixProduct product = {
      (size_t)p->rows, (size_t)p->columns, (size_t)p->inner,
      dtype == DATAMUNGE_NN_FLOAT32 ? DATAMUNGE_COMPUTE_FLOAT32 : DATAMUNGE_COMPUTE_FLOAT64,
      p->transpose_left, p->transpose_right};
  for (int64_t i = 0; i < p->count; ++i) {
    const int64_t ai = batch_index(i, p->batch, p->rank, p->left_batch, p->left_rank,
                                   p->left_count, p->matching_left);
    const int64_t bi = batch_index(i, p->batch, p->rank, p->right_batch, p->right_rank,
                                   p->right_count, p->matching_right);
    datamunge_compute_Buffer a, b, c;
    DATAMUNGE_TRY(datamunge_compute_Buffer_slice(left, (size_t)ai * a_bytes, a_bytes, &a));
    DATAMUNGE_TRY(datamunge_compute_Buffer_slice(right, (size_t)bi * b_bytes, b_bytes, &b));
    DATAMUNGE_TRY(datamunge_compute_Buffer_slice(output, (size_t)i * c_bytes, c_bytes, &c));
    DATAMUNGE_TRY(datamunge_compute_matmul(context, c, a, b, &product));
  }
  return DATAMUNGE_OK;
}
