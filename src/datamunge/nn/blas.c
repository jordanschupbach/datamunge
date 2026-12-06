/** @file blas.c
 * @brief Native BLAS vector dispatch and reproducible dot reductions. */
#include <datamunge/base/alloc.h>

#include "blas_dispatch.h"
#include "blas_impl.h"

/** @brief Measured executor thresholds and cache-line alignment. */
enum {
  vector_grain             = 1 << 13,
  vector_parallel_elements = 4 * vector_grain,
  vector_parallel_bytes    = 1 << 18,
  vector_align             = 64,
  gemv_parallel_elements   = 1 << 17
};

static int64_t min_i(int64_t a, int64_t b) {
  return a < b ? a : b;
}

/** @brief Test the work threshold without overflowing the input length. */
static bool split_vector(int64_t n, int64_t bytes_per_element) {
  return n >= vector_parallel_elements && n >= vector_parallel_bytes / bytes_per_element;
}

#define BLAS_SCALAR float
#define BLAS_NAME(name) vec_float_##name
#define BLAS_KERNEL(name) s##name
#define BLAS_API(name) datamunge_nn_s##name
#include "blas_vector_impl.h"
#undef BLAS_SCALAR
#undef BLAS_NAME
#undef BLAS_KERNEL
#undef BLAS_API

#define BLAS_SCALAR double
#define BLAS_NAME(name) vec_double_##name
#define BLAS_KERNEL(name) d##name
#define BLAS_API(name) datamunge_nn_d##name
#include "blas_vector_impl.h"
