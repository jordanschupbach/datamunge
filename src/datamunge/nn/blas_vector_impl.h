/** @file blas_vector_impl.h
 * @brief Instantiate the native vector schedulers for one scalar precision. */
#define TYPE BLAS_NAME(Scalar)
typedef BLAS_SCALAR TYPE;

#define GemvWork BLAS_NAME(GemvWork)
#define VectorWork BLAS_NAME(VectorWork)
#define gemv_range BLAS_NAME(gemv_range)
#define dot_range BLAS_NAME(dot_range)
#define axpy_range BLAS_NAME(axpy_range)
#define scal_range BLAS_NAME(scal_range)

typedef struct GemvWork {
  const datamunge_nn_BlasKernels* kernels;
  bool                            trans;
  int64_t                         m, n, lda, incx, incy, rows;
  TYPE                            alpha, beta;
  const TYPE *                    a, *x;
  TYPE*                           y;
} GemvWork;

/** @brief Split over output elements while preserving the kernel's sum order. */
static datamunge_status gemv_range(void* data, int64_t first, int64_t last) {
  const GemvWork* w  = data;
  const int64_t   lo = first * vector_align, hi = min_i(w->rows, last * vector_align);
  if (w->trans)
    w->kernels->BLAS_KERNEL(gemv)(
        true,
        w->m,
        hi - lo,
        w->alpha,
        w->a + lo,
        w->lda,
        w->x,
        w->incx,
        w->beta,
        w->y + lo * w->incy,
        w->incy);
  else
    w->kernels->BLAS_KERNEL(gemv)(
        false,
        hi - lo,
        w->n,
        w->alpha,
        w->a + lo * w->lda,
        w->lda,
        w->x,
        w->incx,
        w->beta,
        w->y + lo * w->incy,
        w->incy);
  return DATAMUNGE_OK;
}

datamunge_status BLAS_API(gemv)(
    bool                             trans,
    int64_t                          m,
    int64_t                          n,
    TYPE                             alpha,
    const TYPE*                      a,
    int64_t                          lda,
    const TYPE*                      x,
    int64_t                          incx,
    TYPE                             beta,
    TYPE*                            y,
    int64_t                          incy,
    const datamunge_nn_BlasExecutor* executor) {
  const int64_t rows = trans ? n : m, cols = trans ? m : n;
  if (rows <= 0)
    return DATAMUNGE_OK;
  const datamunge_nn_BlasKernels* kernels = datamunge_nn_blas_kernels();
  if (cols <= 0 || rows < 2 * vector_align || rows <= (gemv_parallel_elements - 1) / cols ||
      alpha == 0 || incy == 0) {
    kernels->BLAS_KERNEL(gemv)(trans, m, n, alpha, a, lda, x, incx, beta, y, incy);
    return DATAMUNGE_OK;
  }
  GemvWork      job   = {kernels, trans, m, n, lda, incx, incy, rows, alpha, beta, a, x, y};
  const int64_t grain = cols > 1024 ? 1 : 1024 / cols;
  return blas_run(executor, 1 + (rows - 1) / vector_align, grain, gemv_range, &job);
}

typedef struct VectorWork {
  const datamunge_nn_BlasKernels* kernels;
  int64_t                         n, incx, incy;
  TYPE                            alpha;
  const TYPE*                     x;
  TYPE*                           y;
  const TYPE*                     dot_y;
  TYPE*                           partials;
} VectorWork;

/** @brief Compute one independent partial sum for each fixed-size dot chunk. */
static datamunge_status dot_range(void* data, int64_t first, int64_t last) {
  const VectorWork* w = data;
  for (int64_t c = first; c < last; ++c) {
    const int64_t i     = c * DATAMUNGE_NN_DOT_CHUNK;
    const int64_t count = min_i(DATAMUNGE_NN_DOT_CHUNK, w->n - i);
    w->partials[c]      = w->kernels->BLAS_KERNEL(dot)(
        count, w->x + i * w->incx, w->incx, w->dot_y + i * w->incy, w->incy);
  }
  return DATAMUNGE_OK;
}

datamunge_status BLAS_API(dot)(
    int64_t                          n,
    const TYPE*                      x,
    int64_t                          incx,
    const TYPE*                      y,
    int64_t                          incy,
    TYPE*                            out,
    const datamunge_nn_BlasExecutor* executor) {
  if (!out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "BLAS: dot output is required");
  if (n <= 0) {
    *out = 0;
    return DATAMUNGE_OK;
  }
  const datamunge_nn_BlasKernels* kernels = datamunge_nn_blas_kernels();
  if (n <= DATAMUNGE_NN_DOT_CHUNK) {
    *out = kernels->BLAS_KERNEL(dot)(n, x, incx, y, incy);
    return DATAMUNGE_OK;
  }
  const int64_t chunks = 1 + (n - 1) / DATAMUNGE_NN_DOT_CHUNK;
  if ((uint64_t)chunks > SIZE_MAX / sizeof(TYPE))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "BLAS: dot workspace extent");
  TYPE  local[32];
  TYPE* partials = chunks <= 32 ? local : datamunge_alloc((size_t)chunks * sizeof *partials);
  if (!partials)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "BLAS: dot workspace");
  VectorWork job = {
      .kernels  = kernels,
      .n        = n,
      .incx     = incx,
      .incy     = incy,
      .x        = x,
      .dot_y    = y,
      .partials = partials};
  const datamunge_status status =
      blas_run(split_vector(n, 2 * sizeof(TYPE)) ? executor : NULL, chunks, 1, dot_range, &job);
  if (status == DATAMUNGE_OK) {
    TYPE sum = 0;
    for (int64_t c = 0; c < chunks; ++c)
      sum += partials[c];
    *out = sum;
  }
  if (partials != local)
    datamunge_free(partials);
  return status;
}

/** @brief Update a disjoint range of the output vector. */
static datamunge_status axpy_range(void* data, int64_t first, int64_t last) {
  const VectorWork* w  = data;
  const int64_t     lo = first * vector_align, hi = min_i(w->n, last * vector_align);
  w->kernels->BLAS_KERNEL(axpy)(
      hi - lo, w->alpha, w->x + lo * w->incx, w->incx, w->y + lo * w->incy, w->incy);
  return DATAMUNGE_OK;
}

datamunge_status BLAS_API(axpy)(
    int64_t                          n,
    TYPE                             alpha,
    const TYPE*                      x,
    int64_t                          incx,
    TYPE*                            y,
    int64_t                          incy,
    const datamunge_nn_BlasExecutor* executor) {
  if (n <= 0)
    return DATAMUNGE_OK;
  const datamunge_nn_BlasKernels* kernels = datamunge_nn_blas_kernels();
  if (incy == 0 || !split_vector(n, 2 * sizeof(TYPE))) {
    kernels->BLAS_KERNEL(axpy)(n, alpha, x, incx, y, incy);
    return DATAMUNGE_OK;
  }
  VectorWork job = {
      .kernels = kernels, .n = n, .incx = incx, .incy = incy, .alpha = alpha, .x = x, .y = y};
  return blas_run(
      executor, 1 + (n - 1) / vector_align, vector_grain / vector_align, axpy_range, &job);
}

/** @brief Scale a disjoint range of the vector. */
static datamunge_status scal_range(void* data, int64_t first, int64_t last) {
  const VectorWork* w  = data;
  const int64_t     lo = first * vector_align, hi = min_i(w->n, last * vector_align);
  w->kernels->BLAS_KERNEL(scal)(hi - lo, w->alpha, w->y + lo * w->incy, w->incy);
  return DATAMUNGE_OK;
}

datamunge_status BLAS_API(
    scal)(int64_t n, TYPE alpha, TYPE* x, int64_t incx, const datamunge_nn_BlasExecutor* executor) {
  if (n <= 0)
    return DATAMUNGE_OK;
  const datamunge_nn_BlasKernels* kernels = datamunge_nn_blas_kernels();
  if (incx == 0 || !split_vector(n, sizeof(TYPE))) {
    kernels->BLAS_KERNEL(scal)(n, alpha, x, incx);
    return DATAMUNGE_OK;
  }
  VectorWork job = {.kernels = kernels, .n = n, .incy = incx, .alpha = alpha, .y = x};
  return blas_run(
      executor, 1 + (n - 1) / vector_align, vector_grain / vector_align, scal_range, &job);
}

#undef TYPE
#undef GemvWork
#undef VectorWork
#undef gemv_range
#undef dot_range
#undef axpy_range
#undef scal_range
