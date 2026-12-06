/** @file gemm_impl.h
 *  @brief Instantiate the native GEMM scheduler for one scalar precision. */
#define TYPE GEMM_NAME(Scalar)
#define GemmJob GEMM_NAME(Job)
#define serial_product GEMM_NAME(serial_product)
#define gemm_serial GEMM_NAME(serial)
#define row_blocks GEMM_NAME(row_blocks)
#define column_blocks GEMM_NAME(column_blocks)
#define depth_products GEMM_NAME(depth_products)
#define depth_reduce GEMM_NAME(depth_reduce)
#define split_depth GEMM_NAME(split_depth)
#define CBLAS_NAME_I(name) cblas_##name
#define CBLAS_NAME(name) CBLAS_NAME_I(name)

typedef GEMM_SCALAR TYPE;

/** @brief A product and the range size of its current partition, in matrix elements. */
typedef struct GemmJob {
  bool                           ta, tb, builtin;
  int64_t                        m, n, k, lda, ldb, ldc, block, chunks;
  TYPE                           alpha, beta;
  const TYPE *                   a, *b;
  TYPE *                         c, *partials;
  const datamunge_nn_BlasMemory* memory;
} GemmJob;

/** @brief Compute one product with the configured provider or in-house kernels. */
static inline datamunge_status serial_product(
    bool                           ta,
    bool                           tb,
    int64_t                        m,
    int64_t                        n,
    int64_t                        k,
    TYPE                           alpha,
    const TYPE*                    a,
    int64_t                        lda,
    const TYPE*                    b,
    int64_t                        ldb,
    TYPE                           beta,
    TYPE*                          c,
    int64_t                        ldc,
    const datamunge_nn_BlasMemory* memory,
    bool                           builtin) {
#if defined(DATAMUNGE_HAVE_CBLAS)
  if (!builtin && k > 0) {
    CBLAS_NAME(GEMM_KERNEL(gemm))(
        CblasRowMajor,
        ta ? CblasTrans : CblasNoTrans,
        tb ? CblasTrans : CblasNoTrans,
        (int)m,
        (int)n,
        (int)k,
        alpha,
        a,
        (int)lda,
        b,
        (int)ldb,
        beta,
        c,
        (int)ldc);
    return DATAMUNGE_OK;
  }
#else
  (void)builtin;
#endif
  const datamunge_nn_BlasKernels* kernels = datamunge_nn_blas_kernels();
  return kernels->GEMM_KERNEL(gemm)(ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc, memory);
}

/** @brief Run one subproduct using its task's stored operands. */
static datamunge_status gemm_serial(const GemmJob* w) {
  return serial_product(
      w->ta,
      w->tb,
      w->m,
      w->n,
      w->k,
      w->alpha,
      w->a,
      w->lda,
      w->b,
      w->ldb,
      w->beta,
      w->c,
      w->ldc,
      w->memory,
      w->builtin);
}

/** @brief Multiply successive A row blocks into disjoint rows of C. */
static datamunge_status row_blocks(void* data, int64_t first, int64_t last) {
  const GemmJob* w = data;
  for (int64_t block = first; block < last; ++block) {
    const int64_t lo    = block * w->block;
    GemmJob       slice = *w;
    slice.m             = min_i(w->block, w->m - lo);
    slice.a += w->ta ? lo : lo * w->lda;
    slice.c += lo * w->ldc;
    DATAMUNGE_TRY(gemm_serial(&slice));
  }
  return DATAMUNGE_OK;
}

/** @brief Multiply successive B column blocks into disjoint columns of C. */
static datamunge_status column_blocks(void* data, int64_t first, int64_t last) {
  const GemmJob* w = data;
  for (int64_t block = first; block < last; ++block) {
    const int64_t lo    = block * w->block;
    GemmJob       slice = *w;
    slice.n             = min_i(w->block, w->n - lo);
    slice.b += w->tb ? lo * w->ldb : lo;
    slice.c += lo;
    DATAMUNGE_TRY(gemm_serial(&slice));
  }
  return DATAMUNGE_OK;
}

/** @brief Multiply disjoint depth ranges into dedicated output planes. */
static datamunge_status depth_products(void* data, int64_t first, int64_t last) {
  const GemmJob* w     = data;
  const int64_t  plane = w->m * w->n;
  for (int64_t chunk = first; chunk < last; ++chunk) {
    const int64_t start   = chunk * w->block;
    TYPE*         partial = w->partials + chunk * plane;
    if (start >= w->k) {
      for (int64_t i = 0; i < plane; ++i)
        partial[i] = 0;
    } else {
      GemmJob slice = *w;
      slice.k       = min_i(w->block, w->k - start);
      slice.alpha   = 1;
      slice.beta    = 0;
      slice.a += w->ta ? start * w->lda : start;
      slice.b += w->tb ? start : start * w->ldb;
      slice.c   = partial;
      slice.ldc = w->n;
      DATAMUNGE_TRY(gemm_serial(&slice));
    }
  }
  return DATAMUNGE_OK;
}

/** @brief Sum partial planes in chunk order, applying beta once per output. */
static datamunge_status depth_reduce(void* data, int64_t first, int64_t last) {
  const GemmJob* w     = data;
  const int64_t  plane = w->m * w->n;
  for (int64_t i = first; i < last; ++i) {
    TYPE*       row = w->c + i * w->ldc;
    const TYPE* p0  = w->partials + i * w->n;
    if (w->beta == 0)
      for (int64_t j = 0; j < w->n; ++j)
        row[j] = w->alpha * p0[j];
    else if (w->beta == 1)
      for (int64_t j = 0; j < w->n; ++j)
        row[j] += w->alpha * p0[j];
    else
      for (int64_t j = 0; j < w->n; ++j)
        row[j] = w->beta * row[j] + w->alpha * p0[j];
    for (int64_t chunk = 1; chunk < w->chunks; ++chunk) {
      const TYPE* p = p0 + chunk * plane;
      for (int64_t j = 0; j < w->n; ++j)
        row[j] += w->alpha * p[j];
    }
  }
  return DATAMUNGE_OK;
}

/** @brief Compute and reduce the shape-dependent depth partition. */
static datamunge_status split_depth(GemmJob* w, const datamunge_nn_BlasExecutor* executor) {
  const size_t bytes = (size_t)(w->m * w->n * w->chunks) * sizeof(TYPE);
  void*        buffer;
  DATAMUNGE_TRY(w->memory->get(BLAS_PARTIALS, bytes, &buffer, w->memory->userdata));
  w->partials             = buffer;
  w->block                = ceil_div(w->k, w->chunks);
  datamunge_status status = blas_run(executor, w->chunks, 1, depth_products, w);
  if (status == DATAMUNGE_OK)
    status = blas_run(executor, w->m, max_i(1, 16384 / w->n), depth_reduce, w);
  if (w->memory->release)
    w->memory->release(buffer, w->memory->userdata);
  return status;
}

datamunge_status GEMM_WORK(
    bool                             ta,
    bool                             tb,
    int64_t                          m,
    int64_t                          n,
    int64_t                          k,
    TYPE                             alpha,
    const TYPE*                      a,
    int64_t                          lda,
    const TYPE*                      b,
    int64_t                          ldb,
    TYPE                             beta,
    TYPE*                            c,
    int64_t                          ldc,
    const datamunge_nn_BlasExecutor* executor,
    const datamunge_nn_BlasMemory*   memory,
    datamunge_nn_GemmWorkers         workers,
    datamunge_nn_GemmMode            mode) {
  if (m <= 0 || n <= 0)
    return DATAMUNGE_OK;
#if defined(DATAMUNGE_HAVE_OPENBLAS)
  if (mode != GEMM_BUILTIN)
    pin_provider_once();
#endif
  if (!memory)
    memory = &local_memory;
  if (mode != GEMM_PARALLEL || k <= 0)
    return serial_product(
        ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc, memory, mode == GEMM_BUILTIN);
  if ((m > INT32_MAX || n > INT32_MAX) && m > INT64_MAX / n)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "GEMM: output extent");
  const int64_t plane = m * n;
  if (plane < serial_pairs && k < serial_pairs && plane * k < serial_pairs)
    return serial_product(ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc, memory, false);

  GemmJob job = {
      .ta      = ta,
      .tb      = tb,
      .builtin = mode == GEMM_BUILTIN,
      .m       = m,
      .n       = n,
      .k       = k,
      .lda     = lda,
      .ldb     = ldb,
      .ldc     = ldc,
      .alpha   = alpha,
      .beta    = beta,
      .a       = a,
      .b       = b,
      .c       = c,
      .memory  = memory};
  const int64_t rows = m / min_rows, columns = n / min_columns;
  job.chunks = min_i(min_i(k / min_depth, max_depth_chunks), partial_budget / plane);
  // Depth chunks depend on shape alone, including when execution is inline.
  if (m < depth_max_rows && plane <= max_partial_elements && job.chunks >= min_depth_chunks)
    return split_depth(&job, executor);
  int64_t threads = executor && executor->run ? executor->threads : 1;
  if (workers)
    DATAMUNGE_TRY(workers(&threads));
  if (threads <= 1)
    return gemm_serial(&job);
#if !defined(DATAMUNGE_HAVE_CBLAS)
  if ((rows >= 2 || columns >= 2) && n > shared_pack_elements / k) {
    const datamunge_nn_BlasKernels* kernels = datamunge_nn_blas_kernels();
    return kernels->GEMM_KERNEL(gemm_mt)(
        ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc, threads, executor, job.memory);
  }
#endif
  if (rows >= 2) {
    job.block = block_size(m, min_rows, row_align, threads);
    return blas_run(executor, ceil_div(m, job.block), 1, row_blocks, &job);
  }
  if (columns >= 2) {
    job.block = block_size(n, min_columns, col_align, threads);
    return blas_run(executor, ceil_div(n, job.block), 1, column_blocks, &job);
  }
  return gemm_serial(&job);
}

datamunge_status GEMM_API(
    bool                             ta,
    bool                             tb,
    int64_t                          m,
    int64_t                          n,
    int64_t                          k,
    TYPE                             alpha,
    const TYPE*                      a,
    int64_t                          lda,
    const TYPE*                      b,
    int64_t                          ldb,
    TYPE                             beta,
    TYPE*                            c,
    int64_t                          ldc,
    const datamunge_nn_BlasExecutor* executor) {
  return GEMM_WORK(
      ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc, executor, NULL, NULL, GEMM_PARALLEL);
}

#undef TYPE
#undef GemmJob
#undef serial_product
#undef gemm_serial
#undef row_blocks
#undef column_blocks
#undef depth_products
#undef depth_reduce
#undef split_depth
#undef CBLAS_NAME_I
#undef CBLAS_NAME
