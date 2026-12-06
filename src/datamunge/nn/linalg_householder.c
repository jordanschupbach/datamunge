/** @file linalg_householder.c
 *  @brief Blocked Householder QR, symmetric eigensolver, and SVD. */
#include <datamunge/base/alloc.h>
#include <datamunge/nn/linalg_householder.h>

#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

enum { block_width = 32, transpose_tile = 8 };

/** @brief Smaller of two matrix dimensions or offsets. */
static int64_t min_index(int64_t a, int64_t b) {
  return a < b ? a : b;
}

/** @brief Reject positive-stride views whose last element cannot be addressed. */
static bool view_fits(int64_t rows, int64_t cols, int64_t rs, int64_t cs) {
  const int64_t limit = (int64_t)(PTRDIFF_MAX / sizeof(double)) - 1;
  return !rows || !cols ||
         (cols - 1 <= limit / cs && rows - 1 <= (limit - (cols - 1) * cs) / rs);
}

datamunge_status datamunge_nn_transpose_into_f64(
    const double* src, int64_t lds, double* dst, int64_t ldd, int64_t rows, int64_t cols) {
  if (rows < 0 || cols < 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "transpose: negative matrix extent");
  if (!rows || !cols)
    return DATAMUNGE_OK;
  if (!src || !dst || lds < cols || ldd < rows)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "transpose: invalid matrix or stride");
  if (!view_fits(rows, cols, lds, 1) || !view_fits(cols, rows, ldd, 1))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "transpose: matrix extent");
  for (int64_t i0 = 0; i0 < rows; i0 += transpose_tile)
    for (int64_t j0 = 0; j0 < cols; j0 += transpose_tile) {
      const int64_t i1 = min_index(rows, i0 + transpose_tile);
      const int64_t j1 = min_index(cols, j0 + transpose_tile);
      for (int64_t j = j0; j < j1; ++j)
        for (int64_t i = i0; i < i1; ++i)
          dst[j * ldd + i] = src[i * lds + j];
    }
  return DATAMUNGE_OK;
}

/** @brief Portable strided inner product. */
static datamunge_status dot_serial(
    int64_t n, const double* x, int64_t incx, const double* y, int64_t incy, double* out) {
  double sum = 0;
  for (int64_t i = 0; i < n; ++i)
    sum += x[i * incx] * y[i * incy];
  *out = sum;
  return DATAMUNGE_OK;
}

/** @brief Portable strided scaling. */
static datamunge_status scale_serial(int64_t n, double alpha, double* x, int64_t stride) {
  for (int64_t i = 0; i < n; ++i)
    x[i * stride] *= alpha;
  return DATAMUNGE_OK;
}

/** @brief Portable contiguous scaled vector addition. */
static void axpy_serial(
    int64_t n, double alpha, const double* x, int64_t incx, double* y, int64_t incy) {
  for (int64_t i = 0; i < n; ++i)
    y[i * incy] += alpha * x[i * incx];
}

/** @brief Portable column-major matrix product with independent output dot products. */
static datamunge_status gemm_serial(
    bool ta, bool tb, int64_t m, int64_t n, int64_t k, double alpha, const double* a, int64_t lda,
    const double* b, int64_t ldb, double beta, double* c, int64_t ldc) {
  const int64_t ar = ta ? lda : 1, ac = ta ? 1 : lda;
  const int64_t br = tb ? ldb : 1, bc = tb ? 1 : ldb;
  for (int64_t j = 0; j < n; ++j)
    for (int64_t i = 0; i < m; ++i) {
      double dot = 0;
      for (int64_t t = 0; t < k; ++t)
        dot += a[i * ar + t * ac] * b[t * br + j * bc];
      double* entry = c + i + j * ldc;
      *entry = beta == 0.0 ? alpha * dot : alpha * dot + beta * *entry;
    }
  return DATAMUNGE_OK;
}

/** @brief Portable column-major matrix-vector product. */
static datamunge_status gemv_serial(
    bool transpose, int64_t m, int64_t n, double alpha, const double* a, int64_t lda,
    const double* x, int64_t incx, double beta, double* y, int64_t incy) {
  const int64_t rows = transpose ? n : m, cols = transpose ? m : n;
  const int64_t rs = transpose ? lda : 1, cs = transpose ? 1 : lda;
  for (int64_t i = 0; i < rows; ++i) {
    double* out = y + i * incy;
    if (!cols) {
      *out = beta == 0.0 ? 0.0 : beta * *out;
      continue;
    }
    double dot = 0.0;
    DATAMUNGE_TRY(dot_serial(cols, a + i * rs, cs, x, incx, &dot));
    *out = beta == 0.0 ? alpha * dot : alpha * dot + beta * *out;
  }
  return DATAMUNGE_OK;
}

/** @brief Supply portable kernels for the operations the caller did not override. */
static datamunge_nn_HouseholderOpsF64 kernels(const datamunge_nn_HouseholderOpsF64* ops) {
  return (datamunge_nn_HouseholderOpsF64){
      ops && ops->dot ? ops->dot : dot_serial,
      ops && ops->scale ? ops->scale : scale_serial,
      ops && ops->axpy ? ops->axpy : axpy_serial,
      ops && ops->gemm ? ops->gemm : gemm_serial,
      ops && ops->gemv ? ops->gemv : gemv_serial,
      ops && ops->transpose ? ops->transpose : datamunge_nn_transpose_into_f64};
}

/** @brief Fallback norm for extreme scales, preserving the original running scale. */
static double scaled_norm(int64_t n, const double* x, int64_t stride) {
  double scale = 0.0, ssq = 1.0;
  for (int64_t i = 0; i < n; ++i) {
    const double v = fabs(x[i * stride]);
    if (v == 0.0)
      continue;
    if (scale < v) {
      const double ratio = scale / v;
      ssq = 1.0 + ssq * ratio * ratio;
      scale = v;
    } else {
      const double ratio = v / scale;
      ssq += ratio * ratio;
    }
  }
  return scale * sqrt(ssq);
}

/** @brief Euclidean norm using the selected dot kernel for ordinary scales. */
static datamunge_status norm(
    int64_t n, const double* x, int64_t stride, double* out, const datamunge_nn_HouseholderOpsF64* ops) {
  double sum = 0.0;
  DATAMUNGE_TRY(ops->dot(n, x, stride, x, stride, &sum));
  *out = sum > 1e-280 && sum < 1e280 ? sqrt(sum) : scaled_norm(n, x, stride);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_householder_norm_f64(
    int64_t n, const double* x, int64_t stride, double* out,
    const datamunge_nn_HouseholderOpsF64* ops) {
  if (n < 0 || !out || (n && (!x || stride <= 0)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "norm: invalid vector or stride");
  if (!n) {
    *out = 0.0;
    return DATAMUNGE_OK;
  }
  if (!view_fits(n, 1, stride, 1))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "norm: vector extent");
  const datamunge_nn_HouseholderOpsF64 work = kernels(ops);
  return norm(n, x, stride, out, &work);
}

/** @brief Choose the reflected leading entry to have the opposite sign to alpha. */
static double reflected_lead(double alpha, double tail_norm) {
  const double magnitude = hypot(alpha, tail_norm);
  return alpha >= 0.0 ? -magnitude : magnitude;
}

/** @brief Form v and tau for H = I - tau v v^T, following LAPACK dlarfg. */
static datamunge_status reflector(
    int64_t n, double* alpha, double* x, int64_t stride, double* tau,
    const datamunge_nn_HouseholderOpsF64* ops) {
  *tau = 0.0;
  if (n <= 1)
    return DATAMUNGE_OK;
  double xnorm;
  DATAMUNGE_TRY(norm(n - 1, x, stride, &xnorm, ops));
  if (xnorm == 0.0)
    return DATAMUNGE_OK;
  double beta = reflected_lead(*alpha, xnorm);
  const double safmin = DBL_MIN / (DBL_EPSILON / 2);
  int rescaled = 0;
  while (fabs(beta) < safmin && rescaled < 20) {
    ++rescaled;
    DATAMUNGE_TRY(ops->scale(n - 1, 1.0 / safmin, x, stride));
    beta /= safmin;
    *alpha /= safmin;
  }
  if (rescaled) {
    DATAMUNGE_TRY(norm(n - 1, x, stride, &xnorm, ops));
    beta = reflected_lead(*alpha, xnorm);
  }
  *tau = (beta - *alpha) / beta;
  DATAMUNGE_TRY(ops->scale(n - 1, 1.0 / (*alpha - beta), x, stride));
  for (int j = 0; j < rescaled; ++j)
    beta *= safmin;
  *alpha = beta;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_householder_reflector_f64(
    int64_t n, double* alpha, double* tail, int64_t stride, double* tau,
    const datamunge_nn_HouseholderOpsF64* ops) {
  if (n < 0 || !tau || (n && !alpha) || (n > 1 && (!tail || stride <= 0)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "householder: invalid vector or stride");
  if (n > 1 && !view_fits(n - 1, 1, stride, 1))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "householder: vector extent");
  const datamunge_nn_HouseholderOpsF64 work = kernels(ops);
  return reflector(n, alpha, tail, stride, tau, &work);
}

/** @brief Workspace for a block of reflectors and its compact WY application. */
typedef struct ReflectorWork {
  double *v, *first, *second;                       /**< Explicit V and intermediate products. */
  double triangular[block_width * block_width];   /**< Upper triangular T in I - V T V^T. */
  double gram[block_width * block_width];          /**< V^T V. */
} ReflectorWork;

/** @brief Release any buffers acquired for a reflector application. */
static void release_work(const ReflectorWork* work) {
  datamunge_free(work->second);
  datamunge_free(work->first);
  datamunge_free(work->v);
}

/** @brief Allocate scratch for the largest block of an operation. */
static datamunge_status create_work(
    ReflectorWork* work, int64_t rows, int64_t cols, int64_t width) {
  work->v      = datamunge_alloc((size_t)(rows * width) * sizeof *work->v);
  work->first  = datamunge_alloc((size_t)(width * cols) * sizeof *work->first);
  work->second = datamunge_alloc((size_t)(width * cols) * sizeof *work->second);
  if (!work->v || !work->first || !work->second) {
    release_work(work);
    return DATAMUNGE_NO_MEMORY;
  }
  return DATAMUNGE_OK;
}

/** @brief Materialize consecutive reflectors from the strided view into compact columns. */
static void pack_reflectors(
    double* v, const double* packed, int64_t rs, int64_t cs, int64_t rows, int64_t width) {
  for (int64_t j = 0; j < width; ++j) {
    double* col = v + j * rows;
    memset(col, 0, (size_t)j * sizeof *col);
    col[j] = 1.0;
    if (j + 1 < rows) {
      const double* tail = packed + j * cs + (j + 1) * rs;
      if (rs == 1)
        memcpy(col + j + 1, tail, (size_t)(rows - j - 1) * sizeof *tail);
      else
        for (int64_t i = j + 1; i < rows; ++i)
          col[i] = tail[(i - j - 1) * rs];
    }
  }
}

/** @brief Form T using LAPACK dlarft's forward, columnwise recurrence. */
static datamunge_status build_triangular(
    int64_t rows, int64_t width, const double* tau, ReflectorWork* work,
    const datamunge_nn_HouseholderOpsF64* ops) {
  double* t = work->triangular;
  const double* s = work->gram;
  DATAMUNGE_TRY(ops->gemm(
      true, false, width, width, rows, 1.0, work->v, rows, work->v, rows, 0.0, work->gram, width));
  for (int64_t i = 0; i < width; ++i) {
    double* ti = t + i * width;
    memset(ti, 0, (size_t)width * sizeof *ti);
    if (tau[i] == 0.0)
      continue;
    for (int64_t r = 0; r < i; ++r) {
      double acc = 0.0;
      for (int64_t c = r; c < i; ++c)
        acc += t[r + c * width] * s[c + i * width];
      ti[r] = -tau[i] * acc;
    }
    ti[i] = tau[i];
  }
  return DATAMUNGE_OK;
}

/** @brief Apply I - V op(T) V^T from the left with three GEMMs. */
static datamunge_status apply_block(
    bool transpose, int64_t rows, int64_t cols, int64_t width, double* c, int64_t ldc,
    ReflectorWork* work, const datamunge_nn_HouseholderOpsF64* ops) {
  DATAMUNGE_TRY(ops->gemm(
      true, false, width, cols, rows, 1.0, work->v, rows, c, ldc, 0.0, work->first, width));
  DATAMUNGE_TRY(ops->gemm(
      transpose, false, width, cols, width, 1.0, work->triangular, width,
      work->first, width, 0.0, work->second, width));
  return ops->gemm(
      false, false, rows, cols, width, -1.0, work->v, rows, work->second, width, 1.0, c, ldc);
}

/** @brief Apply reflector blocks in the direction required by the product. */
static datamunge_status apply(
    bool transpose, int64_t rows, int64_t cols, int64_t count, const double* vectors,
    int64_t rs, int64_t cs, const double* tau, double* c, int64_t ldc, bool identity,
    ReflectorWork* work, const datamunge_nn_HouseholderOpsF64* ops) {
  const int64_t blocks = (count + block_width - 1) / block_width;
  for (int64_t bi = 0; bi < blocks; ++bi) {
    const int64_t b = transpose ? bi : blocks - 1 - bi;
    const int64_t j = b * block_width, width = min_index(block_width, count - j);
    const int64_t first = identity && !transpose ? min_index(j, cols) : 0;
    if (first == cols)
      continue;
    pack_reflectors(work->v, vectors + j * rs + j * cs, rs, cs, rows - j, width);
    DATAMUNGE_TRY(build_triangular(rows - j, width, tau + j, work, ops));
    DATAMUNGE_TRY(apply_block(
        transpose, rows - j, cols - first, width, c + j + first * ldc, ldc, work, ops));
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_apply_householder_f64(
    bool transpose, int64_t rows, int64_t cols, int64_t count, const double* vectors,
    int64_t rs, int64_t cs, const double* tau, double* c, int64_t ldc, bool identity,
    const datamunge_nn_HouseholderOpsF64* ops) {
  if (rows < 0 || cols < 0 || count < 0 || count > rows)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "householder: invalid reflector extent");
  if (!count || !cols)
    return DATAMUNGE_OK;
  if (!vectors || !tau || !c || rs <= 0 || cs <= 0 || ldc < rows)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "householder: invalid matrix or stride");
  if (!view_fits(rows, count, rs, cs) || !view_fits(rows, cols, 1, ldc))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "householder: matrix extent");
  ReflectorWork work;
  DATAMUNGE_TRY(create_work(&work, rows, cols, min_index(count, block_width)));
  const datamunge_nn_HouseholderOpsF64 exec = kernels(ops);
  const datamunge_status status =
      apply(transpose, rows, cols, count, vectors, rs, cs, tau, c, ldc, identity, &work, &exec);
  release_work(&work);
  return status;
}

/** @brief Factor a narrow QR panel with one reflector at a time. */
static datamunge_status qr_panel(
    int64_t rows, int64_t cols, double* a, int64_t lda, double* tau,
    const datamunge_nn_HouseholderOpsF64* ops) {
  double projection[block_width];
  for (int64_t i = 0; i < cols; ++i) {
    double* aii = a + i + i * lda;
    DATAMUNGE_TRY(reflector(rows - i, aii, aii + (i + 1 < rows), 1, tau + i, ops));
    if (i + 1 >= cols || tau[i] == 0.0)
      continue;
    const double keep = *aii;
    *aii = 1.0;
    const datamunge_status status =
        ops->gemv(true, rows - i, cols - i - 1, 1.0, aii + lda, lda, aii, 1, 0.0, projection, 1);
    if (status == DATAMUNGE_OK)
      for (int64_t j = 0; j < cols - i - 1; ++j)
        ops->axpy(rows - i, -tau[i] * projection[j], aii, 1, aii + (j + 1) * lda, 1);
    *aii = keep;
    DATAMUNGE_TRY(status);
  }
  return DATAMUNGE_OK;
}

/** @brief Factor panels and apply their block reflectors to the trailing matrix. */
static datamunge_status qr_factor(
    double* a, int64_t lda, int64_t rows, int64_t cols, double* tau, ReflectorWork* work,
    const datamunge_nn_HouseholderOpsF64* ops) {
  const int64_t count = min_index(rows, cols);
  for (int64_t j = 0; j < count; j += block_width) {
    const int64_t width = min_index(block_width, count - j), vr = rows - j;
    double* panel = a + j + j * lda;
    DATAMUNGE_TRY(qr_panel(vr, width, panel, lda, tau + j, ops));
    if (j + width < cols) {
      pack_reflectors(work->v, panel, 1, lda, vr, width);
      DATAMUNGE_TRY(build_triangular(vr, width, tau + j, work, ops));
      DATAMUNGE_TRY(apply_block(true, vr, cols - j - width, width, panel + width * lda, lda, work, ops));
    }
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_qr_factor_householder_f64(
    double* a, int64_t lda, int64_t rows, int64_t cols, double* tau,
    const datamunge_nn_HouseholderOpsF64* ops) {
  if (rows < 0 || cols < 0 || (rows && cols && (!a || !tau || lda < rows)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "qr: invalid matrix or stride");
  if (!rows || !cols)
    return DATAMUNGE_OK;
  if (!view_fits(rows, cols, 1, lda))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "qr: matrix extent");
  const int64_t width = min_index(min_index(rows, cols), block_width);
  ReflectorWork work;
  const datamunge_nn_HouseholderOpsF64 exec = kernels(ops);
  if (width == cols)
    return qr_panel(rows, cols, a, lda, tau, &exec);
  DATAMUNGE_TRY(create_work(&work, rows, cols - width, width));
  const datamunge_status status = qr_factor(a, lda, rows, cols, tau, &work, &exec);
  release_work(&work);
  return status;
}

/** @brief Factor the packed input, copy R, and apply the reflectors to the identity for Q. */
static datamunge_status qr_outputs(
    const double* a, double* q, double* r, int64_t rows, int64_t cols, int64_t qc,
    double* factor, double* orthogonal, double* tau, ReflectorWork* work,
    const datamunge_nn_HouseholderOpsF64* ops) {
  DATAMUNGE_TRY(ops->transpose(a, cols, factor, rows, rows, cols));
  DATAMUNGE_TRY(qr_factor(factor, rows, rows, cols, tau, work, ops));
  for (int64_t i = 0; i < qc; ++i)
    for (int64_t j = 0; j < cols; ++j)
      r[i * cols + j] = j >= i ? factor[i + j * rows] : 0.0;
  for (int64_t i = 0; i < qc; ++i)
    orthogonal[i + i * rows] = 1.0;
  DATAMUNGE_TRY(apply(false, rows, qc, min_index(rows, cols), factor, 1, rows, tau,
                     orthogonal, rows, true, work, ops));
  return ops->transpose(orthogonal, rows, q, qc, qc, rows);
}

datamunge_status datamunge_nn_qr_householder_f64(
    const double* a, double* q, double* r, int64_t rows, int64_t cols, bool full,
    const datamunge_nn_HouseholderOpsF64* ops) {
  if (rows < 0 || cols < 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "qr: negative matrix extent");
  const int64_t count = min_index(rows, cols), qc = full ? rows : count;
  if ((count && (!a || !r)) || (qc && !q))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "qr: missing matrix or factor storage");
  if (!view_fits(rows, cols, cols, 1) || !view_fits(rows, qc, qc, 1))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "qr: matrix extent");
  if (!count) {
    if (qc) {
      memset(q, 0, (size_t)(rows * qc) * sizeof *q);
      for (int64_t i = 0; i < qc; ++i)
        q[i * qc + i] = 1.0;
    }
    return DATAMUNGE_OK;
  }
  const int64_t width = min_index(count, block_width);
  ReflectorWork work;
  const int64_t trailing = cols - width;
  DATAMUNGE_TRY(create_work(&work, rows, qc > trailing ? qc : trailing, width));
  double* factor = datamunge_alloc((size_t)(rows * cols) * sizeof *factor);
  double* tau = datamunge_alloc((size_t)count * sizeof *tau);
  double* orthogonal = datamunge_calloc((size_t)(rows * qc), sizeof *orthogonal);
  datamunge_status status = DATAMUNGE_NO_MEMORY;
  if (factor && tau && orthogonal) {
    const datamunge_nn_HouseholderOpsF64 exec = kernels(ops);
    status = qr_outputs(a, q, r, rows, cols, qc, factor, orthogonal, tau, &work, &exec);
  }
  datamunge_free(orthogonal);
  datamunge_free(tau);
  datamunge_free(factor);
  release_work(&work);
  return status;
}

/** @brief LAPACK dlabrd (m >= n): reduces the first nb rows and columns of A [m, n] to upper bidiagonal
 *  form and returns X [m, nb], Y [n, nb] for the trailing update A -= V Y^T + X U^T. A[i, i] and
 *  A[i, i + 1] are left at one for that update. r [n] is scratch: row i is worked on there, since
 *  A's rows are strided. */
static datamunge_status bidiagonal_panel(
    int64_t m, int64_t n, int64_t nb, double* A, int64_t lda, double* d, double* e,
    double* tauq, double* taup, double* X, int64_t ldx, double* Y, int64_t ldy, double* r,
    const datamunge_nn_HouseholderOpsF64* ops) {
  for (int64_t i = 0; i < nb; ++i) {
    double* aii = A + i + i * lda;
    DATAMUNGE_TRY(ops->gemv(false, m - i, i, -1.0, A + i, lda, Y + i, ldy, 1.0, aii, 1));
    DATAMUNGE_TRY(ops->gemv(false, m - i, i, -1.0, X + i, ldx, A + i * lda, 1, 1.0, aii, 1));
    DATAMUNGE_TRY(reflector(m - i, aii, aii + (i + 1 < m), 1, tauq + i, ops));
    d[i] = *aii;
    if (i + 1 >= n) continue;
    *aii       = 1.0;
    double* yi = Y + i * ldy;  // Y[:, i]
    DATAMUNGE_TRY(ops->gemv(true, m - i, n - i - 1, 1.0, aii + lda, lda, aii, 1, 0.0, yi + i + 1, 1));
    DATAMUNGE_TRY(ops->gemv(true, m - i, i, 1.0, A + i, lda, aii, 1, 0.0, yi, 1));
    DATAMUNGE_TRY(ops->gemv(false, n - i - 1, i, -1.0, Y + i + 1, ldy, yi, 1, 1.0, yi + i + 1, 1));
    DATAMUNGE_TRY(ops->gemv(true, m - i, i, 1.0, X + i, ldx, aii, 1, 0.0, yi, 1));
    DATAMUNGE_TRY(ops->gemv(true, i, n - i - 1, -1.0, A + (i + 1) * lda, lda, yi, 1, 1.0, yi + i + 1, 1));
    DATAMUNGE_TRY(ops->scale(n - i - 1, tauq[i], yi + i + 1, 1));
    // Row i right of the diagonal, in r.
    const int64_t nr  = n - i - 1;
    double*   row = A + i + (i + 1) * lda;  // stride lda
    for (int64_t c = 0; c < nr; ++c) r[c] = row[c * lda];
    DATAMUNGE_TRY(ops->gemv(false, nr, i + 1, -1.0, Y + i + 1, ldy, A + i, lda, 1.0, r, 1));
    DATAMUNGE_TRY(ops->gemv(true, i, nr, -1.0, A + (i + 1) * lda, lda, X + i, ldx, 1.0, r, 1));
    DATAMUNGE_TRY(reflector(nr, r, r + 1, 1, taup + i, ops));
    e[i] = r[0];
    r[0] = 1.0;
    for (int64_t c = 0; c < nr; ++c) row[c * lda] = r[c];
    double* xi = X + i * ldx;  // X[:, i]
    DATAMUNGE_TRY(ops->gemv(
        false, m - i - 1, nr, 1.0, A + (i + 1) + (i + 1) * lda, lda, r, 1, 0.0, xi + i + 1, 1));
    DATAMUNGE_TRY(ops->gemv(true, nr, i + 1, 1.0, Y + i + 1, ldy, r, 1, 0.0, xi, 1));
    DATAMUNGE_TRY(ops->gemv(false, m - i - 1, i + 1, -1.0, A + i + 1, lda, xi, 1, 1.0, xi + i + 1, 1));
    DATAMUNGE_TRY(ops->gemv(false, i, nr, 1.0, A + (i + 1) * lda, lda, r, 1, 0.0, xi, 1));
    DATAMUNGE_TRY(ops->gemv(false, m - i - 1, i, -1.0, X + i + 1, ldx, xi, 1, 1.0, xi + i + 1, 1));
    DATAMUNGE_TRY(ops->scale(m - i - 1, taup[i], xi + i + 1, 1));
  }
  return DATAMUNGE_OK;
}

/** @brief Reduce successive panels and update the trailing block with two GEMMs. */
static datamunge_status bidiagonal_reduce(
    double* a, int64_t lda, int64_t rows, int64_t cols, double* d, double* e, double* tq,
    double* tp, double* x, double* y, double* r, const datamunge_nn_HouseholderOpsF64* ops) {
  for (int64_t i = 0; i < cols; i += block_width) {
    const int64_t nr = cols - i, mr = rows - i, width = min_index(block_width, nr);
    double* panel = a + i + i * lda;
    DATAMUNGE_TRY(bidiagonal_panel(
        mr, nr, width, panel, lda, d + i, e + i, tq + i, tp + i, x, mr, y, nr, r, ops));
    if (width < nr) {
      double* c = panel + width + width * lda;
      DATAMUNGE_TRY(ops->gemm(
          false, true, mr - width, nr - width, width, -1.0,
          panel + width, lda, y + width, nr, 1.0, c, lda));
      DATAMUNGE_TRY(ops->gemm(
          false, false, mr - width, nr - width, width, -1.0,
          x + width, mr, panel + width * lda, lda, 1.0, c, lda));
    }
    for (int64_t j = i; j < i + width; ++j) {
      a[j + j * lda] = d[j];
      if (j + 1 < cols)
        a[j + (j + 1) * lda] = e[j];
    }
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_bidiagonalize_f64(
    double* a, int64_t lda, int64_t rows, int64_t cols, double* diag, double* offdiag,
    double* tau_left, double* tau_right, const datamunge_nn_HouseholderOpsF64* ops) {
  if (cols < 0 || rows < cols || (cols && (!a || lda < rows || !diag || !tau_left)) ||
      (cols > 1 && (!offdiag || !tau_right)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "bidiagonalize: invalid matrix or output");
  if (!cols)
    return DATAMUNGE_OK;
  if (!view_fits(rows, cols, 1, lda))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "bidiagonalize: matrix extent");
  const datamunge_nn_HouseholderOpsF64 exec = kernels(ops);
  if (cols == 1) {
    DATAMUNGE_TRY(reflector(rows, a, a + 1, 1, tau_left, &exec));
    *diag = *a;
    return DATAMUNGE_OK;
  }
  const int64_t width = min_index(block_width, cols);
  double* x = datamunge_calloc((size_t)(rows * width), sizeof *x);
  double* y = datamunge_calloc((size_t)(cols * width), sizeof *y);
  double* r = datamunge_alloc((size_t)cols * sizeof *r);
  datamunge_status status = DATAMUNGE_NO_MEMORY;
  if (x && y && r)
    status = bidiagonal_reduce(a, lda, rows, cols, diag, offdiag, tau_left, tau_right, x, y, r, &exec);
  datamunge_free(r);
  datamunge_free(y);
  datamunge_free(x);
  return status;
}

enum { symmetric_tile = 64, reduction_span = 256, split_entries = 1 << 16 };

/** @brief Per-call workspace for the fixed symmetric grid and panel updates. */
typedef struct SymmetricWork {
  int64_t *starts, *offsets;                /**< Grid boundaries and partial-vector offsets. */
  double *parts, *packed;                   /**< Disjoint partial products and packed V/W. */
  datamunge_nn_HouseholderOpsF64 kernels;    /**< Selected vector and matrix kernels. */
  const datamunge_nn_TridiagonalOpsF64* ops; /**< Optional fused kernel and executor. */
} SymmetricWork;

/** @brief Split a trailing matrix on the fixed grid of the full symmetric matrix. */
static int64_t symmetric_grid(int64_t n, int64_t origin, int64_t* starts) {
  int64_t count = 0;
  for (int64_t c = 0; c < n;) {
    starts[count++] = c;
    c += c == 0 ? symmetric_tile - origin % symmetric_tile : symmetric_tile;
  }
  starts[count] = n;
  return count;
}

/** @brief Assign slices for the partial vectors and return their total length. */
static int64_t symmetric_offsets(int64_t n, int64_t blocks, SymmetricWork* work) {
  work->offsets[0] = 0;
  for (int64_t i = 0; i < blocks; ++i)
    work->offsets[i + 1] = work->offsets[i] + n - work->starts[i];
  return work->offsets[blocks];
}

/** @brief Schedule independent ranges when an executor is supplied and the work is large. */
static datamunge_status tridiagonal_run(
    const datamunge_nn_TridiagonalOpsF64* ops, bool parallel, int64_t count, int64_t grain,
    datamunge_nn_TridiagonalTask task, void* data) {
  if (parallel && ops && ops->run)
    return ops->run(count, grain, task, data);
  return task(0, count, data);
}

/** @brief Read an off-diagonal panel once to update both halves of its symmetric product. */
static void paired_product(
    int64_t m, int64_t n, const double* a, int64_t lda, const double* x, const double* z,
    double* y, double* t) {
  for (int64_t i = 0; i < m; ++i) {
    const double* col = a + i * lda;
    double dot = 0.0;
    for (int64_t j = 0; j < n; ++j) {
      y[j] += x[i] * col[j];
      dot += col[j] * z[j];
    }
    t[i] += dot;
  }
}

/** @brief Parameters shared by the block multiplications and their ordered reduction. */
typedef struct SymmetricProduct {
  const SymmetricWork* work;  /**< Scratch and execution kernels. */
  int64_t n, lda, blocks;     /**< Product dimensions and number of grid blocks. */
  const double *a, *x;        /**< Borrowed symmetric matrix and input vector. */
  double* y;                 /**< Destination vector. */
} SymmetricProduct;

/** @brief Multiply a range of column blocks into disjoint partial vectors. */
static datamunge_status symmetric_products(int64_t first, int64_t end, void* data) {
  const SymmetricProduct* product = data;
  const SymmetricWork* work = product->work;
  const double* a = product->a;
  const double* x = product->x;
  const int64_t lda = product->lda;
  for (int64_t k = first; k < end; ++k) {
    const int64_t c0 = work->starts[k], c1 = work->starts[k + 1];
    const int64_t width = c1 - c0, below = product->n - c1;
    double* partial = work->parts + work->offsets[k];
    /* As a row-major view, the rows of the diagonal tile are its columns. */
    DATAMUNGE_TRY(work->kernels.gemv(
        true, width, width, 1.0, a + c0 + c0 * lda, lda, x + c0, 1, 0.0, partial, 1));
    if (!below)
      continue;
    memset(partial + width, 0, (size_t)below * sizeof *partial);
    if (work->ops && work->ops->gemv_pair)
      work->ops->gemv_pair(width, below, 1.0, a + c1 + c0 * lda, lda,
                          x + c0, x + c1, partial + width, partial);
    else
      paired_product(width, below, a + c1 + c0 * lda, lda,
                     x + c0, x + c1, partial + width, partial);
  }
  return DATAMUNGE_OK;
}

/** @brief Sum contributions in grid order for each output slice. */
static datamunge_status symmetric_sum(int64_t first, int64_t end, void* data) {
  const SymmetricProduct* product = data;
  const SymmetricWork* work = product->work;
  const int64_t lo = first * reduction_span, hi = min_index(product->n, end * reduction_span);
  double* y = product->y;
  memcpy(y + lo, work->parts + lo, (size_t)(hi - lo) * sizeof *y);
  for (int64_t k = 1; k < product->blocks && work->starts[k] < hi; ++k) {
    const int64_t start = work->starts[k], a = lo > start ? lo : start;
    work->kernels.axpy(hi - a, 1.0, work->parts + work->offsets[k] + (a - start), 1, y + a, 1);
  }
  return DATAMUNGE_OK;
}

/** @brief Multiply by a lower-stored symmetric matrix, preserving the block summation order. */
static datamunge_status symmetric_matvec(
    int64_t n, const double* a, int64_t lda, const double* x, double* y, int64_t origin,
    SymmetricWork* work) {
  const int64_t blocks = symmetric_grid(n, origin, work->starts);
  symmetric_offsets(n, blocks, work);
  SymmetricProduct product = {work, n, lda, blocks, a, x, y};
  DATAMUNGE_TRY(tridiagonal_run(work->ops, blocks > 1 && n * n >= split_entries, blocks, 1,
                              symmetric_products, &product));
  const int64_t slices = (n + reduction_span - 1) / reduction_span;
  const int64_t cost = reduction_span * blocks / 2;
  const int64_t grain = split_entries / (8 * cost);
  return tridiagonal_run(work->ops, slices * cost >= split_entries, slices, grain > 0 ? grain : 1,
                       symmetric_sum, &product);
}

/** @brief Shared parameters for a rank-2k update on a trailing symmetric block. */
typedef struct SymmetricUpdate {
  const SymmetricWork* work;  /**< Packed V/W and execution kernels. */
  int64_t n, width, ldc;      /**< Trailing size, panel width and output stride. */
  double* c;                 /**< Destination symmetric matrix. */
} SymmetricUpdate;

/** @brief Apply the packed rank-2k product to disjoint grid column ranges. */
static datamunge_status symmetric_updates(int64_t first, int64_t end, void* data) {
  const SymmetricUpdate* update = data;
  const SymmetricWork* work = update->work;
  const int64_t n = update->n, ldc = update->ldc;
  const double* x = work->packed;
  const double* y = x + n * update->width;
  for (int64_t k = first; k < end; ++k) {
    const int64_t c0 = work->starts[k], c1 = work->starts[k + 1];
    DATAMUNGE_TRY(work->kernels.gemm(
        false, true, n - c0, c1 - c0, 2 * update->width, -1.0, x + c0, n, y + c0, n,
        1.0, update->c + c0 + c0 * ldc, ldc));
  }
  return DATAMUNGE_OK;
}

/** @brief Update the lower triangle and its diagonal tiles with C -= V W^T + W V^T. */
static datamunge_status symmetric_rank_update(
    int64_t n, int64_t width, const double* v, int64_t ldv, const double* w, int64_t ldw,
    double* c, int64_t ldc, int64_t origin, SymmetricWork* work) {
  double* packed = work->packed;
  const size_t bytes = (size_t)n * sizeof *v;
  /* [V W V] shares the middle W between the two operands [V W] and [W V]. */
  for (int64_t col = 0; col < width; ++col) {
    memcpy(packed + col * n, v + col * ldv, bytes);
    memcpy(packed + (width + col) * n, w + col * ldw, bytes);
    memcpy(packed + (2 * width + col) * n, v + col * ldv, bytes);
  }
  const int64_t blocks = symmetric_grid(n, origin, work->starts);
  const int64_t threshold = (16 * split_entries + width - 1) / width;
  SymmetricUpdate update = {work, n, width, ldc, c};
  return tridiagonal_run(work->ops, blocks > 1 && n * n >= threshold, blocks, 1,
                       symmetric_updates, &update);
}

/** @brief Reduce one panel and compute W for the trailing update. */
static datamunge_status symmetric_panel(
    int64_t n, int64_t width, double* a, int64_t lda, double* e, double* tau, double* w,
    int64_t origin, SymmetricWork* work) {
  const datamunge_nn_HouseholderOpsF64* ops = &work->kernels;
  for (int64_t i = 0; i < width; ++i) {
    double* col = a + i + i * lda;
    if (i > 0) {
      DATAMUNGE_TRY(ops->gemv(false, n - i, i, -1.0, a + i, lda, w + i, n, 1.0, col, 1));
      DATAMUNGE_TRY(ops->gemv(false, n - i, i, -1.0, w + i, n, a + i, lda, 1.0, col, 1));
    }
    const int64_t len = n - i - 1;
    double* v = col + 1;
    double* wi = w + i * n + i + 1;
    DATAMUNGE_TRY(reflector(len, v, v + (len > 1), 1, tau + i, ops));
    e[i] = *v;
    *v = 1.0;
    DATAMUNGE_TRY(symmetric_matvec(len, v + lda, lda, v, wi, origin + i + 1, work));
    if (i > 0) {
      double* t = w + i * n;
      DATAMUNGE_TRY(ops->gemv(true, len, i, 1.0, w + i + 1, n, v, 1, 0.0, t, 1));
      DATAMUNGE_TRY(ops->gemv(false, len, i, -1.0, a + i + 1, lda, t, 1, 1.0, wi, 1));
      DATAMUNGE_TRY(ops->gemv(true, len, i, 1.0, a + i + 1, lda, v, 1, 0.0, t, 1));
      DATAMUNGE_TRY(ops->gemv(false, len, i, -1.0, w + i + 1, n, t, 1, 1.0, wi, 1));
    }
    DATAMUNGE_TRY(ops->scale(len, tau[i], wi, 1));
    double dot;
    DATAMUNGE_TRY(ops->dot(len, wi, 1, v, 1, &dot));
    const double alpha = -0.5 * tau[i] * dot;
    if (work->ops && work->ops->axpy_vector)
      DATAMUNGE_TRY(work->ops->axpy_vector(len, alpha, v, wi));
    else
      ops->axpy(len, alpha, v, 1, wi, 1);
  }
  return DATAMUNGE_OK;
}

/** @brief Reduce panels on the symmetric grid, restoring the diagonal and subdiagonal of T. */
static datamunge_status symmetric_reduce(
    double* a, int64_t lda, int64_t n, double* d, double* e, double* tau, double* w,
    SymmetricWork* work) {
  /* The diagonal tile GEMVs and GEMMs use full squares. Only those upper entries are read. */
  for (int64_t tile = 0; tile < n; tile += symmetric_tile) {
    const int64_t end = min_index(n, tile + symmetric_tile);
    for (int64_t j = tile; j < end; ++j)
      for (int64_t i = tile; i < j; ++i)
        a[i + j * lda] = a[j + i * lda];
  }
  for (int64_t i = 0; i + 1 < n; i += block_width) {
    const int64_t width = min_index(block_width, n - i - 1), rest = n - i - width;
    double* panel = a + i + i * lda;
    DATAMUNGE_TRY(symmetric_panel(n - i, width, panel, lda, e + i, tau + i, w, i, work));
    DATAMUNGE_TRY(symmetric_rank_update(
        rest, width, panel + width, lda, w + width, n - i, panel + width + width * lda, lda,
        i + width, work));
    for (int64_t j = i; j < i + width; ++j)
      a[j + 1 + j * lda] = e[j];
  }
  for (int64_t j = 0; j < n; ++j)
    d[j] = a[j + j * lda];
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_tridiagonalize_f64(
    double* a, int64_t lda, int64_t n, double* d, double* e, double* tau,
    const datamunge_nn_TridiagonalOpsF64* ops) {
  if (n < 0 || (n && (!a || lda < n || !d)) || (n > 1 && (!e || !tau)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "tridiagonalize: invalid matrix or output");
  if (!n)
    return DATAMUNGE_OK;
  if (!view_fits(n, n, 1, lda))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "tridiagonalize: matrix extent");
  if (n == 1) {
    *d = *a;
    return DATAMUNGE_OK;
  }

  const int64_t width = min_index(block_width, n - 1);
  const int64_t blocks = (n + symmetric_tile - 1) / symmetric_tile;
  SymmetricWork work = {0};
  work.kernels = kernels(ops ? ops->householder : NULL);
  work.ops = ops;
  int64_t* grid = datamunge_alloc((size_t)(2 * (blocks + 1)) * sizeof *grid);
  if (!grid)
    return DATAMUNGE_NO_MEMORY;
  work.starts = grid;
  work.offsets = grid + blocks + 1;
  /* Each panel product operates on a suffix of this initial grid. */
  const int64_t product_blocks = symmetric_grid(n - 1, 1, work.starts);
  const int64_t entries = symmetric_offsets(n - 1, product_blocks, &work);
  work.parts = datamunge_alloc((size_t)entries * sizeof *work.parts);
  work.packed = datamunge_alloc((size_t)(3 * (n - width) * width) * sizeof *work.packed);
  double* w = datamunge_calloc((size_t)(n * width), sizeof *w);
  datamunge_status status = DATAMUNGE_NO_MEMORY;
  if (work.parts && work.packed && w)
    status = symmetric_reduce(a, lda, n, d, e, tau, w, &work);
  datamunge_free(w);
  datamunge_free(work.packed);
  datamunge_free(work.parts);
  datamunge_free(grid);
  return status;
}


/** @brief Preserve the ordered max used by the original iteration, including non-finite inputs. */
static double max_ordered(double a, double b) {
  return a < b ? b : a;
}

/** @brief Implicit QL on the tridiagonal (d [n], e [n] with e[i] coupling i and i + 1; destroyed), after
 *  JAMA's tql2. With Z, the rotations accumulate on its first n columns (nz rows, column-major).
 *  Eigenvalues are left unsorted. Expects entries of order one (callers scale). */
static datamunge_status tridiagonal_ql(
    int64_t n, double* d, double* e, double* Z, int64_t ldz, int64_t nz) {
  if (n <= 1) return DATAMUNGE_OK;
  e[n - 1]          = 0.0;
  const double eps  = DBL_EPSILON;
  double       f    = 0.0, tst1 = 0.0;
  for (int64_t l = 0; l < n; ++l) {
    tst1  = max_ordered(tst1, fabs(d[l]) + fabs(e[l]));
    int64_t m = l;
    while (m + 1 < n && fabs(e[m]) > eps * tst1) ++m;
    if (m > l) {
      int iter = 0;
      do {
        if (++iter > 300)
          return datamunge_error(
              DATAMUNGE_RUNTIME_ERROR, "eigh: QL iteration did not converge (non-finite input?)");
        double g = d[l];
        double p = (d[l + 1] - g) / (2.0 * e[l]);
        double r = sqrt(p * p + 1.0);
        if (p < 0) r = -r;
        d[l]             = e[l] / (p + r);
        d[l + 1]         = e[l] * (p + r);
        const double dl1 = d[l + 1];
        double       h   = g - d[l];
        for (int64_t i = l + 2; i < n; ++i) d[i] -= h;
        f += h;
        p                = d[m];
        double       c   = 1.0, c2 = 1.0, c3 = 1.0, s = 0.0, s2 = 0.0;
        const double el1 = e[l + 1];
        for (int64_t i = m - 1; i >= l; --i) {
          c3       = c2;
          c2       = c;
          s2       = s;
          g        = c * e[i];
          h        = c * p;
          r        = sqrt(p * p + e[i] * e[i]);
          e[i + 1] = s * r;
          s        = e[i] / r;
          c        = p / r;
          p        = c * d[i] - s * g;
          d[i + 1] = h + s * (c * g + s * d[i]);
          if (Z) {
            double* zi  = Z + i * ldz;
            double* zi1 = Z + (i + 1) * ldz;
            for (int64_t k = 0; k < nz; ++k) {
              const double t = zi1[k];
              zi1[k]         = s * zi[k] + c * t;
              zi[k]          = c * zi[k] - s * t;
            }
          }
        }
        p    = -s * s2 * c3 * el1 * e[l] / dl1;
        e[l] = s * p;
        d[l] = c * p;
      } while (fabs(e[l]) > eps * tst1);
    }
    d[l] += f;
    e[l] = 0.0;
  }
  return DATAMUNGE_OK;
}

/** @brief LAPACK dlae2: eigenvalues of [[a, b], [b, c]], rt1 the larger in absolute value. */
static void lae2(double a, double b, double c, double* rt1, double* rt2) {
  const double sm = a + c, adf = fabs(a - c), ab = fabs(b + b);
  const double acmx = fabs(a) > fabs(c) ? a : c, acmn = fabs(a) > fabs(c) ? c : a;
  double       rt;
  if (adf > ab)
    rt = adf * sqrt(1.0 + (ab / adf) * (ab / adf));
  else if (adf < ab)
    rt = ab * sqrt(1.0 + (adf / ab) * (adf / ab));
  else
    rt = ab * sqrt(2.0);
  if (sm == 0.0) {
    *rt1 = 0.5 * rt;
    *rt2 = -0.5 * rt;
    return;
  }
  *rt1 = 0.5 * (sm < 0.0 ? sm - rt : sm + rt);
  *rt2 = (acmx / *rt1) * acmn - (b / *rt1) * b;
}

/** @brief Shift from the leading 2-by-2 block toward its neighbor. */
static double tridiagonal_shift(const double* d, const double* e, int64_t l, int64_t dir) {
  const double rte = sqrt(e[dir > 0 ? l : l - 1]);
  const double sigma = (d[l + dir] - d[l]) / (2.0 * rte);
  const double r = hypot(sigma, 1.0);
  return d[l] - rte / (sigma + copysign(r, sigma));
}

/** @brief LAPACK dsterf: eigenvalues of the symmetric tridiagonal (d [n], e [n - 1], destroyed),
 *  by the Pal-Walker-Kahan root-free QL or QR iteration (whichever chases toward
 *  the smaller end of each block), on the squared off-diagonal. False if it does not converge. */
static bool sterf(int64_t n, double* restrict d, double* restrict e) {
  if (n <= 1) return true;
  const double eps = (DBL_EPSILON / 2), eps2 = eps * eps, safmin = DBL_MIN;
  const double ssfmax = sqrt(1.0 / safmin) / 3.0, ssfmin = sqrt(safmin) / eps2;
  const int64_t    nmaxit = 30 * n;
  int64_t          jtot   = 0;
  for (int64_t l1 = 0; l1 < n;) {
    if (l1 > 0) e[l1 - 1] = 0.0;
    int64_t m = l1;
    for (; m < n - 1; ++m)
      if (fabs(e[m]) <= sqrt(fabs(d[m])) * sqrt(fabs(d[m + 1])) * eps) {
        e[m] = 0.0;
        break;
      }
    int64_t       l = l1, lend = m;
    const int64_t lsv = l, lendsv = lend;
    l1            = m + 1;
    if (lend == l) continue;
    // Scale the block into range, then square its off-diagonal.
    double anorm = 0.0;
    for (int64_t i = l; i <= lend; ++i) anorm = max_ordered(anorm, fabs(d[i]));
    for (int64_t i = l; i < lend; ++i) anorm = max_ordered(anorm, fabs(e[i]));
    if (anorm == 0.0) continue;
    const double to = anorm > ssfmax ? ssfmax : anorm < ssfmin ? ssfmin : anorm;
    if (to != anorm) {
      const double f = to / anorm;
      for (int64_t i = l; i <= lend; ++i) d[i] *= f;
      for (int64_t i = l; i < lend; ++i) e[i] *= f;
    }
    for (int64_t i = l; i < lend; ++i) e[i] *= e[i];
    if (fabs(d[lend]) < fabs(d[l])) {
      const int64_t tmp = l;
      l = lend;
      lend = tmp;
    }
    if (lend >= l) {  // QL: deflate at the top
      while (l <= lend) {
        for (m = l; m < lend; ++m)
          if (fabs(e[m]) <= eps2 * fabs(d[m] * d[m + 1])) break;
        if (m < lend) e[m] = 0.0;
        if (m == l) {
          ++l;
          continue;
        }
        if (m == l + 1) {
          double rt1, rt2;
          lae2(d[l], sqrt(e[l]), d[l + 1], &rt1, &rt2);
          d[l]     = rt1;
          d[l + 1] = rt2;
          e[l]     = 0.0;
          l += 2;
          continue;
        }
        if (jtot == nmaxit) break;
        ++jtot;
        const double sigma = tridiagonal_shift(d, e, l, 1);
        double       c = 1.0, s = 0.0, gamma = d[m] - sigma, p = gamma * gamma;
        for (int64_t i = m - 1; i >= l; --i) {
          const double bb = e[i], r = p + bb;
          if (i != m - 1) e[i + 1] = s * r;
          const double oldc = c, oldgam = gamma, alpha = d[i];
          c        = p / r;
          s        = bb / r;
          gamma    = c * (alpha - sigma) - s * oldgam;
          d[i + 1] = oldgam + (alpha - gamma);
          p        = c != 0.0 ? (gamma * gamma) / c : oldc * bb;
        }
        e[l] = s * p;
        d[l] = sigma + gamma;
      }
    } else {  // QR: deflate at the bottom
      while (l >= lend) {
        for (m = l; m > lend; --m)
          if (fabs(e[m - 1]) <= eps2 * fabs(d[m] * d[m - 1])) break;
        if (m > lend) e[m - 1] = 0.0;
        if (m == l) {
          --l;
          continue;
        }
        if (m == l - 1) {
          double rt1, rt2;
          lae2(d[l], sqrt(e[l - 1]), d[l - 1], &rt1, &rt2);
          d[l]     = rt1;
          d[l - 1] = rt2;
          e[l - 1] = 0.0;
          l -= 2;
          continue;
        }
        if (jtot == nmaxit) break;
        ++jtot;
        const double sigma = tridiagonal_shift(d, e, l, -1);
        double       c = 1.0, s = 0.0, gamma = d[m] - sigma, p = gamma * gamma;
        for (int64_t i = m; i < l; ++i) {
          const double bb = e[i], r = p + bb;
          if (i != m) e[i - 1] = s * r;
          const double oldc = c, oldgam = gamma, alpha = d[i + 1];
          c     = p / r;
          s     = bb / r;
          gamma = c * (alpha - sigma) - s * oldgam;
          d[i]  = oldgam + (alpha - gamma);
          p     = c != 0.0 ? (gamma * gamma) / c : oldc * bb;
        }
        e[l - 1] = s * p;
        d[l]     = sigma + gamma;
      }
    }
    if (to != anorm) {
      const double f = anorm / to;
      for (int64_t i = lsv; i <= lendsv; ++i) d[i] *= f;
    }
    if (jtot >= nmaxit) return false;
  }
  return true;
}

datamunge_status datamunge_nn_tridiagonal_ql_f64(
    int64_t n, double* d, double* e, double* vectors, int64_t ldv, int64_t vector_rows) {
  if (n < 0 || (n && !d) || (n > 1 && !e) || vector_rows < 0 ||
      (vectors && vector_rows && ldv < vector_rows))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "eigh: invalid tridiagonal QL storage");
  if (!view_fits(n, 1, 1, 1) ||
      (vectors && !view_fits(vector_rows, n, 1, ldv)))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "eigh: tridiagonal QL extent");
  return tridiagonal_ql(n, d, e, vector_rows ? vectors : NULL, ldv, vector_rows);
}

/** @brief Compare eigenvalues in ascending numeric order, with any NaNs last. */
static int eigenvalue_order(const void* lhs, const void* rhs) {
  const double a = *(const double*)lhs, b = *(const double*)rhs;
  if (isnan(a) || isnan(b))
    return (isnan(a) != 0) - (isnan(b) != 0);
  return (a > b) - (a < b);
}

/** @brief Scaled implicit QL fallback when the root-free iteration exhausts its budget. */
static datamunge_status scaled_ql_values(int64_t n, double* d, double* e, double* scale) {
  *scale = 0.0;
  e[n - 1] = 0.0;
  for (int64_t i = 0; i < n; ++i)
    *scale = max_ordered(max_ordered(*scale, fabs(d[i])), fabs(e[i]));
  if (*scale == 0.0)
    return DATAMUNGE_OK;
  for (int64_t i = 0; i < n; ++i) {
    d[i] /= *scale;
    e[i] /= *scale;
  }
  return tridiagonal_ql(n, d, e, NULL, 0, 0);
}

datamunge_status datamunge_nn_tridiagonal_values_f64(int64_t n, double* d, const double* e_in) {
  if (n < 0 || (n && !d) || (n > 1 && !e_in))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "eigh: invalid tridiagonal storage");
  if (n > INT64_MAX / 30 || !view_fits(n, 1, 1, 1))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "eigh: tridiagonal extent");
  if (n <= 1)
    return DATAMUNGE_OK;
  const size_t elems = (size_t)n;
  double* e = datamunge_alloc(elems * sizeof *e), *original = datamunge_alloc(elems * sizeof *original);
  if (!e || !original) {
    datamunge_free(original);
    datamunge_free(e);
    return DATAMUNGE_NO_MEMORY;
  }
  const size_t off_bytes = (elems - 1) * sizeof *e;
  memcpy(e, e_in, off_bytes);
  memcpy(original, d, elems * sizeof *original);
  double scale = 1.0;
  datamunge_status status = DATAMUNGE_OK;
  if (!sterf(n, d, e)) {
    memcpy(d, original, elems * sizeof *d);
    memcpy(e, e_in, off_bytes);
    status = scaled_ql_values(n, d, e, &scale);
  }
  datamunge_free(original);
  datamunge_free(e);
  DATAMUNGE_TRY(status);
  if (scale != 0.0) {
    qsort(d, elems, sizeof *d, eigenvalue_order);
    if (scale != 1.0)
      for (int64_t i = 0; i < n; ++i)
        d[i] *= scale;
  }
  return DATAMUNGE_OK;
}

// ---- bidiagonal singular values: dqds -----------------------------------------------------------
//
// LAPACK's dlasq1-6 (Fernando, Parlett, Marques): the squared singular values are the eigenvalues
// of B^T B, which the differential qd algorithm with shifts finds from q_k = d_k^2, e_k = e_k^2
// without forming the product, to high relative accuracy. One division per entry and step on n
// entries, where QL on the Golub-Kahan matrix takes a square root and a division on 2n.
//
// The qd array is indexed from one as in LAPACK: z[4k-3] = q_k, z[4k-1] = e_k ("ping") and
// z[4k-2], z[4k] the transformed values ("pong"); pp = 0 reads ping and writes pong, pp = 1 the
// reverse. A non-positive e marks a split; it holds minus the shift accumulated when it was set.

/** @brief Ordered minimum, matching the comparison order of the original solver. */
static double min_ordered(double a, double b) {
  return b < a ? b : a;
}

/** @brief Compare descending numeric values, keeping NaNs after numeric entries. */
static int descending_values(const void* lhs, const void* rhs) {
  const double a = *(const double*)lhs, b = *(const double*)rhs;
  if (isnan(a) || isnan(b))
    return (isnan(a) != 0) - (isnan(b) != 0);
  return (b > a) - (b < a);
}

/** @brief Swap two double entries in place. */
static void swap_double(double* a, double* b) {
  const double tmp = *a;
  *a               = *b;
  *b               = tmp;
}

/** @brief min that keeps a NaN in b: a failed transform is detected from dmin. */
static double qd_min(double a, double b) {
  return (b < a || isnan(b)) ? b : a;
}

/** @brief The shift bookkeeping dlasq3-5 pass around: the smallest d of the last transform (dmin),
 *  without its last one or two entries (dmin1, dmin2), its last three d (dn, dn1, dn2), the shift
 *  tau, its kind ttype and dlasq4's adaptive fraction g. */
typedef struct QdState {
  double dmin, dmin1, dmin2, dn, dn1, dn2, g, tau;
  int    ttype;
} QdState;

/** @brief Accumulate ratio products for a norm estimate, rejecting ratios above one. */
static bool
qd_tail(const double* z, int64_t from, int64_t first, double limit, double* ratio, double* sum) {
  for (int64_t i = from; i >= first; i -= 4) {
    const double previous = *ratio;
    if (previous == 0.0)
      break;
    if (z[i] > z[i - 2])
      return false;
    *ratio *= z[i] / z[i - 2];
    *sum += *ratio;
    if (100.0 * max_ordered(*ratio, previous) < *sum || limit < *sum)
      break;
  }
  return true;
}

/** @brief LAPACK dlasq4: the shift for the next transform of rows i0..n0. n0in is n0 before this
 *  step's deflations. (LAPACK's early exits keep the previous shift; these take the cautious
 *  one set just before them.) */
static void lasq4(int64_t i0, int64_t n0, double* z, int pp, int64_t n0in, QdState* st) {
  const double cnst1 = 0.563, cnst2 = 1.01, cnst3 = 1.05, qurtr = 0.25, third = 0.333, half = 0.5;
  const double dmin = st->dmin, dmin1 = st->dmin1, dmin2 = st->dmin2, dn = st->dn, dn1 = st->dn1,
               dn2 = st->dn2;
  if (dmin <= 0.0) {
    st->tau   = -dmin;
    st->ttype = -1;
    return;
  }
  const int64_t nn = 4 * n0 + pp;
  double        s = 0.0, a2 = 0.0, b1 = 0.0, b2 = 0.0, gam = 0.0;
  if (n0in == n0) { // no values deflated
    if (dmin == dn || dmin == dn1) {
      b1 = sqrt(z[nn - 3]) * sqrt(z[nn - 5]);
      b2 = sqrt(z[nn - 7]) * sqrt(z[nn - 9]);
      a2 = z[nn - 7] + z[nn - 5];
      if (dmin == dn && dmin1 == dn1) { // cases 2 and 3
        const double gap2 = dmin2 - a2 - dmin2 * qurtr;
        const double gap1 =
            (gap2 > 0.0 && gap2 > b2) ? a2 - dn - (b2 / gap2) * b2 : a2 - dn - (b1 + b2);
        if (gap1 > 0.0 && gap1 > b1) {
          s         = max_ordered(dn - (b1 / gap1) * b1, half * dmin);
          st->ttype = -2;
        } else {
          s = 0.0;
          if (dn > b1)
            s = dn - b1;
          if (a2 > b1 + b2)
            s = min_ordered(s, a2 - (b1 + b2));
          s         = max_ordered(s, third * dmin);
          st->ttype = -3;
        }
      } else { // case 4
        st->ttype = -4;
        s         = qurtr * dmin;
        int64_t np;
        bool    ok = true;
        if (dmin == dn) {
          gam = dn;
          a2  = 0.0;
          if (z[nn - 5] > z[nn - 7])
            ok = false;
          else
            b2 = z[nn - 5] / z[nn - 7];
          np = nn - 9;
        } else {
          np  = nn - 2 * pp;
          gam = dn1;
          if (z[np - 4] > z[np - 2] || z[nn - 9] > z[nn - 11]) {
            ok = false;
          } else {
            a2 = z[np - 4] / z[np - 2];
            b2 = z[nn - 9] / z[nn - 11];
          }
          np = nn - 13;
        }
        if (ok) {
          a2 += b2;
          if (qd_tail(z, np, 4 * i0 - 1 + pp, cnst1, &b2, &a2)) {
            a2 *= cnst3;
            if (a2 < cnst1)
              s = gam * (1.0 - sqrt(a2)) / (1.0 + a2); // Rayleigh quotient residual bound
          }
        }
      }
    } else if (dmin == dn2) { // case 5
      st->ttype        = -5;
      s                = qurtr * dmin;
      const int64_t np = nn - 2 * pp;
      b1               = z[np - 2];
      b2               = z[np - 6];
      gam              = dn2;
      if (!(z[np - 8] > b2 || z[np - 4] > b1)) {
        a2      = (z[np - 8] / b2) * (1.0 + z[np - 4] / b1);
        bool ok = true;
        if (n0 - i0 > 2) {
          b2 = z[nn - 13] / z[nn - 15];
          a2 += b2;
          ok = qd_tail(z, nn - 17, 4 * i0 - 1 + pp, cnst1, &b2, &a2);
          if (ok)
            a2 *= cnst3;
        }
        if (ok && a2 < cnst1)
          s = gam * (1.0 - sqrt(a2)) / (1.0 + a2);
      }
    } else { // case 6: no information to guide the shift
      if (st->ttype == -6)
        st->g += third * (1.0 - st->g);
      else if (st->ttype == -18)
        st->g = qurtr * third;
      else
        st->g = qurtr;
      s         = st->g * dmin;
      st->ttype = -6;
    }
  } else if (n0in == n0 + 1) {          // one value just deflated: use dmin1, dn1
    if (dmin1 == dn1 && dmin2 == dn2) { // cases 7 and 8
      st->ttype = -7;
      s         = third * dmin1;
      if (!(z[nn - 5] > z[nn - 7])) {
        b1      = z[nn - 5] / z[nn - 7];
        b2      = b1;
        bool ok = true;
        if (b2 != 0.0) {
          for (int64_t i4 = 4 * n0 - 9 + pp; i4 >= 4 * i0 - 1 + pp; i4 -= 4) {
            a2 = b1;
            if (z[i4] > z[i4 - 2]) {
              ok = false;
              break;
            }
            b1 *= z[i4] / z[i4 - 2];
            b2 += b1;
            if (100.0 * max_ordered(b1, a2) < b2)
              break;
          }
        }
        if (ok) {
          b2                = sqrt(cnst3 * b2);
          a2                = dmin1 / (1.0 + b2 * b2);
          const double gap2 = half * dmin2 - a2;
          if (gap2 > 0.0 && gap2 > b2 * a2) {
            s = max_ordered(s, a2 * (1.0 - cnst2 * a2 * (b2 / gap2) * b2));
          } else {
            s         = max_ordered(s, a2 * (1.0 - cnst2 * b2));
            st->ttype = -8;
          }
        }
      }
    } else { // case 9
      s         = dmin1 == dn1 ? half * dmin1 : qurtr * dmin1;
      st->ttype = -9;
    }
  } else if (n0in == n0 + 2) {                         // two values deflated: use dmin2, dn2
    if (dmin2 == dn2 && 2.0 * z[nn - 5] < z[nn - 7]) { // case 10
      st->ttype = -10;
      s         = third * dmin2;
      if (!(z[nn - 5] > z[nn - 7])) {
        b1      = z[nn - 5] / z[nn - 7];
        b2      = b1;
        bool ok = true;
        if (b2 != 0.0) {
          for (int64_t i4 = 4 * n0 - 9 + pp; i4 >= 4 * i0 - 1 + pp; i4 -= 4) {
            if (z[i4] > z[i4 - 2]) {
              ok = false;
              break;
            }
            b1 *= z[i4] / z[i4 - 2];
            b2 += b1;
            if (100.0 * b1 < b2)
              break;
          }
        }
        if (ok) {
          b2                = sqrt(cnst3 * b2);
          a2                = dmin2 / (1.0 + b2 * b2);
          const double gap2 = z[nn - 7] + z[nn - 9] - sqrt(z[nn - 11]) * sqrt(z[nn - 9]) - a2;
          if (gap2 > 0.0 && gap2 > b2 * a2)
            s = max_ordered(s, a2 * (1.0 - cnst2 * a2 * (b2 / gap2) * b2));
          else
            s = max_ordered(s, a2 * (1.0 - cnst2 * b2));
        }
      }
    } else { // case 11
      s         = qurtr * dmin2;
      st->ttype = -11;
    }
  } else { // case 12: more than two deflated, no information
    s         = 0.0;
    st->ttype = -12;
  }
  st->tau = s;
}

/** @brief Index of the input diagonal on the current side. */
static inline int64_t qin(int64_t j, int pp) {
  return 4 * j - 3 + pp;
}

/** @brief Index of the input off-diagonal on the current side. */
static inline int64_t ein(int64_t j, int pp) {
  return 4 * j - 1 + pp;
}

/** @brief Index of the output diagonal on the other side. */
static inline int64_t qout(int64_t j, int pp) {
  return 4 * j - 2 - pp;
}

/** @brief Index of the output off-diagonal on the other side. */
static inline int64_t eout(int64_t j, int pp) {
  return 4 * j - pp;
}

/** @brief dlasq5's main loop over rows j0..j1 from side pp; returns the last d. Specialised so that
 * the chain from one d to the next is just an add, a division and a multiply-add; the minima are
 *  kept in registers and branch-free, with a NaN in d carried by a flag. */
static inline double qd_sweep(
    double* z,
    int64_t j0,
    int64_t j1,
    double  d,
    double  tau,
    double  dthresh,
    double* dmin_io,
    double* emin_io,
    int     pp,
    bool    clamp) {
  double  dmin = *dmin_io, emin = *emin_io;
  bool    nan = false;
  double* p   = &z[4 * j0]; // p[k] = z[4j + k] for the current row j
  for (int64_t j = j0; j <= j1; ++j, p += 4) {
    const double e    = p[pp - 1];
    const double qq   = d + e;
    p[-2 - pp]        = qq;
    const double temp = p[1 + pp] / qq;
    d                 = d * temp - tau;
    if (clamp)
      d = d < dthresh ? 0.0 : d;
    nan |= d != d;
    dmin            = d < dmin ? d : dmin;
    const double ee = e * temp;
    p[-pp]          = ee;
    emin            = ee < emin ? ee : emin;
  }
  *dmin_io = nan ? NAN : dmin;
  *emin_io = emin;
  return d;
}

/** @brief LAPACK dlasq5 (IEEE version): one dqds transform of rows i0..n0 with shift tau (zeroed
 * when below eps * (sigma + tau); then d values below that threshold are set to zero). */
static void lasq5(int64_t i0, int64_t n0, double* z, int pp, double sigma, QdState* st) {
  if (n0 - i0 - 1 <= 0)
    return;
  const double dthresh = DBL_EPSILON * (sigma + st->tau);
  if (st->tau < dthresh * 0.5)
    st->tau = 0.0;
  const double tau  = st->tau;
  double       emin = z[qin(i0, pp) + 4];
  double       d    = z[qin(i0, pp)] - tau;
  double       dmin = d;
  if (n0 - 3 >= i0) {
    if (tau == 0.0)
      d = pp == 0 ? qd_sweep(z, i0, n0 - 3, d, tau, dthresh, &dmin, &emin, 0, true)
                  : qd_sweep(z, i0, n0 - 3, d, tau, dthresh, &dmin, &emin, 1, true);
    else
      d = pp == 0 ? qd_sweep(z, i0, n0 - 3, d, tau, dthresh, &dmin, &emin, 0, false)
                  : qd_sweep(z, i0, n0 - 3, d, tau, dthresh, &dmin, &emin, 1, false);
  }
  // The last two steps unrolled, keeping the last three d.
  const double dnm2 = d;
  st->dmin2         = dmin;
  int64_t j         = n0 - 2;
  z[qout(j, pp)]    = dnm2 + z[ein(j, pp)];
  z[eout(j, pp)]    = z[qin(j + 1, pp)] * (z[ein(j, pp)] / z[qout(j, pp)]);
  const double dnm1 = z[qin(j + 1, pp)] * (dnm2 / z[qout(j, pp)]) - tau;
  dmin              = qd_min(dmin, dnm1);
  st->dmin1         = dmin;
  j                 = n0 - 1;
  z[qout(j, pp)]    = dnm1 + z[ein(j, pp)];
  z[eout(j, pp)]    = z[qin(j + 1, pp)] * (z[ein(j, pp)] / z[qout(j, pp)]);
  const double dn   = z[qin(j + 1, pp)] * (dnm1 / z[qout(j, pp)]) - tau;
  dmin              = qd_min(dmin, dn);
  z[qout(n0, pp)]   = dn;
  z[eout(n0, pp)]   = emin;
  st->dn = dn, st->dn1 = dnm1, st->dn2 = dnm2, st->dmin = dmin;
}

/** @brief Unshifted step with the quotient evaluated in a range-safe order. */
static inline double qd_safe_step(
    double* z,
    int64_t j,
    int     pp,
    double  dcur,
    bool    loop_form,
    double* dmin,
    double* emin) {
  const double  safmin = DBL_MIN;
  const int64_t qo = qout(j, pp), eo = eout(j, pp), ei = ein(j, pp), qn = qin(j + 1, pp);
  z[qo] = dcur + z[ei];
  double dnew;
  if (z[qo] == 0.0) {
    z[eo] = 0.0;
    dnew  = z[qn];
    *dmin = dnew;
    *emin = 0.0;
  } else if (safmin * z[qn] < z[qo] && safmin * z[qo] < z[qn]) {
    const double temp = z[qn] / z[qo];
    z[eo]             = z[ei] * temp;
    dnew              = dcur * temp;
  } else {
    z[eo] = z[qn] * (z[ei] / z[qo]);
    dnew  = z[qn] * (dcur / z[qo]);
  }
  *dmin = min_ordered(*dmin, dnew);
  if (loop_form)
    *emin = min_ordered(*emin, z[eo]);
  return dnew;
}

/** @brief LAPACK dlasq6: one unshifted transform (dqd) of rows i0..n0 guarding against underflow.
 */
static void lasq6(int64_t i0, int64_t n0, double* z, int pp, QdState* st) {
  if (n0 - i0 - 1 <= 0)
    return;
  double emin = z[qin(i0, pp) + 4];
  double d    = z[qin(i0, pp)];
  double dmin = d;
  for (int64_t j = i0; j <= n0 - 3; ++j)
    d = qd_safe_step(z, j, pp, d, true, &dmin, &emin);
  const double dnm2 = d;
  st->dmin2         = dmin;
  const double dnm1 = qd_safe_step(z, n0 - 2, pp, dnm2, false, &dmin, &emin);
  st->dmin1         = dmin;
  const double dn   = qd_safe_step(z, n0 - 1, pp, dnm1, false, &dmin, &emin);
  z[qout(n0, pp)]   = dn;
  z[eout(n0, pp)]   = emin;
  st->dn = dn, st->dn1 = dnm1, st->dn2 = dnm2, st->dmin = dmin;
}

/** @brief LAPACK dlasq3: deflates converged values at the bottom of rows i0..n0 (lowering n0), then
 *  takes one transform with a shift from lasq4, smaller ones again while the shift is too big.
 *  pp = 2 on entry: the array was just reversed, skip the deflation checks. */
static void lasq3(
    int64_t  i0,
    int64_t* end,
    double*  z,
    int*     side,
    double*  shift,
    double*  desig,
    double*  qmax,
    QdState* st) {
  int64_t       n0    = *end;
  int           pp    = *side;
  const double  sigma = *shift;
  const double  cbias = 1.5;
  const double  tol = DBL_EPSILON * 100.0, tol2 = tol * tol;
  const int64_t n0in = n0;
  while (pp != 2) {
    if (n0 < i0) {
      *end = n0;
      return;
    }
    if (n0 > i0) {
      const int64_t nn = 4 * n0 + pp;
      if (n0 > i0 + 1) {
        if (z[nn - 5] > tol2 * (sigma + z[nn - 3]) && z[nn - 2 * pp - 4] > tol2 * z[nn - 7]) {
          if (z[nn - 9] > tol2 * sigma && z[nn - 2 * pp - 8] > tol2 * z[nn - 11])
            break; // nothing to deflate
        } else {
          z[4 * n0 - 3] = z[4 * n0 + pp - 3] + sigma; // e(n0 - 1) negligible: one value
          --n0;
          continue;
        }
      }
      // e(n0 - 2) negligible, or two rows left: the 2 x 2 block's two values.
      if (z[nn - 3] > z[nn - 7])
        swap_double(&z[nn - 3], &z[nn - 7]);
      double t = 0.5 * ((z[nn - 7] - z[nn - 3]) + z[nn - 5]);
      if (z[nn - 5] > z[nn - 3] * tol2 && t != 0.0) {
        double s = z[nn - 3] * (z[nn - 5] / t);
        if (s <= t)
          s = z[nn - 3] * (z[nn - 5] / (t * (1.0 + sqrt(1.0 + s / t))));
        else
          s = z[nn - 3] * (z[nn - 5] / (t + sqrt(t) * sqrt(t + s)));
        t = z[nn - 7] + (s + z[nn - 5]);
        z[nn - 3] *= z[nn - 7] / t;
        z[nn - 7] = t;
      }
      z[4 * n0 - 7] = z[nn - 7] + sigma;
      z[4 * n0 - 3] = z[nn - 3] + sigma;
      n0 -= 2;
      continue;
    }
    z[4 * n0 - 3] = z[4 * n0 + pp - 3] + sigma; // a single row
    --n0;
  }
  if (pp == 2)
    pp = 0;
  *side = pp;
  *end  = n0;
  // Reverse the rows if the bottom is much larger than the top (dqds converges at the bottom).
  if ((st->dmin <= 0.0 || n0 < n0in) && cbias * z[4 * i0 + pp - 3] < z[4 * n0 + pp - 3]) {
    const int64_t ipn4 = 4 * (i0 + n0);
    for (int64_t j4 = 4 * i0; j4 <= 2 * (i0 + n0 - 1); j4 += 4) {
      swap_double(&z[j4 - 3], &z[ipn4 - j4 - 3]);
      swap_double(&z[j4 - 2], &z[ipn4 - j4 - 2]);
      swap_double(&z[j4 - 1], &z[ipn4 - j4 - 5]);
      swap_double(&z[j4], &z[ipn4 - j4 - 4]);
    }
    if (n0 - i0 <= 4) {
      z[4 * n0 + pp - 1] = z[4 * i0 + pp - 1];
      z[4 * n0 - pp]     = z[4 * i0 - pp];
    }
    st->dmin2 = min_ordered(st->dmin2, z[4 * n0 + pp - 1]);
    z[4 * n0 + pp - 1] =
        min_ordered(min_ordered(z[4 * n0 + pp - 1], z[4 * i0 + pp - 1]), z[4 * i0 + pp + 3]);
    z[4 * n0 - pp] = min_ordered(min_ordered(z[4 * n0 - pp], z[4 * i0 - pp]), z[4 * i0 - pp + 4]);
    *qmax          = max_ordered(max_ordered(*qmax, z[4 * i0 + pp - 3]), z[4 * i0 + pp + 1]);
    st->dmin       = -0.0;
  }
  lasq4(i0, n0, z, pp, n0in, st);
  for (;;) {
    lasq5(i0, n0, z, pp, sigma, st);
    if (st->dmin >= 0.0 && st->dmin1 >= 0.0)
      break;
    if (st->dmin < 0.0 && st->dmin1 > 0.0 && z[4 * (n0 - 1) - pp] < tol * (sigma + st->dn1) &&
        fabs(st->dn) < tol * sigma) { // convergence hidden by a negative dn
      z[4 * (n0 - 1) - pp + 2] = 0.0;
      st->dmin                 = 0.0;
      break;
    }
    if (st->dmin < 0.0) { // shift too big
      if (st->tau == 0.0) {
        lasq6(i0, n0, z, pp, st);
        break;
      }
      if (st->ttype < -22) {
        st->tau = 0.0; // failed twice: play safe
      } else if (st->dmin1 > 0.0) {
        st->tau = (st->tau + st->dmin) * (1.0 - 2.0 * DBL_EPSILON); // late failure: a good shift
        st->ttype -= 11;
      } else {
        st->tau *= 0.25; // early failure
        st->ttype -= 12;
      }
      continue;
    }
    if (isnan(st->dmin) && st->tau != 0.0) {
      st->tau = 0.0;
      continue;
    }
    lasq6(i0, n0, z, pp, st); // NaN without a shift, or possible underflow
    st->tau = 0.0;
    break;
  }
  // sigma += tau, carrying the rounding error in desig.
  double t;
  if (st->tau < sigma) {
    *desig += st->tau;
    t = sigma + *desig;
    *desig -= t - sigma;
  } else {
    t      = sigma + st->tau;
    *desig = sigma - (t - st->tau) + *desig;
  }
  *shift = t;
}

/** @brief LAPACK dlasq2: the eigenvalues of the positive definite tridiagonal given by the qd array
 *  z[1..2n] = q_1, e_1, ..., q_n (z has 4n usable entries), descending into z[1..n]. n >= 3.
 * Returns non-zero when it fails (negative data or no convergence). */
static int lasq2(int64_t n, double* z) {
  const double cbias = 1.5;
  const double tol = DBL_EPSILON * 100.0, tol2 = tol * tol, safmin = DBL_MIN;
  z[2 * n]    = 0.0;
  double emin = z[2], qmax = 0.0, esum = 0.0;
  for (int64_t k = 1; k <= 2 * (n - 1); k += 2) {
    if (z[k] < 0.0 || z[k + 1] < 0.0)
      return -2;
    esum += z[k + 1];
    qmax = max_ordered(qmax, z[k]);
    emin = min_ordered(emin, z[k + 1]);
  }
  if (z[2 * n - 1] < 0.0)
    return -2;
  if (esum == 0.0) { // diagonal
    for (int64_t k = 2; k <= n; ++k)
      z[k] = z[2 * k - 1];
    qsort(z + 1, (size_t)n, sizeof *z, descending_values);
    return 0;
  }
  // Interleave: z = (q1, qq1, e1, ee1, q2, ...).
  for (int64_t k = 2 * n; k >= 2; k -= 2) {
    z[2 * k]     = 0.0;
    z[2 * k - 1] = z[k];
    z[2 * k - 2] = 0.0;
    z[2 * k - 3] = z[k - 1];
  }
  int64_t i0 = 1, n0 = n;
  if (cbias * z[4 * i0 - 3] < z[4 * n0 - 3]) { // reverse if warranted
    const int64_t ipn4 = 4 * (i0 + n0);
    for (int64_t i4 = 4 * i0; i4 <= 2 * (i0 + n0 - 1); i4 += 4) {
      swap_double(&z[i4 - 3], &z[ipn4 - i4 - 3]);
      swap_double(&z[i4 - 1], &z[ipn4 - i4 - 5]);
    }
  }
  // Initial split checks (Li's test) and two unshifted transforms.
  int pp = 0;
  for (int k = 0; k < 2; ++k) {
    double d = z[4 * n0 + pp - 3];
    for (int64_t i4 = 4 * (n0 - 1) + pp; i4 >= 4 * i0 + pp; i4 -= 4) {
      if (z[i4 - 1] <= tol2 * d) {
        z[i4 - 1] = -0.0;
        d         = z[i4 - 3];
      } else {
        d = z[i4 - 3] * (d / (d + z[i4 - 1]));
      }
    }
    emin = z[4 * i0 + pp + 1];
    d    = z[4 * i0 + pp - 3];
    for (int64_t i4 = 4 * i0 + pp; i4 <= 4 * (n0 - 1) + pp; i4 += 4) {
      z[i4 - 2 * pp - 2] = d + z[i4 - 1];
      if (z[i4 - 1] <= tol2 * d) {
        z[i4 - 1]          = -0.0;
        z[i4 - 2 * pp - 2] = d;
        z[i4 - 2 * pp]     = 0.0;
        d                  = z[i4 + 1];
      } else if (
          safmin * z[i4 + 1] < z[i4 - 2 * pp - 2] && safmin * z[i4 - 2 * pp - 2] < z[i4 + 1]) {
        const double temp = z[i4 + 1] / z[i4 - 2 * pp - 2];
        z[i4 - 2 * pp]    = z[i4 - 1] * temp;
        d *= temp;
      } else {
        z[i4 - 2 * pp] = z[i4 + 1] * (z[i4 - 1] / z[i4 - 2 * pp - 2]);
        d              = z[i4 + 1] * (d / z[i4 - 2 * pp - 2]);
      }
      emin = min_ordered(emin, z[i4 - 2 * pp]);
    }
    z[4 * n0 - pp - 2] = d;
    qmax               = z[4 * i0 - pp - 2];
    for (int64_t i4 = 4 * i0 - pp + 2; i4 <= 4 * n0 - pp - 2; i4 += 4)
      qmax = max_ordered(qmax, z[i4]);
    pp = 1 - pp;
  }
  QdState st = {0};
  for (int64_t outer = 0; outer <= n; ++outer) {
    if (n0 < 1)
      break;
    // Rows i0..n0: the last unreduced block. e(n0) holds minus the shift at its split.
    double desig = 0.0;
    double sigma = n0 == n ? 0.0 : -z[4 * n0 - 1];
    if (sigma < 0.0)
      return 1;
    double emax = 0.0, qmin = z[4 * n0 - 3];
    qmax       = qmin;
    int64_t i4 = 4 * n0;
    for (; i4 >= 8; i4 -= 4) {
      if (z[i4 - 5] <= 0.0)
        break;
      if (qmin >= 4.0 * emax) {
        qmin = min_ordered(qmin, z[i4 - 3]);
        emax = max_ordered(emax, z[i4 - 5]);
      }
      qmax = max_ordered(qmax, z[i4 - 7] + z[i4 - 5]);
    }
    i0 = i4 / 4;
    pp = 0;
    if (n0 - i0 > 1) { // reverse when the smallest d of a dqd pass is near the top
      double  dee = z[4 * i0 - 3], deemin = dee;
      int64_t kmin = i0;
      for (int64_t j4 = 4 * i0 + 1; j4 <= 4 * n0 - 3; j4 += 4) {
        dee = z[j4] * (dee / (dee + z[j4 - 2]));
        if (dee <= deemin) {
          deemin = dee;
          kmin   = (j4 + 3) / 4;
        }
      }
      if ((kmin - i0) * 2 < n0 - kmin && deemin <= 0.5 * z[4 * n0 - 3]) {
        const int64_t ipn4 = 4 * (i0 + n0);
        pp                 = 2;
        for (int64_t j4 = 4 * i0; j4 <= 2 * (i0 + n0 - 1); j4 += 4) {
          swap_double(&z[j4 - 3], &z[ipn4 - j4 - 3]);
          swap_double(&z[j4 - 2], &z[ipn4 - j4 - 2]);
          swap_double(&z[j4 - 1], &z[ipn4 - j4 - 5]);
          swap_double(&z[j4], &z[ipn4 - j4 - 4]);
        }
      }
    }
    st.dmin = -max_ordered(0.0, qmin - 2.0 * sqrt(qmin) * sqrt(emax)); // minus the first shift
    const int64_t nbig = 100 * (n0 - i0 + 1);
    bool          done = false;
    for (int64_t it = 0; it < nbig; ++it) {
      if (i0 > n0) {
        done = true;
        break;
      }
      lasq3(i0, &n0, z, &pp, &sigma, &desig, &qmax, &st);
      pp = 1 - pp;
      // When an e is tiny, split.
      if (pp == 0 && n0 - i0 >= 3 && (z[4 * n0] <= tol2 * qmax || z[4 * n0 - 1] <= tol2 * sigma)) {
        int64_t splt   = i0 - 1;
        double  oldemn = z[4 * i0];
        qmax           = z[4 * i0 - 3];
        emin           = z[4 * i0 - 1];
        for (int64_t j4 = 4 * i0; j4 <= 4 * (n0 - 3); j4 += 4) {
          if (z[j4] <= tol2 * z[j4 - 3] || z[j4 - 1] <= tol2 * sigma) {
            z[j4 - 1] = -sigma;
            splt      = j4 / 4;
            qmax      = 0.0;
            emin      = z[j4 + 3];
            oldemn    = z[j4 + 4];
          } else {
            qmax   = max_ordered(qmax, z[j4 + 1]);
            emin   = min_ordered(emin, z[j4 - 1]);
            oldemn = min_ordered(oldemn, z[j4]);
          }
        }
        z[4 * n0 - 1] = emin;
        z[4 * n0]     = oldemn;
        i0            = splt + 1;
      }
    }
    if (!done)
      return 2;
  }
  if (n0 >= 1)
    return 3;
  for (int64_t k = 2; k <= n; ++k)
    z[k] = z[4 * k - 3];
  qsort(z + 1, (size_t)n, sizeof *z, descending_values);
  return 0;
}

/** @brief LAPACK dlas2: singular values of [[f, g], [0, h]]. */
static void las2(double f, double g, double h, double* ssmin, double* ssmax) {
  const double fa = fabs(f), ga = fabs(g), ha = fabs(h);
  const double fhmn = min_ordered(fa, ha), fhmx = max_ordered(fa, ha);
  if (fhmn == 0.0) {
    *ssmin = 0.0;
    *ssmax = fhmx == 0.0 ? ga
                         : max_ordered(fhmx, ga) *
                               sqrt(1.0 + pow(min_ordered(fhmx, ga) / max_ordered(fhmx, ga), 2));
    return;
  }
  if (ga < fhmx) {
    const double as = 1.0 + fhmn / fhmx, at = (fhmx - fhmn) / fhmx, au = (ga / fhmx) * (ga / fhmx);
    const double c = 2.0 / (sqrt(as * as + au) + sqrt(at * at + au));
    *ssmin         = fhmn * c;
    *ssmax         = fhmx / c;
    return;
  }
  const double au = fhmx / ga;
  if (au == 0.0) { // the off-diagonal dominates beyond double range
    *ssmin = (fhmn * fhmx) / ga;
    *ssmax = ga;
    return;
  }
  const double as = 1.0 + fhmn / fhmx, at = (fhmx - fhmn) / fhmx;
  const double c = 1.0 / (sqrt(1.0 + (as * au) * (as * au)) + sqrt(1.0 + (at * au) * (at * au)));
  *ssmin         = 2.0 * ((fhmn * c) * au);
  *ssmax         = ga / (c + c);
}

/** @brief Use QL on the scaled Golub-Kahan tridiagonal if the dqds iteration fails. */
static datamunge_status bidiagonal_ql_values(
    int64_t       n,
    const double* d,
    const double* e,
    double*       s,
    double        scale,
    double*       work) {
  double* td = work;
  double* te = work + 2 * n;
  memset(work, 0, (size_t)(4 * n) * sizeof *work);
  for (int64_t i = 0; i < n; ++i) {
    te[2 * i] = d[i] / scale;
    if (i + 1 < n)
      te[2 * i + 1] = e[i] / scale;
  }
  DATAMUNGE_TRY(tridiagonal_ql(2 * n, td, te, NULL, 0, 0));
  qsort(td, (size_t)(2 * n), sizeof *td, descending_values);
  for (int64_t i = 0; i < n; ++i)
    s[i] = fabs(td[i]) * scale;
  return DATAMUNGE_OK;
}

datamunge_status
datamunge_nn_bidiagonal_values_f64(int64_t n, const double* d, const double* e, double* s) {
  if (n < 0 || (n && (!d || !s)) || (n > 1 && !e))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "bidiagonal values: invalid storage");
  if (!n)
    return DATAMUNGE_OK;
  if (n == 1) {
    s[0] = fabs(d[0]);
    return DATAMUNGE_OK;
  }
  if (n == 2) {
    las2(d[0], e[0], d[1], s + 1, s);
    return DATAMUNGE_OK;
  }
  if (n > INT64_MAX / 100 || !view_fits(4 * n + 1, 1, 1, 1))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "bidiagonal values: matrix extent");

  double sigmx = 0.0;
  for (int64_t i = 0; i + 1 < n; ++i)
    sigmx = max_ordered(sigmx, fabs(e[i]));
  if (sigmx == 0.0) {
    for (int64_t i = 0; i < n; ++i)
      s[i] = fabs(d[i]);
    qsort(s, (size_t)n, sizeof *s, descending_values);
    return DATAMUNGE_OK;
  }
  for (int64_t i = 0; i < n; ++i)
    sigmx = max_ordered(sigmx, fabs(d[i]));

  /* Leave z[0] unused so LAPACK's original indices remain valid C subscripts. */
  double* z = datamunge_calloc((size_t)(4 * n + 1), sizeof *z);
  if (!z)
    return DATAMUNGE_NO_MEMORY;
  const double scale = sqrt(DBL_EPSILON / DBL_MIN);
  for (int64_t i = 0; i < n; ++i) {
    const double q = (fabs(d[i]) / sigmx) * scale;
    z[2 * i + 1]   = q * q;
    if (i + 1 < n) {
      const double f = (e[i] / sigmx) * scale;
      z[2 * i + 2]   = f * f;
    }
  }
  datamunge_status status = DATAMUNGE_OK;
  if (lasq2(n, z) != 0)
    status = bidiagonal_ql_values(n, d, e, s, sigmx, z + 1);
  else
    for (int64_t i = 0; i < n; ++i)
      s[i] = (sqrt(z[i + 1]) / scale) * sigmx;
  datamunge_free(z);
  return status;
}

/** @brief Evaluate one side of the secular sum and its derivative in pole order. */
static inline void secular_sum(
    int64_t first, int64_t end, const double* poles, const double* weight, double t,
    double* sum, double* derivative) {
  double value = 0.0, slope = 0.0;
  int64_t i = first;
  /* Evaluate independent reciprocals together while retaining both scalar summation orders. */
  for (; end - i >= 4; i += 4) {
    double reciprocal[4], term[4];
    for (int j = 0; j < 4; ++j) {
      reciprocal[j] = 1.0 / (poles[i + j] - t);
      term[j] = weight[i + j] * reciprocal[j];
    }
    for (int j = 0; j < 4; ++j) {
      value += term[j];
      slope += term[j] * reciprocal[j];
    }
  }
  for (; i < end; ++i) {
    const double reciprocal = 1.0 / (poles[i] - t), term = weight[i] * reciprocal;
    value += term;
    slope += term * reciprocal;
  }
  *sum = value;
  *derivative = slope;
}

/** @brief Root in (lo, hi) of g(t) = 1 + sum_i weight_i / (P_i - t), with poles P ascending, P_j
 * <= lo and P_{j+1} >= hi (no right pole when j + 1 == K); g increases on the interval. Each step
 * fits psi (poles up to j) and phi (the rest) with c + b / (pole - t) by value and slope and solves
 * the model (Bunch-Nielsen-Sorensen / Gragg); bisection keeps the iterate inside the bracket. */
static double secular_root(
    int64_t       K,
    int64_t       j,
    const double* P,
    const double* weight,
    double        lo,
    double        hi) {
  double t = 0.5 * (lo + hi);
  for (int it = 0; it < 200; ++it) {
    double psi, dpsi, phi, dphi;
    secular_sum(0, j + 1, P, weight, t, &psi, &dpsi);
    secular_sum(j + 1, K, P, weight, t, &phi, &dphi);
    const double f = 1.0 + psi + phi;
    if (fabs(f) <= (DBL_EPSILON / 2) * (8.0 * (phi - psi) + 2.0 + fabs(t) * (dpsi + dphi)))
      return t;
    if (f < 0.0)
      lo = t;
    else
      hi = t;
    const double dp = P[j] - t;
    double       tn;
    if (j + 1 < K) {
      const double dq = P[j + 1] - t;
      const double b1 = dpsi * dp * dp, b2 = dphi * dq * dq;
      const double C = f - b1 / dp - b2 / dq; // the model is C + b1 / (dp - eta) + b2 / (dq - eta)
      const double B = C * (dp + dq) + b1 + b2, C0 = dp * dq * f;
      double       eta;
      if (C == 0.0) {
        eta = C0 / B;
      } else { // C eta^2 - B eta + C0 = 0: take the root between the poles
        const double qq = 0.5 * (B + copysign(sqrt(max_ordered(0.0, B * B - 4.0 * C * C0)), B));
        const double r1 = qq / C, r2 = qq != 0.0 ? C0 / qq : r1;
        eta = (r1 > dp && r1 < dq) ? r1 : r2;
      }
      tn = t + eta;
    } else {
      const double b1 = dpsi * dp * dp, C = f - b1 / dp;
      tn = C > 0.0 ? t + dp + b1 / C : 0.5 * (lo + hi);
    }
    if (!(tn > lo && tn < hi)) {
      tn = 0.5 * (lo + hi);
      if (!(tn > lo && tn < hi))
        return t;
    }
    if (tn == t)
      return t;
    t = tn;
  }
  return t;
}

/** @brief Root j of 1 + rho sum_i z_i^2 / (d_i - x) (d ascending and distinct, z nonzero, rho > 0),
 * found relative to the nearer pole d_o: returns the root and delta[i] = d_i - root = (d_i - d_o) -
 * tau. */
static double eig_secular(
    int64_t K, int64_t j, const double* d, const double* z, const double* weight, double rho,
    double* delta) {
  if (K == 1) {
    delta[0] = -weight[0];
    return d[0] + weight[0];
  }
  int64_t o;
  double  lo, hi;
  if (j + 1 < K) {
    const double half = 0.5 * (d[j + 1] - d[j]);
    double       f    = 1.0;
    for (int64_t i = 0; i < K; ++i)
      f += weight[i] / ((d[i] - d[j]) - half);
    if (f >= 0.0)
      o = j, lo = 0.0, hi = half;
    else
      o = j + 1, lo = -half, hi = 0.0;
  } else {
    double ss = 0.0;
    for (int64_t i = 0; i < K; ++i)
      ss += z[i] * z[i];
    o = K - 1, lo = 0.0, hi = rho * ss;
  }
  for (int64_t i = 0; i < K; ++i)
    delta[i] = d[i] - d[o];
  const double tau = secular_root(K, j, delta, weight, lo, hi);
  for (int64_t i = 0; i < K; ++i)
    delta[i] -= tau;
  return d[o] + tau;
}

/** @brief Root j of the bidiagonal secular equation 1 + sum_i z_i^2 / (D_i^2 - s^2) (D ascending
 * from D_0 = 0, distinct; z nonzero), solved for nu = s^2 - D_o^2 with the poles shifted to the
 * nearer D_o (computed as products of sums and differences). Returns s with dm[i] = D_i - s and
 *  dp[i] = D_i + s; P is scratch [K]. */
static double svd_secular(
    int64_t       K,
    int64_t       j,
    const double* D,
    const double* weight,
    double*       dm,
    double*       dp,
    double*       P) {
  int64_t o;
  double  lo, hi;
  if (j + 1 < K) {
    const double half = 0.5 * (D[j + 1] - D[j]) * (D[j + 1] + D[j]);
    double       f    = 1.0;
    for (int64_t i = 0; i < K; ++i)
      f += weight[i] / ((D[i] - D[j]) * (D[i] + D[j]) - half);
    if (f >= 0.0)
      o = j, lo = 0.0, hi = half;
    else
      o = j + 1, lo = -half, hi = 0.0;
  } else {
    double ss = 0.0;
    for (int64_t i = 0; i < K; ++i)
      ss += weight[i];
    o = K - 1, lo = 0.0, hi = ss;
  }
  for (int64_t i = 0; i < K; ++i) {
    P[i] = (D[i] - D[o]) * (D[i] + D[o]);
  }
  const double nu  = secular_root(K, j, P, weight, lo, hi);
  const double tau = nu / (D[o] + sqrt(D[o] * D[o] + nu)); // s = D_o + tau
  for (int64_t i = 0; i < K; ++i) {
    dm[i] = (D[i] - D[o]) - tau;
    dp[i] = (D[i] + D[o]) + tau;
  }
  return D[o] + tau;
}

datamunge_status datamunge_nn_bidiagonal_secular_f64(
    int64_t n, int64_t first, int64_t end, const double* poles, const double* z,
    double* minus, double* plus, double* scratch, double* values) {
  if (n <= 0 || first < 0 || end < first || end > n ||
      (end != first && (!poles || !z || !minus || !plus || !scratch || !values)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "svd: invalid secular storage or root range");
  if (first == end)
    return DATAMUNGE_OK;
  if (!view_fits(end - first, n, n, 1) || !view_fits(2, n, n, 1))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "svd: secular extent");
  if (n == 1) {
    *values = hypot(poles[0], z[0]);
    *minus = poles[0] - *values;
    *plus = poles[0] + *values;
    return DATAMUNGE_OK;
  }
  double* weight = scratch + n;
  for (int64_t i = 0; i < n; ++i)
    weight[i] = z[i] * z[i];
  for (int64_t j = first; j < end; ++j) {
    const int64_t row = j - first;
    values[row] = svd_secular(n, j, poles, weight, minus + row * n, plus + row * n, scratch);
  }
  return DATAMUNGE_OK;
}

enum { eigen_leaf = 32, eigen_grain = 4096 };

/** @brief Kernels and worker pool used by the spectral divide-and-conquer solvers. */
typedef struct HouseholderExecution {
  datamunge_nn_HouseholderOpsF64        kernels; /**< Matrix multiplication for the merge. */
  const datamunge_nn_TridiagonalOpsF64* ops;     /**< Synchronous block executor. */
} HouseholderExecution;

/** @brief Run column work with the same cutoff as the original Householder driver. */
static datamunge_status householder_split(
    const HouseholderExecution*        exec,
    int64_t                      n,
    int64_t                      cost,
    datamunge_nn_TridiagonalTask task,
    void*                        data) {
  const int64_t grain = split_entries / (8 * cost);
  return tridiagonal_run(
      exec->ops, n * cost >= split_entries, n, grain > 0 ? grain : 1, task, data);
}

/** @brief Set a packed column-major block to the identity, with optional column padding. */
static void householder_identity(double* z, int64_t n, int64_t ldz) {
  for (int64_t c = 0; c < n; ++c) {
    double* column = z + c * ldz;
    memset(column, 0, (size_t)n * sizeof *column);
    column[c] = 1.0;
  }
}

/** @brief Rotate columns of the current basis in place. */
static void rotate_columns(int64_t n, double* x, double* y, double c, double s) {
  for (int64_t i = 0; i < n; ++i) {
    const double a = x[i], b = y[i];
    x[i] = c * a + s * b;
    y[i] = c * b - s * a;
  }
}

/** @brief Sort a QL leaf by swapping eigenvalues and their columns together. */
static void eigen_sort_leaf(int64_t n, double* d, double* z, int64_t ldz) {
  for (int64_t i = 0; i + 1 < n; ++i) {
    int64_t k = i;
    for (int64_t j = i + 1; j < n; ++j)
      if (d[j] < d[k])
        k = j;
    if (k != i) {
      swap_double(d + i, d + k);
      for (int64_t row = 0; row < n; ++row)
        swap_double(z + row + i * ldz, z + row + k * ldz);
    }
  }
}

/** @brief Track an eigenvalue and its column, with insertion order for exact ties. */
typedef struct SpectralColumn {
  double  value;    /**< Eigenvalue. */
  int64_t column;   /**< Column in the active product, or active count plus a deflated index. */
  int64_t sequence; /**< Position before sorting. */
} SpectralColumn;

/** @brief Sort eigenvectors in ascending eigenvalue order, preserving ties. */
static int spectral_column_order(const void* lhs, const void* rhs) {
  const SpectralColumn* a     = lhs;
  const SpectralColumn* b     = rhs;
  const int          order = eigenvalue_order(&a->value, &b->value);
  return order != 0 ? order : (a->sequence > b->sequence) - (a->sequence < b->sequence);
}

/** @brief State and scratch for one rank-one correction of two solved tridiagonal blocks. */
typedef struct EigenMerge {
  int64_t  n, split, ldz, active;     /**< Order, tear point, basis stride, active poles. */
  double   rho;                       /**< Strength of the rank-one correction. */
  double * d, *z;                     /**< Eigenvalues and eigenvectors being updated. */
  int64_t *keep, *deflated, *grouped; /**< Indices in the two input bases. */
  double *values, *poles, *weights, *adjusted; /**< Roots and the original and corrected weights. */
  double* weighted;                          /**< Fixed numerators of the secular equation. */
  double *delta, *basis, *u, *next;            /**< Pole differences and grouped basis products. */
  double* out;                                 /**< Sorted output before copying into the basis. */
  SpectralColumn* items; /**< Associated values and columns for final ordering. */
} EigenMerge;

/** @brief Merge the sorted input halves without reordering tied columns. */
static void merge_sorted_indices(const double* d, int64_t n, int64_t split, int64_t* order) {
  int64_t top = 0, bottom = split;
  for (int64_t j = 0; j < n; ++j) {
    if (top == split || (bottom < n && d[bottom] < d[top]))
      order[j] = bottom++;
    else
      order[j] = top++;
  }
}

/** @brief Deflate small weights and rotate nearly coincident poles, as in LAPACK dlaed2. */
static void eigen_deflate(
    EigenMerge*    merge,
    const int64_t* order,
    double*        weights,
    int*           type,
    double         tolerance) {
  const int64_t n = merge->n, ldz = merge->ldz;
  double*       d    = merge->d;
  int64_t       keep = 0, deflated = 0, prev = -1;
  for (int64_t i = 0; i < n; ++i) {
    const int64_t j = order[i];
    if (merge->rho * fabs(weights[j]) <= tolerance) {
      merge->deflated[deflated++] = j;
      continue;
    }
    if (prev < 0) {
      prev = j;
      continue;
    }
    double       s = weights[prev], c = weights[j];
    const double tau = hypot(c, s), separation = d[j] - d[prev];
    c /= tau;
    s = -s / tau;
    if (fabs(separation * c * s) <= tolerance) {
      weights[j]    = tau;
      weights[prev] = 0.0;
      rotate_columns(n, merge->z + prev * ldz, merge->z + j * ldz, c, s);
      if (type[prev] != type[j])
        type[j] = 2;
      const double dp = d[prev], dj = d[j];
      d[prev]                     = dp * c * c + dj * s * s;
      d[j]                        = dp * s * s + dj * c * c;
      merge->deflated[deflated++] = prev;
    } else {
      merge->keep[keep++] = prev;
    }
    prev = j;
  }
  if (prev >= 0)
    merge->keep[keep++] = prev;
  merge->active = keep;
}

/** @brief Solve independent secular roots, retaining accurately shifted pole differences. */
static datamunge_status eigen_roots(int64_t first, int64_t end, void* data) {
  EigenMerge*   merge = data;
  const int64_t k     = merge->active;
  for (int64_t j = first; j < end; ++j)
    merge->values[j] =
        eig_secular(k, j, merge->poles, merge->weights, merge->weighted, merge->rho, merge->delta + j * k);
  return DATAMUNGE_OK;
}

/** @brief Form the weights for which the computed secular roots are exact. */
static datamunge_status eigen_adjust_weights(int64_t first, int64_t end, void* data) {
  EigenMerge*   merge = data;
  const int64_t k     = merge->active;
  const double* delta = merge->delta;
  const double* poles = merge->poles;
  for (int64_t i = first; i < end; ++i) {
    double product = -delta[i + i * k];
    for (int64_t j = 0; j < k; ++j)
      if (j != i)
        product *= delta[i + j * k] / (poles[i] - poles[j]);
    merge->adjusted[i] = copysign(sqrt(product / merge->rho), merge->weights[i]);
  }
  return DATAMUNGE_OK;
}

/** @brief Pack the retained basis, grouped by structural nonzero row blocks. */
static datamunge_status eigen_pack_basis(int64_t first, int64_t end, void* data) {
  const EigenMerge* merge = data;
  const int64_t     n     = merge->n;
  for (int64_t q = first; q < end; ++q) {
    const int64_t column = merge->keep[merge->grouped[q]];
    memcpy(merge->basis + q * n, merge->z + column * merge->ldz, (size_t)n * sizeof *merge->z);
  }
  return DATAMUNGE_OK;
}

/** @brief Normalize each secular eigenvector in the grouped basis order. */
static datamunge_status eigen_normalize(int64_t first, int64_t end, void* data) {
  const EigenMerge* merge = data;
  const int64_t     k     = merge->active;
  for (int64_t j = first; j < end; ++j) {
    double  norm   = 0.0;
    double* column = merge->u + j * k;
    for (int64_t q = 0; q < k; ++q) {
      const int64_t i = merge->grouped[q];
      column[q]       = merge->adjusted[i] / merge->delta[i + j * k];
      norm += column[q] * column[q];
    }
    const double inverse = 1.0 / sqrt(norm);
    for (int64_t q = 0; q < k; ++q)
      column[q] *= inverse;
  }
  return DATAMUNGE_OK;
}

/** @brief Solve for the retained columns and apply the Gu-Eisenstat vectors with two GEMMs. */
static datamunge_status eigen_merge_active(
    EigenMerge*           merge,
    const double*         weights,
    const int*            type,
    const HouseholderExecution* exec) {
  const int64_t n = merge->n, k = merge->active;
  for (int64_t i = 0; i < k; ++i) {
    merge->poles[i]   = merge->d[merge->keep[i]];
    merge->weights[i] = weights[merge->keep[i]];
  }
  for (int64_t i = 0; i < k; ++i)
    merge->weighted[i] = merge->rho * merge->weights[i] * merge->weights[i];
  const int64_t size_grain = eigen_grain / k;
  const int64_t grain      = size_grain > 0 ? size_grain : 1;
  DATAMUNGE_TRY(tridiagonal_run(exec->ops, true, k, grain, eigen_roots, merge));
  DATAMUNGE_TRY(tridiagonal_run(exec->ops, true, k, grain, eigen_adjust_weights, merge));

  int64_t count[4] = {0};
  int64_t index    = 0;
  for (int t = 1; t <= 3; ++t)
    for (int64_t i = 0; i < k; ++i)
      if (type[merge->keep[i]] == t) {
        merge->grouped[index++] = i;
        ++count[t];
      }
  DATAMUNGE_TRY(householder_split(exec, k, n, eigen_pack_basis, merge));
  DATAMUNGE_TRY(tridiagonal_run(exec->ops, true, k, grain, eigen_normalize, merge));

  const int64_t m = merge->split, top = count[1] + count[2], bottom = count[2] + count[3];
  if (top)
    DATAMUNGE_TRY(exec->kernels.gemm(
        false, false, m, k, top, 1.0, merge->basis, n, merge->u, k, 0.0, merge->next, n));
  if (bottom)
    DATAMUNGE_TRY(exec->kernels.gemm(
        false,
        false,
        n - m,
        k,
        bottom,
        1.0,
        merge->basis + m + count[1] * n,
        n,
        merge->u + count[1],
        k,
        0.0,
        merge->next + m,
        n));
  return DATAMUNGE_OK;
}

/** @brief Gather into the basis directly if all columns are active, or into scratch otherwise. */
static datamunge_status eigen_gather(int64_t first, int64_t end, void* data) {
  const EigenMerge* merge = data;
  const int64_t     n = merge->n, k = merge->active;
  double* dest = merge->out ? merge->out : merge->z;
  const int64_t stride = merge->out ? n : merge->ldz;
  for (int64_t c = first; c < end; ++c) {
    const int64_t src = merge->items[c].column;
    const double* col = src < k ? merge->next + src * n : merge->z + (src - k) * merge->ldz;
    memcpy(dest + c * stride, col, (size_t)n * sizeof *col);
  }
  return DATAMUNGE_OK;
}

/** @brief Copy sorted columns back to the basis at its original stride. */
static datamunge_status eigen_copy_back(int64_t first, int64_t end, void* data) {
  const EigenMerge* merge = data;
  const int64_t     n     = merge->n;
  for (int64_t c = first; c < end; ++c)
    memcpy(merge->z + c * merge->ldz, merge->out + c * n, (size_t)n * sizeof *merge->z);
  return DATAMUNGE_OK;
}

/** @brief Join two solved halves with their removed rank-one correction. */
static datamunge_status eigen_finish_merge(
    EigenMerge*           merge,
    const double*         weights,
    const int*            type,
    const HouseholderExecution* exec) {
  const int64_t    n = merge->n, k = merge->active;
  datamunge_status status = DATAMUNGE_OK;
  if (k) {
    merge->delta = datamunge_alloc((size_t)(k * k) * sizeof *merge->delta);
    merge->basis = datamunge_alloc((size_t)(n * k) * sizeof *merge->basis);
    merge->u     = datamunge_alloc((size_t)(k * k) * sizeof *merge->u);
    merge->next  = datamunge_calloc((size_t)(n * k), sizeof *merge->next);
    status       = merge->delta && merge->basis && merge->u && merge->next
                       ? eigen_merge_active(merge, weights, type, exec)
                       : DATAMUNGE_NO_MEMORY;
    datamunge_free(merge->u);
    datamunge_free(merge->basis);
    datamunge_free(merge->delta);
  }
  if (status == DATAMUNGE_OK) {
    for (int64_t j = 0; j < k; ++j)
      merge->items[j] = (SpectralColumn){merge->values[j], j, j};
    for (int64_t j = k; j < n; ++j) {
      const int64_t c = merge->deflated[j - k];
      merge->items[j] = (SpectralColumn){merge->d[c], k + c, j};
    }
    for (int64_t j = 1; j < n; ++j)
      if (spectral_column_order(merge->items + j - 1, merge->items + j) > 0) {
        qsort(merge->items, (size_t)n, sizeof *merge->items, spectral_column_order);
        break;
      }
    if (k < n) {
      merge->out = datamunge_alloc((size_t)(n * n) * sizeof *merge->out);
      if (!merge->out)
        status = DATAMUNGE_NO_MEMORY;
    }
    if (status == DATAMUNGE_OK)
      status = householder_split(exec, n, n, eigen_gather, merge);
    if (status == DATAMUNGE_OK) {
      for (int64_t j = 0; j < n; ++j)
        merge->d[j] = merge->items[j].value;
      if (merge->out)
        status = householder_split(exec, n, n, eigen_copy_back, merge);
    }
  }
  datamunge_free(merge->out);
  datamunge_free(merge->next);
  return status;
}

/** @brief Prepare the weights of the secular correction and merge two sorted bases. */
static datamunge_status eigen_merge(
    int64_t               n,
    int64_t               m,
    double*               d,
    double*               z,
    int64_t               ldz,
    double                beta,
    const HouseholderExecution* exec) {
  const double     rho  = 2.0 * fabs(beta);
  const double     sign = beta < 0.0 ? -1.0 : 1.0, norm = sqrt(0.5);
  double*          workspace = datamunge_alloc((size_t)(5 * n) * sizeof *workspace);
  int64_t*         indices   = datamunge_alloc((size_t)(4 * n) * sizeof *indices);
  int*             type      = datamunge_alloc((size_t)n * sizeof *type);
  SpectralColumn*     items     = datamunge_alloc((size_t)n * sizeof *items);
  datamunge_status status    = DATAMUNGE_NO_MEMORY;
  if (workspace && indices && type && items) {
    double* weights = workspace;
    double  dmax = 0.0, zmax = 0.0;
    for (int64_t i = 0; i < n; ++i) {
      weights[i] = i < m ? z[m - 1 + i * ldz] * norm : sign * z[m + i * ldz] * norm;
      type[i]    = i < m ? 1 : 3;
      dmax       = max_ordered(dmax, fabs(d[i]));
      zmax       = max_ordered(zmax, fabs(weights[i]));
    }
    const double tolerance = 8.0 * (DBL_EPSILON / 2) * max_ordered(dmax, rho * zmax);
    EigenMerge   merge     = {
              .n        = n,
              .split    = m,
              .ldz      = ldz,
              .rho      = rho,
              .d        = d,
              .z        = z,
              .keep     = indices + n,
              .deflated = indices + 2 * n,
              .grouped  = indices + 3 * n,
              .values   = workspace + n,
              .poles    = workspace + 2 * n,
              .weights  = workspace + 3 * n,
              .weighted = workspace,
              .adjusted = workspace + 4 * n,
                    .items    = items};
    merge_sorted_indices(d, n, m, indices);
    eigen_deflate(&merge, indices, weights, type, tolerance);
    status = eigen_finish_merge(&merge, weights, type, exec);
  }
  datamunge_free(items);
  datamunge_free(type);
  datamunge_free(indices);
  datamunge_free(workspace);
  return status;
}

/** @brief Basis whose two solved diagonal blocks still have unspecified off-block entries. */
typedef struct EigenBasis {
  int64_t n, split, ldz;
  double* z;
} EigenBasis;

/** @brief Initialize off-block zeros in independent column slices. */
static datamunge_status eigen_zero_off_block(int64_t first, int64_t end, void* data) {
  const EigenBasis* basis = data;
  for (int64_t c = first; c < end; ++c) {
    double* col = basis->z + c * basis->ldz;
    if (c < basis->split)
      memset(col + basis->split, 0, (size_t)(basis->n - basis->split) * sizeof *col);
    else
      memset(col, 0, (size_t)basis->split * sizeof *col);
  }
  return DATAMUNGE_OK;
}

/** @brief Merge solved diagonal blocks after completing the block-diagonal basis. */
static datamunge_status
eigen_join(int64_t n, double* d, double* z, int64_t ldz, double beta, const HouseholderExecution* exec) {
  EigenBasis basis = {n, n / 2, ldz, z};
  DATAMUNGE_TRY(householder_split(exec, n, n, eigen_zero_off_block, &basis));
  return eigen_merge(n, basis.split, d, z, ldz, beta, exec);
}

/** @brief Remove the coupling at a bisection, returning the signed off-diagonal. */
static double eigen_tear(double* d, const double* e, int64_t middle) {
  const double beta = e[middle - 1];
  d[middle - 1] -= fabs(beta);
  d[middle] -= fabs(beta);
  return beta;
}

/** @brief Recurse to QL leaves and restore each tear by a secular merge. */
static datamunge_status
eigen_subtree(int64_t n, double* d, double* e, double* z, int64_t ldz, const HouseholderExecution* exec) {
  if (n <= eigen_leaf) {
    householder_identity(z, n, ldz);
    DATAMUNGE_TRY(tridiagonal_ql(n, d, e, z, ldz, n));
    eigen_sort_leaf(n, d, z, ldz);
    return DATAMUNGE_OK;
  }
  const int64_t m    = n / 2;
  const double  beta = eigen_tear(d, e, m);
  DATAMUNGE_TRY(eigen_subtree(m, d, e, z, ldz, exec));
  DATAMUNGE_TRY(eigen_subtree(n - m, d + m, e + m, z + m + m * ldz, ldz, exec));
  return eigen_join(n, d, z, ldz, beta, exec);
}

/** @brief A subproblem or post-order merge above the independently solved subtrees. */
typedef struct EigenNode {
  int64_t start, n;
  double  beta;
} EigenNode;

/** @brief Task arrays and buffers for a tridiagonal eigendecomposition. */
typedef struct EigenPlan {
  double *       d, *e, *z;
  int64_t        n, limit, subtrees, merges;
  EigenNode *    leaves, *joins;
  HouseholderExecution serial;
} EigenPlan;

/** @brief Record a tear tree up to the requested parallel subtree size. */
static void eigen_plan(EigenPlan* plan, int64_t start, int64_t n) {
  if (n <= plan->limit) {
    plan->leaves[plan->subtrees++] = (EigenNode){start, n, 0.0};
    return;
  }
  const int64_t m    = n / 2;
  const double  beta = eigen_tear(plan->d + start, plan->e + start, m);
  eigen_plan(plan, start, m);
  eigen_plan(plan, start + m, n - m);
  plan->joins[plan->merges++] = (EigenNode){start, n, beta};
}

/** @brief Solve disjoint subtrees using serial schedules inside each task. */
static datamunge_status eigen_subtrees(int64_t first, int64_t end, void* data) {
  const EigenPlan* plan = data;
  for (int64_t j = first; j < end; ++j) {
    const EigenNode* node = plan->leaves + j;
    const int64_t    off  = node->start;
    DATAMUNGE_TRY(eigen_subtree(
        node->n,
        plan->d + off,
        plan->e + off,
        plan->z + off * (1 + plan->n),
        plan->n,
        &plan->serial));
  }
  return DATAMUNGE_OK;
}

/** @brief Run independent subtrees, then join the upper levels in dependency order. */
static datamunge_status
eigen_solve(int64_t n, double* d, double* e, double* z, int threads, const HouseholderExecution* exec) {
  if (threads == 1 || !exec->ops || !exec->ops->run || n <= eigen_leaf)
    return eigen_subtree(n, d, e, z, n, exec);
  const int64_t parts = 2 * (int64_t)threads;
  const int64_t chunk = (n + parts - 1) / parts;
  const int64_t limit = chunk > eigen_leaf ? chunk : eigen_leaf;
  /* A split stops with at least floor((limit + 1) / 2) entries in each leaf. */
  const int64_t max_leaves = n / ((limit + 1) / 2);
  EigenNode*    nodes      = datamunge_alloc((size_t)(2 * max_leaves) * sizeof *nodes);
  if (!nodes)
    return DATAMUNGE_NO_MEMORY;
  EigenPlan plan = {d, e, z, n, limit, 0, 0, nodes, nodes + max_leaves, {exec->kernels, NULL}};
  eigen_plan(&plan, 0, n);
  datamunge_status status =
      tridiagonal_run(exec->ops, true, plan.subtrees, 1, eigen_subtrees, &plan);
  for (int64_t j = 0; status == DATAMUNGE_OK && j < plan.merges; ++j) {
    const EigenNode* node = plan.joins + j;
    const int64_t    off  = node->start;
    status                = eigen_join(node->n, d + off, z + off * (1 + n), n, node->beta, exec);
  }
  datamunge_free(nodes);
  return status;
}

datamunge_status datamunge_nn_tridiagonal_vectors_f64(
    int64_t                               n,
    double*                               d,
    const double*                         e_in,
    double*                               z,
    int                                   threads,
    const datamunge_nn_TridiagonalOpsF64* ops) {
  if (n < 0 || threads < 1 || (n && (!d || !z)) || (n > 1 && !e_in))
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "eigh: invalid tridiagonal eigenvector storage");
  if (!view_fits(n, n, n, 1))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "eigh: tridiagonal eigenvector extent");
  if (!n)
    return DATAMUNGE_OK;
  if (n == 1) {
    z[0] = 1.0;
    return DATAMUNGE_OK;
  }
  double scale = 0.0;
  for (int64_t i = 0; i < n; ++i) {
    scale = max_ordered(scale, fabs(d[i]));
    if (i + 1 < n)
      scale = max_ordered(scale, fabs(e_in[i]));
  }
  if (scale == 0.0) {
    householder_identity(z, n, n);
    return DATAMUNGE_OK;
  }
  double* e = datamunge_alloc((size_t)n * sizeof *e);
  if (!e)
    return DATAMUNGE_NO_MEMORY;
  memcpy(e, e_in, (size_t)(n - 1) * sizeof *e);
  e[n - 1] = 0.0;
  for (int64_t i = 0; i < n; ++i) {
    d[i] /= scale;
    e[i] /= scale;
  }
  const HouseholderExecution   exec   = {kernels(ops ? ops->householder : NULL), ops};
  const datamunge_status status = eigen_solve(n, d, e, z, threads, &exec);
  datamunge_free(e);
  DATAMUNGE_TRY(status);
  for (int64_t i = 0; i < n; ++i)
    d[i] *= scale;
  return DATAMUNGE_OK;
}

/** @brief Borrowed input and its column-major lower triangle. */
typedef struct EigenInput {
  const double* a;
  double*       lower;
  int64_t       n;
} EigenInput;

/** @brief Copy only the lower triangle, tiling the transpose over independent column ranges. */
static datamunge_status eigen_pack_lower(int64_t first, int64_t end, void* data) {
  const EigenInput* input = data;
  const int64_t     n     = input->n;
  const int64_t     lo = first * transpose_tile, hi = min_index(n, end * transpose_tile);
  for (int64_t i0 = lo; i0 < n; i0 += transpose_tile) {
    const int64_t i1      = min_index(n, i0 + transpose_tile);
    const int64_t col_end = min_index(hi, i1);
    for (int64_t j0 = lo; j0 < col_end; j0 += transpose_tile) {
      const int64_t j1 = min_index(col_end, j0 + transpose_tile);
      for (int64_t j = j0; j < j1; ++j)
        for (int64_t i = i0 > j ? i0 : j; i < i1; ++i)
          input->lower[i + j * n] = input->a[i * n + j];
    }
  }
  return DATAMUNGE_OK;
}

/** @brief Reduce the symmetric input and choose the appropriate tridiagonal solver. */
static datamunge_status eigh_outputs(
    const double*                         a,
    double*                               values,
    double*                               vectors,
    int64_t                               n,
    int                                   threads,
    double*                               matrix,
    double*                               d,
    double*                               e,
    double*                               tau,
    double*                               z,
    const datamunge_nn_TridiagonalOpsF64* ops) {
  const datamunge_nn_HouseholderOpsF64* householder = ops ? ops->householder : NULL;
  const HouseholderExecution                  exec        = {kernels(householder), ops};
  EigenInput                            input       = {a, matrix, n};
  DATAMUNGE_TRY(householder_split(
      &exec,
      (n + transpose_tile - 1) / transpose_tile,
      n * transpose_tile,
      eigen_pack_lower,
      &input));
  DATAMUNGE_TRY(datamunge_nn_tridiagonalize_f64(matrix, n, n, d, e, tau, ops));
  if (vectors) {
    DATAMUNGE_TRY(datamunge_nn_tridiagonal_vectors_f64(n, d, e, z, threads, ops));
    if (n > 1)
      DATAMUNGE_TRY(datamunge_nn_apply_householder_f64(
          false, n - 1, n, n - 1, matrix + 1, 1, n, tau, z + 1, n, false, householder));
    memcpy(values, d, (size_t)n * sizeof *values);
    return exec.kernels.transpose(z, n, vectors, n, n, n);
  }
  DATAMUNGE_TRY(datamunge_nn_tridiagonal_values_f64(n, d, e));
  memcpy(values, d, (size_t)n * sizeof *values);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_eigh_householder_f64(
    const double*                         a,
    double*                               values,
    double*                               vectors,
    int64_t                               n,
    int                                   threads,
    const datamunge_nn_TridiagonalOpsF64* ops) {
  if (n < 0 || threads < 1 || (n && (!a || !values)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "eigh: invalid matrix or output storage");
  if (!n)
    return DATAMUNGE_OK;
  if (!view_fits(n, n, n, 1))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "eigh: matrix extent");
  if (n == 1) {
    *values = *a;
    if (vectors)
      *vectors = 1.0;
    return DATAMUNGE_OK;
  }
  const size_t     elems  = (size_t)(n * n);
  double*          matrix = datamunge_alloc(elems * sizeof *matrix);
  double*          d      = datamunge_alloc((size_t)n * sizeof *d);
  double*          e      = datamunge_alloc((size_t)(n - 1) * sizeof *e);
  double*          tau    = datamunge_alloc((size_t)(n - 1) * sizeof *tau);
  double*          z      = vectors ? datamunge_alloc(elems * sizeof *z) : NULL;
  datamunge_status status = DATAMUNGE_NO_MEMORY;
  if (matrix && d && e && tau && (!vectors || z))
    status = eigh_outputs(a, values, vectors, n, threads, matrix, d, e, tau, z, ops);
  datamunge_free(z);
  datamunge_free(tau);
  datamunge_free(e);
  datamunge_free(d);
  datamunge_free(matrix);
  return status;
}

enum { svd_leaf = 12 };

/** @brief Complete a Jacobi leaf's right basis with twice-orthogonalized coordinate vectors. */
static void svd_complete_columns(double* q, int64_t ldq, int64_t n, bool* missing) {
  double       candidate[svd_leaf + 1], best[svd_leaf + 1] = {0};
  const size_t bytes = (size_t)n * sizeof *candidate;
  for (int64_t c = 0; c < n; ++c) {
    if (!missing[c])
      continue;
    double best_norm = -1.0;
    for (int64_t e = 0; e < n; ++e) {
      memset(candidate, 0, bytes);
      candidate[e] = 1.0;
      for (int pass = 0; pass < 2; ++pass)
        for (int64_t o = 0; o < n; ++o) {
          if (missing[o])
            continue;
          const double* column = q + o * ldq;
          double        dot    = 0.0;
          for (int64_t i = 0; i < n; ++i)
            dot += column[i] * candidate[i];
          for (int64_t i = 0; i < n; ++i)
            candidate[i] -= dot * column[i];
        }
      double length = 0.0;
      for (int64_t i = 0; i < n; ++i)
        length += candidate[i] * candidate[i];
      if (length > best_norm) {
        best_norm = length;
        memcpy(best, candidate, bytes);
      }
      if (length > 0.5)
        break;
    }
    const double inverse = 1.0 / sqrt(best_norm);
    for (int64_t i = 0; i < n; ++i)
      q[i + c * ldq] = best[i] * inverse;
    missing[c] = false;
  }
}

/** @brief Compute both singular vector bases of a small bidiagonal leaf by one-sided Jacobi. */
static datamunge_status svd_bidiagonal_leaf(
    int64_t                     rows,
    bool                        extra,
    double*                     d,
    const double*               e,
    double*                     u,
    int64_t                     ldu,
    double*                     v,
    int64_t                     ldv,
    const HouseholderExecution* exec) {
  const int64_t cols                         = rows + extra;
  double        g[(svd_leaf + 1) * svd_leaf] = {0}, w[svd_leaf * svd_leaf] = {0};
  for (int64_t row = 0; row < rows; ++row) {
    g[row + row * cols] = d[row];
    if (row + 1 < cols)
      g[row + 1 + row * cols] = e[row];
    w[row + row * rows] = 1.0;
  }
  for (int sweep = 0; sweep < 80; ++sweep) {
    bool rotated = false;
    for (int64_t p = 0; p + 1 < rows; ++p)
      for (int64_t q = p + 1; q < rows; ++q) {
        double* a     = g + p * cols;
        double* b     = g + q * cols;
        double  alpha = 0.0, beta = 0.0, gamma = 0.0;
        for (int64_t i = 0; i < cols; ++i) {
          alpha += a[i] * a[i];
          beta += b[i] * b[i];
          gamma += a[i] * b[i];
        }
        if (gamma == 0.0 || fabs(gamma) <= 1e-15 * sqrt(alpha * beta))
          continue;
        rotated           = true;
        const double zeta = (beta - alpha) / (2.0 * gamma);
        const double t    = (zeta >= 0 ? 1.0 : -1.0) / (fabs(zeta) + hypot(1.0, zeta));
        const double c = 1.0 / sqrt(1.0 + t * t), s = c * t;
        rotate_columns(cols, a, b, c, -s);
        rotate_columns(rows, w + p * rows, w + q * rows, c, -s);
      }
    if (!rotated)
      break;
  }
  SpectralColumn order[svd_leaf];
  for (int64_t r = 0; r < rows; ++r) {
    double value;
    DATAMUNGE_TRY(norm(cols, g + r * cols, 1, &value, &exec->kernels));
    order[r] = (SpectralColumn){value, r, r};
  }
  qsort(order, (size_t)rows, sizeof *order, spectral_column_order);
  bool missing[svd_leaf + 1] = {0};
  for (int64_t c = 0; c < rows; ++c) {
    const int64_t row   = order[c].column;
    const double  value = order[c].value;
    d[c]                = value;
    memcpy(u + c * ldu, w + row * rows, (size_t)rows * sizeof *u);
    if (value > DBL_MIN)
      for (int64_t i = 0; i < cols; ++i)
        v[i + c * ldv] = g[i + row * cols] / value;
    else
      missing[c] = true;
  }
  if (extra)
    missing[rows] = true;
  svd_complete_columns(v, ldv, cols, missing);
  return DATAMUNGE_OK;
}

/** @brief Pack a selected basis and the matching rows of its multiplier in structural groups. */
typedef struct SvdProduct {
  const double * basis, *multiplier;
  const int64_t *selected, *perm;
  double *       packed_basis, *packed_multiplier;
  int64_t        rows, k, stride;
} SvdProduct;

/** @brief Copy independent grouped columns before multiplying the two row blocks. */
static datamunge_status svd_pack_product(int64_t first, int64_t end, void* data) {
  const SvdProduct* work = data;
  const int64_t     k = work->k, rows = work->rows;
  for (int64_t j = first; j < end; ++j) {
    const double* col = work->basis + work->selected[work->perm[j]] * work->stride;
    memcpy(work->packed_basis + j * rows, col, (size_t)rows * sizeof *col);
    for (int64_t p = 0; p < k; ++p)
      work->packed_multiplier[p + j * k] = work->multiplier[work->perm[p] + j * k];
  }
  return DATAMUNGE_OK;
}

/** @brief Test whether the requested slice of a basis column contributes to a product. */
static bool svd_nonzero(const double* col, int64_t first, int64_t end) {
  for (int64_t i = first; i < end; ++i)
    if (col[i] != 0.0)
      return true;
  return false;
}

/** @brief Multiply selected basis columns, skipping structural zeros outside each row block. */
static datamunge_status svd_block_product(
    int64_t                     rows,
    int64_t                     split,
    const double*               basis,
    int64_t                     stride,
    const int64_t*              selected,
    const double*               w,
    int64_t                     k,
    double*                     out,
    const HouseholderExecution* exec) {
  int*             group  = datamunge_alloc((size_t)k * sizeof *group);
  int64_t*         perm   = datamunge_alloc((size_t)k * sizeof *perm);
  double*          qp     = datamunge_alloc((size_t)(rows * k) * sizeof *qp);
  double*          wp     = datamunge_alloc((size_t)(k * k) * sizeof *wp);
  datamunge_status status = DATAMUNGE_NO_MEMORY;
  if (group && perm && qp && wp) {
    int64_t count[3] = {0};
    for (int64_t i = 0; i < k; ++i) {
      const double* col = basis + selected[i] * stride;
      const bool    top = svd_nonzero(col, 0, split), bottom = svd_nonzero(col, split, rows);
      group[i] = bottom ? (top ? 1 : 2) : 0;
      ++count[group[i]];
    }
    int64_t offsets[3] = {0, count[0], count[0] + count[1]};
    for (int64_t i = 0; i < k; ++i)
      perm[offsets[group[i]]++] = i;
    SvdProduct work = {basis, w, selected, perm, qp, wp, rows, k, stride};
    status          = householder_split(exec, k, rows + k, svd_pack_product, &work);
    if (status == DATAMUNGE_OK && offsets[1])
      status = exec->kernels.gemm(
          false, false, split, k, offsets[1], 1.0, qp, rows, wp, k, 0.0, out, rows);
    if (status == DATAMUNGE_OK && k > count[0])
      status = exec->kernels.gemm(
          false,
          false,
          rows - split,
          k,
          k - count[0],
          1.0,
          qp + count[0] * rows + split,
          rows,
          wp + count[0],
          k,
          0.0,
          out + split,
          rows);
  }
  datamunge_free(wp);
  datamunge_free(qp);
  datamunge_free(perm);
  datamunge_free(group);
  return status;
}

/** @brief State for the active roots and vectors of a bidiagonal rank-one correction. */
typedef struct SvdTransform {
  int64_t k;
  double *poles, *weights, *values, *delta, *plus, *adjusted, *left, *right;
} SvdTransform;

/** @brief Solve a range of secular roots and form their factored pole differences. */
static datamunge_status svd_active_roots(int64_t first, int64_t end, void* data) {
  SvdTransform* work    = data;
  const int64_t k       = work->k;
  double*       scratch = datamunge_alloc((size_t)(2 * k) * sizeof *scratch);
  if (!scratch)
    return DATAMUNGE_NO_MEMORY;
  const datamunge_status status = datamunge_nn_bidiagonal_secular_f64(
      k,
      first,
      end,
      work->poles,
      work->weights,
      work->delta + first * k,
      work->plus + first * k,
      scratch,
      work->values + first);
  datamunge_free(scratch);
  DATAMUNGE_TRY(status);
  /* Both subsequent phases use the same (D_i - s_j) (D_i + s_j). */
  for (int64_t p = first * k; p < end * k; ++p)
    work->delta[p] *= work->plus[p];
  return DATAMUNGE_OK;
}

/** @brief Reconstruct the signed rank-one weights from the computed roots. */
static datamunge_status svd_active_weights(int64_t first, int64_t end, void* data) {
  SvdTransform* work = data;
  const int64_t k    = work->k;
  const double* d    = work->poles;
  for (int64_t i = first; i < end; ++i) {
    double product = -work->delta[i + i * k];
    for (int64_t j = 0; j < k; ++j)
      if (i != j)
        product *= work->delta[i + j * k] / ((d[i] - d[j]) * (d[i] + d[j]));
    work->adjusted[i] = copysign(sqrt(product), work->weights[i]);
  }
  return DATAMUNGE_OK;
}

/** @brief Build and normalize both sets of secular singular vectors in coordinate order. */
static datamunge_status svd_active_vectors(int64_t first, int64_t end, void* data) {
  SvdTransform* work = data;
  const int64_t k    = work->k;
  for (int64_t j = first; j < end; ++j) {
    double* left  = work->left + j * k;
    double* right = work->right + j * k;
    double  nu = 0.0, nv = 0.0;
    for (int64_t i = 0; i < k; ++i) {
      const double v = work->adjusted[i] / work->delta[i + j * k];
      right[i]       = v;
      left[i]        = i == 0 ? -1.0 : work->poles[i] * v;
      nu += left[i] * left[i];
      nv += v * v;
    }
    const double iu = 1.0 / sqrt(nu), iv = 1.0 / sqrt(nv);
    for (int64_t i = 0; i < k; ++i) {
      left[i] *= iu;
      right[i] *= iv;
    }
  }
  return DATAMUNGE_OK;
}

/** @brief Bidiagonal merge state, with coordinate zero placed at the joining row. */
typedef struct SvdMerge {
  int64_t  rows, cols, middle, ldu, ldv, kept, dropped;
  double * d, *u, *v, *poles, *weights, *dropped_values;
  int64_t *keep, *drop;
} SvdMerge;

/** @brief Map a secular coordinate to a stored column in the original basis. */
static int64_t svd_column(int64_t middle, int64_t coordinate) {
  return coordinate == 0 ? middle : (coordinate <= middle ? coordinate - 1 : coordinate);
}

/** @brief Deflate negligible terms, zero poles and nearly equal poles before the secular solve. */
static void svd_deflate(SvdMerge* merge, const int64_t* order, double tolerance) {
  const int64_t rows = merge->rows, cols = merge->cols, middle = merge->middle;
  const int64_t ldu = merge->ldu, ldv = merge->ldv;
  double*       d            = merge->poles;
  double*       z            = merge->weights;
  int64_t       pending      = -1;
  merge->keep[merge->kept++] = 0;
  for (int64_t i = 0; i < rows - 1; ++i) {
    const int64_t c = order[i] + 1;
    if (fabs(z[c]) <= tolerance) {
      merge->drop[merge->dropped++] = c;
      merge->dropped_values[c]      = d[c];
      continue;
    }
    if (d[c] <= tolerance) {
      const double r = hypot(z[0], z[c]), cs = z[0] / r, sn = z[c] / r;
      double*      vc = merge->v + svd_column(middle, c) * ldv;
      rotate_columns(cols, merge->v + middle * ldv, vc, cs, sn);
      z[0]                     = r;
      z[c]                     = 0.0;
      merge->dropped_values[c] = fabs(cs) * d[c];
      if (cs < 0.0)
        for (int64_t j = 0; j < cols; ++j)
          vc[j] = -vc[j];
      merge->drop[merge->dropped++] = c;
      continue;
    }
    if (pending >= 0 && d[c] - d[pending] <= tolerance) {
      const double  r = hypot(z[pending], z[c]), cs = z[c] / r, sn = z[pending] / r;
      const int64_t p = svd_column(middle, pending), q = svd_column(middle, c);
      rotate_columns(rows, merge->u + p * ldu, merge->u + q * ldu, cs, -sn);
      rotate_columns(cols, merge->v + p * ldv, merge->v + q * ldv, cs, -sn);
      z[pending]      = 0.0;
      z[c]            = r;
      const double dp = d[pending], dc = d[c];
      merge->dropped_values[pending] = cs * cs * dp + sn * sn * dc;
      d[c]                           = sn * sn * dp + cs * cs * dc;
      merge->drop[merge->dropped++]  = pending;
      pending                        = c;
      continue;
    }
    if (pending >= 0)
      merge->keep[merge->kept++] = pending;
    pending = c;
  }
  if (pending >= 0)
    merge->keep[merge->kept++] = pending;
}

/** @brief Sorted set of retained and deflated pairs gathered into scratch before copying back. */
typedef struct SvdColumns {
  SvdMerge*             merge;
  const SpectralColumn* order;
  const double *        new_left, *new_right;
  double *              left, *right;
} SvdColumns;

/** @brief Gather disjoint columns from the new secular products and the deflated basis. */
static datamunge_status svd_gather_columns(int64_t first, int64_t end, void* data) {
  const SvdColumns* work  = data;
  const SvdMerge*   merge = work->merge;
  const int64_t     rows = merge->rows, cols = merge->cols;
  for (int64_t t = first; t < end; ++t) {
    const int64_t source = work->order[t].column;
    const bool    active = source < merge->kept;
    const int64_t column = active ? source : svd_column(merge->middle, source - merge->kept);
    const double* u      = active ? work->new_left + column * rows : merge->u + column * merge->ldu;
    const double* v = active ? work->new_right + column * cols : merge->v + column * merge->ldv;
    memcpy(work->left + t * rows, u, (size_t)rows * sizeof *u);
    memcpy(work->right + t * cols, v, (size_t)cols * sizeof *v);
  }
  return DATAMUNGE_OK;
}

/** @brief Copy the sorted bases to their original column strides. */
static datamunge_status svd_copy_columns(int64_t first, int64_t end, void* data) {
  const SvdColumns* work  = data;
  const SvdMerge*   merge = work->merge;
  const int64_t     rows = merge->rows, cols = merge->cols;
  for (int64_t t = first; t < end; ++t) {
    if (t < rows)
      memcpy(merge->u + t * merge->ldu, work->left + t * rows, (size_t)rows * sizeof *merge->u);
    memcpy(merge->v + t * merge->ldv, work->right + t * cols, (size_t)cols * sizeof *merge->v);
  }
  return DATAMUNGE_OK;
}

/** @brief Order the newly computed and deflated columns, keeping the rectangular null column. */
static datamunge_status svd_merge_columns(
    SvdMerge*                   merge,
    const double*               new_values,
    const double*               new_left,
    const double*               new_right,
    const HouseholderExecution* exec) {
  const int64_t    rows = merge->rows, cols = merge->cols, k = merge->kept;
  SpectralColumn*  order  = datamunge_alloc((size_t)rows * sizeof *order);
  double*          left   = datamunge_alloc((size_t)(rows * rows) * sizeof *left);
  double*          right  = datamunge_alloc((size_t)(cols * cols) * sizeof *right);
  datamunge_status status = DATAMUNGE_NO_MEMORY;
  if (order && left && right) {
    for (int64_t t = 0; t < k; ++t)
      order[t] = (SpectralColumn){new_values[t], t, t};
    for (int64_t t = k; t < rows; ++t) {
      const int64_t c = merge->drop[t - k];
      order[t]        = (SpectralColumn){merge->dropped_values[c], k + c, t};
    }
    for (int64_t t = 1; t < rows; ++t)
      if (spectral_column_order(order + t - 1, order + t) > 0) {
        qsort(order, (size_t)rows, sizeof *order, spectral_column_order);
        break;
      }
    SvdColumns work = {merge, order, new_left, new_right, left, right};
    status          = householder_split(exec, rows, rows + cols, svd_gather_columns, &work);
    if (status == DATAMUNGE_OK) {
      if (cols > rows) {
        const int64_t last = cols - 1;
        memcpy(right + last * cols, merge->v + last * merge->ldv, (size_t)cols * sizeof *right);
      }
      for (int64_t t = 0; t < rows; ++t)
        merge->d[t] = order[t].value;
      status = householder_split(exec, cols, rows + cols, svd_copy_columns, &work);
    }
  }
  datamunge_free(right);
  datamunge_free(left);
  datamunge_free(order);
  return status;
}

/** @brief Solve the active bidiagonal correction and apply its vectors to the retained columns. */
static datamunge_status
svd_merge_active(SvdMerge* merge, int64_t* selected, const HouseholderExecution* exec) {
  const int64_t    rows = merge->rows, cols = merge->cols, k = merge->kept;
  const size_t     elems  = (size_t)(k * k);
  double*          values = datamunge_alloc((size_t)(4 * k) * sizeof *values);
  double*          delta  = datamunge_alloc(elems * sizeof *delta);
  double*          plus   = datamunge_alloc(elems * sizeof *plus);
  double*          u      = datamunge_alloc(elems * sizeof *u);
  double*          v      = datamunge_alloc(elems * sizeof *v);
  double*          left   = datamunge_calloc((size_t)(rows * k), sizeof *left);
  double*          right  = datamunge_calloc((size_t)(cols * k), sizeof *right);
  datamunge_status status = DATAMUNGE_NO_MEMORY;
  if (values && delta && plus && u && v && left && right) {
    SvdTransform work = {k, values, values + k, values + 2 * k, delta, plus, values + 3 * k, u, v};
    for (int64_t i = 0; i < k; ++i) {
      const int64_t c = merge->keep[i];
      work.poles[i]   = merge->poles[c];
      work.weights[i] = merge->weights[c];
      selected[i]     = svd_column(merge->middle, c);
    }
    const int64_t grain = eigen_grain / k > 0 ? eigen_grain / k : 1;
    status              = tridiagonal_run(exec->ops, true, k, grain, svd_active_roots, &work);
    if (status == DATAMUNGE_OK)
      status = tridiagonal_run(exec->ops, true, k, grain, svd_active_weights, &work);
    if (status == DATAMUNGE_OK)
      status = tridiagonal_run(exec->ops, true, k, grain, svd_active_vectors, &work);
    if (status == DATAMUNGE_OK)
      status = svd_block_product(
          rows, merge->middle + 1, merge->u, merge->ldu, selected, u, k, left, exec);
    if (status == DATAMUNGE_OK)
      status = svd_block_product(
          cols, merge->middle + 1, merge->v, merge->ldv, selected, v, k, right, exec);
  }
  datamunge_free(v);
  datamunge_free(u);
  datamunge_free(plus);
  datamunge_free(delta);
  if (status == DATAMUNGE_OK)
    status = svd_merge_columns(merge, values + 2 * k, left, right, exec);
  datamunge_free(right);
  datamunge_free(left);
  datamunge_free(values);
  return status;
}

/** @brief Merge two bidiagonal SVDs across their shared row using a secular rank-one correction. */
static datamunge_status svd_bidiagonal_merge(
    int64_t                     rows,
    bool                        extra,
    int64_t                     middle,
    double*                     d,
    double*                     u,
    int64_t                     ldu,
    double*                     v,
    int64_t                     ldv,
    double                      alpha,
    double                      beta,
    const HouseholderExecution* exec) {
  const int64_t    cols      = rows + extra;
  double*          workspace = datamunge_alloc((size_t)(3 * rows) * sizeof *workspace);
  int64_t*         indices   = datamunge_alloc((size_t)(3 * rows) * sizeof *indices);
  datamunge_status status    = DATAMUNGE_NO_MEMORY;
  if (workspace && indices) {
    double* poles   = workspace;
    double* weights = workspace + rows;
    poles[0]        = 0.0;
    weights[0]      = alpha * v[middle + middle * ldv];
    for (int64_t a = 0; a < middle; ++a) {
      poles[a + 1]   = d[a];
      weights[a + 1] = alpha * v[middle + a * ldv];
    }
    for (int64_t b = middle + 1; b < rows; ++b) {
      poles[b]   = d[b];
      weights[b] = beta * v[middle + 1 + b * ldv];
    }
    if (extra) {
      const double tail = beta * v[middle + 1 + (cols - 1) * ldv];
      const double norm = hypot(weights[0], tail);
      if (norm > 0.0) {
        rotate_columns(
            cols, v + middle * ldv, v + (cols - 1) * ldv, weights[0] / norm, tail / norm);
        weights[0] = norm;
      }
    }
    double dmax = 0.0;
    for (int64_t c = 1; c < rows; ++c)
      dmax = max_ordered(dmax, poles[c]);
    const double epsilon   = 64.0 * (DBL_EPSILON / 2);
    double       tolerance = epsilon * max_ordered(max_ordered(fabs(alpha), fabs(beta)), dmax);
    if (tolerance == 0.0)
      tolerance = epsilon;
    if (fabs(weights[0]) <= tolerance)
      weights[0] = tolerance;

    SvdMerge merge = {
        rows,
        cols,
        middle,
        ldu,
        ldv,
        0,
        0,
        d,
        u,
        v,
        poles,
        weights,
        workspace + 2 * rows,
        indices + rows,
        indices + 2 * rows};
    merge_sorted_indices(poles + 1, rows - 1, middle, indices);
    svd_deflate(&merge, indices, tolerance);
    status = svd_merge_active(&merge, indices, exec);
  }
  datamunge_free(indices);
  datamunge_free(workspace);
  return status;
}

/** @brief Basis blocks with off-block entries awaiting initialization. */
typedef struct SvdBasis {
  int64_t rows, cols, middle, ldu, ldv;
  double *u, *v;
} SvdBasis;

/** @brief Complete the zeros between the left and right subproblem bases. */
static datamunge_status svd_zero_off_block(int64_t first, int64_t end, void* data) {
  const SvdBasis* basis  = data;
  const int64_t   middle = basis->middle;
  for (int64_t c = first; c < end; ++c) {
    if (c < basis->rows) {
      double*       u      = basis->u + c * basis->ldu;
      const int64_t top    = c <= middle ? (c < middle ? 0 : middle) : middle + 1;
      const int64_t bottom = c < middle ? middle : (c == middle ? middle + 1 : basis->rows);
      memset(u, 0, (size_t)top * sizeof *u);
      memset(u + bottom, 0, (size_t)(basis->rows - bottom) * sizeof *u);
    }
    double* v = basis->v + c * basis->ldv;
    if (c <= middle)
      memset(v + middle + 1, 0, (size_t)(basis->cols - middle - 1) * sizeof *v);
    else
      memset(v, 0, (size_t)(middle + 1) * sizeof *v);
  }
  return DATAMUNGE_OK;
}

/** @brief Initialize the joining row and merge two solved bidiagonal subproblems. */
static datamunge_status svd_bidiagonal_join(
    int64_t                     rows,
    bool                        extra,
    double*                     d,
    const double*               e,
    double*                     u,
    int64_t                     ldu,
    double*                     v,
    int64_t                     ldv,
    const HouseholderExecution* exec) {
  const int64_t cols = rows + extra, middle = rows / 2;
  SvdBasis      basis = {rows, cols, middle, ldu, ldv, u, v};
  DATAMUNGE_TRY(householder_split(exec, cols, rows + cols, svd_zero_off_block, &basis));
  u[middle + middle * ldu] = 1.0;
  return svd_bidiagonal_merge(rows, extra, middle, d, u, ldu, v, ldv, d[middle], e[middle], exec);
}

/** @brief Solve successive subproblems and restore each removed bidiagonal row. */
static datamunge_status svd_bidiagonal_subtree(
    int64_t                     rows,
    bool                        extra,
    double*                     d,
    const double*               e,
    double*                     u,
    int64_t                     ldu,
    double*                     v,
    int64_t                     ldv,
    const HouseholderExecution* exec) {
  if (rows <= svd_leaf)
    return svd_bidiagonal_leaf(rows, extra, d, e, u, ldu, v, ldv, exec);
  const int64_t middle = rows / 2, next = middle + 1;
  DATAMUNGE_TRY(svd_bidiagonal_subtree(middle, true, d, e, u, ldu, v, ldv, exec));
  DATAMUNGE_TRY(svd_bidiagonal_subtree(
      rows - next,
      extra,
      d + next,
      e + next,
      u + next * (1 + ldu),
      ldu,
      v + next * (1 + ldv),
      ldv,
      exec));
  return svd_bidiagonal_join(rows, extra, d, e, u, ldu, v, ldv, exec);
}

/** @brief A bidiagonal subproblem, with an optional additional column on the right. */
typedef struct SvdNode {
  int64_t start, rows;
  bool    extra;
} SvdNode;

/** @brief Task arrays and column strides for the bidiagonal divide and conquer. */
typedef struct SvdPlan {
  int64_t              rows, cols, limit, subtrees, merges;
  double *             d, *u, *v;
  const double*        e;
  SvdNode *            leaves, *joins;
  HouseholderExecution serial;
} SvdPlan;

/** @brief Record independent subtrees and the merges above them in dependency order. */
static void svd_plan(SvdPlan* plan, int64_t start, int64_t rows, bool extra) {
  if (rows <= plan->limit) {
    plan->leaves[plan->subtrees++] = (SvdNode){start, rows, extra};
    return;
  }
  const int64_t middle = rows / 2, next = middle + 1;
  svd_plan(plan, start, middle, true);
  svd_plan(plan, start + next, rows - next, extra);
  plan->joins[plan->merges++] = (SvdNode){start, rows, extra};
}

/** @brief Run disjoint subtrees, using serial schedules within each task. */
static datamunge_status svd_subtrees(int64_t first, int64_t end, void* data) {
  const SvdPlan* plan = data;
  for (int64_t j = first; j < end; ++j) {
    const SvdNode* node = plan->leaves + j;
    const int64_t  off  = node->start;
    DATAMUNGE_TRY(svd_bidiagonal_subtree(
        node->rows,
        node->extra,
        plan->d + off,
        plan->e + off,
        plan->u + off * (1 + plan->rows),
        plan->rows,
        plan->v + off * (1 + plan->cols),
        plan->cols,
        &plan->serial));
  }
  return DATAMUNGE_OK;
}

/** @brief Solve the bidiagonal vector problem with the original parallel partitioning. */
static datamunge_status svd_bidiagonal_solve(
    int64_t                     rows,
    bool                        extra,
    double*                     d,
    const double*               e,
    double*                     u,
    double*                     v,
    int                         threads,
    const HouseholderExecution* exec) {
  const int64_t cols = rows + extra;
  if (threads == 1 || !exec->ops || !exec->ops->run || rows <= svd_leaf)
    return svd_bidiagonal_subtree(rows, extra, d, e, u, rows, v, cols, exec);

  const int64_t parts = 2 * (int64_t)threads;
  const int64_t chunk = (rows + parts - 1) / parts;
  const int64_t limit = chunk > svd_leaf ? chunk : svd_leaf;
  /* The smallest leaf is the right child of an even-sized split. */
  const int64_t max_leaves = rows / (limit / 2);
  SvdNode*      nodes      = datamunge_alloc((size_t)(2 * max_leaves) * sizeof *nodes);
  if (!nodes)
    return DATAMUNGE_NO_MEMORY;
  SvdPlan plan = {
      rows, cols, limit, 0, 0, d, u, v, e, nodes, nodes + max_leaves, {exec->kernels, NULL}};
  svd_plan(&plan, 0, rows, extra);
  datamunge_status status = tridiagonal_run(exec->ops, true, plan.subtrees, 1, svd_subtrees, &plan);
  for (int64_t j = 0; status == DATAMUNGE_OK && j < plan.merges; ++j) {
    const SvdNode* node = plan.joins + j;
    const int64_t  off  = node->start;
    status              = svd_bidiagonal_join(
        node->rows,
        node->extra,
        d + off,
        e + off,
        u + off * (1 + rows),
        rows,
        v + off * (1 + cols),
        cols,
        exec);
  }
  datamunge_free(nodes);
  return status;
}

datamunge_status datamunge_nn_bidiagonal_vectors_f64(
    int64_t                               rows,
    bool                                  extra,
    double*                               d,
    const double*                         e_in,
    double*                               u,
    double*                               v,
    int                                   threads,
    const datamunge_nn_TridiagonalOpsF64* ops) {
  if (rows < 0 || threads < 1 || (rows && (!d || !u)) || ((rows || extra) && !v) ||
      ((rows > 1 || (rows && extra)) && !e_in))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "svd: invalid bidiagonal storage");
  if (!rows) {
    if (extra)
      *v = 1.0;
    return DATAMUNGE_OK;
  }
  if (extra && rows == INT64_MAX)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "svd: bidiagonal extent");
  const int64_t cols = rows + extra;
  if (!view_fits(cols, cols, cols, 1))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "svd: bidiagonal extent");
  const int64_t off   = cols - 1;
  double        scale = 0.0;
  for (int64_t i = 0; i < rows; ++i) {
    scale = max_ordered(scale, fabs(d[i]));
    if (i < off)
      scale = max_ordered(scale, fabs(e_in[i]));
  }
  if (scale == 0.0) {
    householder_identity(u, rows, rows);
    householder_identity(v, cols, cols);
    return DATAMUNGE_OK;
  }
  double* e = datamunge_alloc((size_t)rows * sizeof *e);
  if (!e)
    return DATAMUNGE_NO_MEMORY;
  if (off)
    memcpy(e, e_in, (size_t)off * sizeof *e);
  if (!extra)
    e[rows - 1] = 0.0;
  for (int64_t i = 0; i < rows; ++i) {
    d[i] /= scale;
    e[i] /= scale;
  }
  const HouseholderExecution exec   = {kernels(ops ? ops->householder : NULL), ops};
  const datamunge_status     status = svd_bidiagonal_solve(rows, extra, d, e, u, v, threads, &exec);
  datamunge_free(e);
  DATAMUNGE_TRY(status);
  for (int64_t i = 0; i < rows; ++i)
    d[i] *= scale;
  return DATAMUNGE_OK;
}

/** @brief Reverse the singular pairs without moving full-basis complement columns. */
static void svd_reverse_columns(double* q, int64_t rows, int64_t paired) {
  for (int64_t j = 0; j < paired / 2; ++j)
    for (int64_t i = 0; i < rows; ++i)
      swap_double(q + i + j * rows, q + i + (paired - 1 - j) * rows);
}

/** @brief Produce U and V by applying the bidiagonal reflectors and the tall QR basis. */
static datamunge_status svd_vectors(
    int64_t                               m,
    int64_t                               n,
    int64_t                               uc,
    const double*                         a,
    const double*                         r,
    double*                               d,
    const double*                         e,
    const double*                         tauq,
    const double*                         taup,
    const double*                         tauqr,
    int                                   threads,
    double*                               s,
    double*                               u,
    double*                               v,
    double*                               upper,
    double*                               right,
    double*                               left,
    const datamunge_nn_TridiagonalOpsF64* ops,
    const datamunge_nn_HouseholderOpsF64* exec) {
  const datamunge_nn_HouseholderOpsF64* kernels_in = ops ? ops->householder : NULL;
  DATAMUNGE_TRY(datamunge_nn_bidiagonal_vectors_f64(n, false, d, e, upper, right, threads, ops));
  DATAMUNGE_TRY(datamunge_nn_apply_householder_f64(
      false, n, n, n, r, 1, n, tauq, upper, n, false, kernels_in));
  if (n > 1)
    DATAMUNGE_TRY(datamunge_nn_apply_householder_f64(
        false, n - 1, n, n - 1, r + n, n, 1, taup, right + 1, n, false, kernels_in));
  if (m > n) {
    for (int64_t j = 0; j < n; ++j)
      memcpy(left + j * m, upper + j * n, (size_t)n * sizeof *upper);
    for (int64_t j = n; j < uc; ++j)
      left[j + j * m] = 1.0;
    DATAMUNGE_TRY(datamunge_nn_apply_householder_f64(
        false, m, uc, n, a, 1, m, tauqr, left, m, false, kernels_in));
  }
  for (int64_t t = 0; t < n; ++t)
    s[t] = d[n - 1 - t];
  svd_reverse_columns(left, m, n);
  svd_reverse_columns(right, n, n);
  DATAMUNGE_TRY(exec->transpose(left, m, u, uc, uc, m));
  return exec->transpose(right, n, v, n, n, n);
}

/** @brief Execute the SVD stages on a square or tall column-major working matrix. */
static datamunge_status svd_reduce(
    int64_t                               m,
    int64_t                               n,
    bool                                  full,
    int                                   threads,
    double*                               a,
    double*                               r,
    double*                               work,
    double*                               s,
    double*                               u,
    double*                               v,
    const datamunge_nn_TridiagonalOpsF64* ops,
    const datamunge_nn_HouseholderOpsF64* exec) {
  double*                               d          = work;
  double*                               e          = work + n;
  double*                               tauq       = work + 2 * n;
  double*                               taup       = work + 3 * n;
  double*                               tauqr      = m > n ? work + 4 * n : NULL;
  const datamunge_nn_HouseholderOpsF64* kernels_in = ops ? ops->householder : NULL;
  if (m > n) {
    DATAMUNGE_TRY(datamunge_nn_qr_factor_householder_f64(a, m, m, n, tauqr, kernels_in));
    for (int64_t j = 0; j < n; ++j)
      memcpy(r + j * n, a + j * m, (size_t)(j + 1) * sizeof *r);
  }
  DATAMUNGE_TRY(datamunge_nn_bidiagonalize_f64(r, n, n, n, d, e, tauq, taup, kernels_in));
  if (!u)
    return datamunge_nn_bidiagonal_values_f64(n, d, e, s);

  const int64_t    uc     = full ? m : n;
  double*          upper  = datamunge_alloc((size_t)(n * n) * sizeof *upper);
  double*          right  = datamunge_alloc((size_t)(n * n) * sizeof *right);
  double*          left   = m > n ? datamunge_calloc((size_t)(m * uc), sizeof *left) : upper;
  datamunge_status status = DATAMUNGE_NO_MEMORY;
  if (upper && right && left)
    status = svd_vectors(
        m, n, uc, a, r, d, e, tauq, taup, tauqr, threads, s, u, v, upper, right, left, ops, exec);
  if (m > n)
    datamunge_free(left);
  datamunge_free(right);
  datamunge_free(upper);
  return status;
}

datamunge_status datamunge_nn_svd_householder_f64(
    const double*                         a,
    double*                               values,
    double*                               left,
    double*                               right,
    int64_t                               rows,
    int64_t                               cols,
    bool                                  full,
    int                                   threads,
    const datamunge_nn_TridiagonalOpsF64* ops) {
  if (rows < 0 || cols < 0 || threads < 1 ||
      (rows && cols && (!a || !values || ((left == NULL) != (right == NULL)))))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "svd: invalid matrix or output storage");
  if (!rows || !cols)
    return DATAMUNGE_OK;
  const bool    wide = rows < cols;
  const int64_t m = wide ? cols : rows, n = wide ? rows : cols;
  if (!view_fits(m, n, n, 1) || (left && full && !view_fits(m, m, m, 1)))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "svd: matrix extent");

  const size_t     elems         = (size_t)(m * n);
  double*          packed        = datamunge_alloc(elems * sizeof *packed);
  double*          r             = m > n ? datamunge_calloc((size_t)(n * n), sizeof *r) : packed;
  const int64_t    scratch_count = m > n ? 5 : 4;
  double*          scratch       = datamunge_alloc((size_t)(scratch_count * n) * sizeof *scratch);
  datamunge_status status        = DATAMUNGE_NO_MEMORY;
  if (packed && r && scratch) {
    const datamunge_nn_HouseholderOpsF64 exec = kernels(ops ? ops->householder : NULL);
    if (wide) {
      /* Row-major A is already the column-major storage of the tall A^T. */
      memcpy(packed, a, elems * sizeof *packed);
      status = DATAMUNGE_OK;
    } else {
      status = exec.transpose(a, n, packed, m, m, n);
    }
    if (status == DATAMUNGE_OK)
      status = svd_reduce(
          m,
          n,
          full,
          threads,
          packed,
          r,
          scratch,
          values,
          wide ? right : left,
          wide ? left : right,
          ops,
          &exec);
  }
  datamunge_free(scratch);
  if (m > n)
    datamunge_free(r);
  datamunge_free(packed);
  return status;
}
