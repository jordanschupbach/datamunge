/** @file arnoldi_iteration.c
 *  @brief Arnoldi iteration, Ritz reconstruction and numerical diagnostics. */
#include <datamunge/algorithms/arnoldi_iteration.h>
#include <datamunge/base/alloc.h>
#include <datamunge/nn/linalg.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

typedef datamunge_algorithms_ArnoldiResult Result;
typedef datamunge_algorithms_ArnoldiView   View;
typedef datamunge_algorithms_ArnoldiMatVec MatVec;
typedef datamunge_algorithms_RitzPair      RitzPair;
typedef datamunge_algorithms_RitzPairs     RitzPairs;
typedef datamunge_algorithms_RitzComplex   Complex;

/** @brief Dot product in original coordinate order, with length from the first vector. */
static double dot(datamunge_cvec_f64 a, datamunge_cvec_f64 b) {
  double sum = 0;
  for (size_t i = 0; i < a.size; ++i)
    sum += datamunge_cvec_f64_get(a, i) * datamunge_cvec_f64_get(b, i);
  return sum;
}

/** @brief Sum-of-squares Euclidean norm used by the original Arnoldi loop. */
static double norm(datamunge_cvec_f64 v) {
  return sqrt(dot(v, v));
}

/** @brief View one contiguous basis vector. */
static datamunge_cvec_f64 basis_at(const Result* result, size_t i) {
  return datamunge_cvec_f64_of(result->basis + i * result->dimension, result->dimension);
}

void datamunge_algorithms_ArnoldiResult_free(Result* result) {
  if (result) {
    datamunge_free(result->basis);
    datamunge_free(result->h);
    *result = (Result){0};
  }
}

/** @brief Append one producing basis vector, growing storage only as steps succeed. */
static datamunge_status append(Result* result, size_t* capacity, const double* work) {
  const size_t n = result->dimension;
  if (result->basis_size == *capacity) {
    const size_t limit = (size_t)PTRDIFF_MAX / sizeof(double) / n;
    if (*capacity == limit)
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "arnoldi_iteration: basis extent");
    const size_t cap   = *capacity > limit / 2 ? limit : 2 * *capacity;
    double*      basis = datamunge_realloc(result->basis, cap * n * sizeof *basis);
    if (!basis)
      return DATAMUNGE_NO_MEMORY;
    result->basis = basis;
    *capacity     = cap;
  }
  memcpy(result->basis + result->basis_size++ * n, work, n * sizeof *work);
  return DATAMUNGE_OK;
}

/** @brief Obtain one product, remove earlier basis components, and normalize unless it breaks down.
 */
static datamunge_status
iterate(MatVec matvec, void* context, Result* result, bool reorthogonalize, double* work) {
  const size_t             n = result->dimension, m = result->h_cols;
  const datamunge_cvec_f64 w        = datamunge_cvec_f64_of(work, n);
  size_t                   capacity = 1;
  for (size_t j = 0; j < m; ++j) {
    size_t written = 0;
    DATAMUNGE_TRY(matvec(context, basis_at(result, j).data, n, work, &written));
    if (written != n)
      return datamunge_error(
          DATAMUNGE_INVALID_ARGUMENT, "arnoldi_iteration: matvec returned the wrong length");
    const double scale = norm(w);
    for (int pass = 0; pass < (reorthogonalize ? 2 : 1); ++pass)
      for (size_t i = 0; i <= j; ++i) {
        const datamunge_cvec_f64 v = basis_at(result, i);
        const double             h = dot(v, w);
        result->h[i * m + j] += h;
        for (size_t k = 0; k < n; ++k)
          work[k] -= h * v.data[k];
      }
    const double hn = norm(w);
    if (hn <= 1e-12 * (scale < 1e-300 ? 1e-300 : scale)) {
      result->h_rows = j + 2;
      break;
    }
    result->h[(j + 1) * m + j] = hn;
    for (size_t k = 0; k < n; ++k)
      work[k] /= hn;
    DATAMUNGE_TRY(append(result, &capacity, work));
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_arnoldi_iteration(
    MatVec             matvec,
    void*              context,
    datamunge_cvec_f64 start,
    int                steps,
    bool               reorthogonalize,
    Result*            out) {
  if (steps <= 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "arnoldi_iteration: m must be positive");
  if (start.size && !start.data)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "arnoldi_iteration: missing start values");
  const double b0 = norm(start);
  if (b0 < 1e-300) {
    *out = (Result){0};
    return DATAMUNGE_OK;
  }
  if (!matvec)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "arnoldi_iteration: missing matrix-vector product");
  const size_t m = (size_t)steps, n = start.size;
  const size_t limit = (size_t)PTRDIFF_MAX / sizeof(double);
  if (n > limit || m > limit / (m + 1))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "arnoldi_iteration: result extent");
  Result result = {
      .basis      = datamunge_alloc(n * sizeof(double)),
      .h          = datamunge_calloc((m + 1) * m, sizeof(double)),
      .basis_size = 1,
      .dimension  = n,
      .h_rows     = m + 1,
      .h_cols     = m};
  double*          work   = datamunge_alloc(n * sizeof *work);
  datamunge_status status = DATAMUNGE_NO_MEMORY;
  if (result.basis && result.h && work) {
    for (size_t k = 0; k < n; ++k)
      result.basis[k] = datamunge_cvec_f64_get(start, k) / b0;
    status = iterate(matvec, context, &result, reorthogonalize, work);
  }
  datamunge_free(work);
  if (status == DATAMUNGE_OK)
    *out = result;
  else
    datamunge_algorithms_ArnoldiResult_free(&result);
  return status;
}

/** @brief Dense matrix-vector product using exactly the supplied coefficients in each row. */
static datamunge_status
dense(void* context, const double* x, size_t n, double* y, size_t* written) {
  const datamunge_cvec_f64* rows = *(const datamunge_cvec_f64* const*)context;
  for (size_t i = 0; i < n; ++i) {
    if (!rows || rows[i].size > n || (rows[i].size && !rows[i].data))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "arnoldi_iteration: invalid matrix row");
    y[i] = dot(rows[i], datamunge_cvec_f64_of(x, n));
  }
  *written = n;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_arnoldi_dense(
    const datamunge_cvec_f64* matrix,
    size_t                    rows,
    datamunge_cvec_f64        start,
    int                       steps,
    Result*                   out) {
  if (rows != start.size)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "arnoldi_iteration: b must have one entry per row of A");
  return datamunge_algorithms_arnoldi_iteration(dense, &matrix, start, steps, false, out);
}

datamunge_status datamunge_algorithms_arnoldi_orthogonality_loss(View run, double* out) {
  double worst = 0;
  for (size_t i = 0; i < run.basis_size; ++i)
    for (size_t j = i; j < run.basis_size; ++j) {
      if (run.basis[i].size > run.basis[j].size)
        return datamunge_error(
            DATAMUNGE_INVALID_ARGUMENT, "arnoldi_orthogonality_loss: incompatible basis rows");
      const double loss = fabs(dot(run.basis[i], run.basis[j]) - (i == j ? 1 : 0));
      if (worst < loss)
        worst = loss;
    }
  *out = worst;
  return DATAMUNGE_OK;
}

/** @brief Measure the defect of each column using that column's actual callback output length. */
static datamunge_status
relation(MatVec matvec, void* context, View run, size_t cols, double* scratch, double* out) {
  double worst = 0;
  for (size_t j = 0; j < cols; ++j) {
    const datamunge_cvec_f64 v = run.basis[j];
    for (size_t k = 0; k < v.size; ++k)
      scratch[k] = datamunge_cvec_f64_get(v, k);
    size_t written = 0;
    DATAMUNGE_TRY(matvec(context, scratch, v.size, scratch + v.size, &written));
    if (written > v.size)
      return datamunge_error(
          DATAMUNGE_INVALID_ARGUMENT,
          "arnoldi_relation_residual: matvec returned the wrong length");
    double* w = scratch + v.size;
    for (size_t i = 0; i < run.basis_size && i <= j + 1 && i < run.h_rows; ++i) {
      if (run.h[i].size <= j || run.basis[i].size < written)
        return datamunge_error(
            DATAMUNGE_INVALID_ARGUMENT, "arnoldi_relation_residual: incompatible basis or H rows");
      const double h = datamunge_cvec_f64_get(run.h[i], j);
      for (size_t k = 0; k < written; ++k)
        w[k] -= h * datamunge_cvec_f64_get(run.basis[i], k);
    }
    const double value = norm(datamunge_cvec_f64_of(w, written));
    if (worst < value)
      worst = value;
  }
  *out = worst;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_arnoldi_relation_residual(
    MatVec  matvec,
    void*   context,
    View    run,
    double* out) {
  const size_t cols = !run.h_rows                      ? 0
                      : run.h[0].size < run.basis_size ? run.h[0].size
                                                       : run.basis_size;
  if (!cols) {
    *out = 0;
    return DATAMUNGE_OK;
  }
  if (!matvec)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "arnoldi_relation_residual: missing matrix-vector product");
  size_t width = 0;
  for (size_t i = 0; i < cols; ++i)
    if (width < run.basis[i].size)
      width = run.basis[i].size;
  if (width > (size_t)PTRDIFF_MAX / (2 * sizeof(double)))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "arnoldi_relation_residual: scratch extent");
  double* scratch = datamunge_alloc((width ? 2 * width : 1) * sizeof *scratch);
  if (!scratch)
    return DATAMUNGE_NO_MEMORY;
  const datamunge_status status = relation(matvec, context, run, cols, scratch, out);
  datamunge_free(scratch);
  return status;
}

void datamunge_algorithms_RitzPairs_free(RitzPairs* pairs) {
  if (pairs) {
    datamunge_free(pairs->pairs);
    datamunge_free(pairs->vectors);
    *pairs = (RitzPairs){0};
  }
}

/** @brief Sort eigenpairs by decreasing modulus while retaining source order on ties. */
typedef struct Order {
  size_t index;
  double modulus;
} Order;

static int compare_ritz(const void* lhs, const void* rhs) {
  const Order* a = lhs;
  const Order* b = rhs;
  if (isnan(a->modulus) != isnan(b->modulus))
    return isnan(a->modulus) ? 1 : -1;
  if (a->modulus > b->modulus)
    return -1;
  if (a->modulus < b->modulus)
    return 1;
  return (a->index > b->index) - (a->index < b->index);
}

/** @brief Real-valued scaling and accumulation of the normalized projection eigenvector. */
static void project(Complex* x, size_t dim, View run, size_t m, const Complex* y) {
  for (size_t i = 0; i < m; ++i)
    for (size_t k = 0; k < dim; ++k) {
      const double v = datamunge_cvec_f64_get(run.basis[i], k);
      x[k].real += v * y[i].real;
      x[k].imag += v * y[i].imag;
    }
}

/** @brief Form sorted Ritz pairs and the terminal-component residual estimate. */
static void pairs(
    View          run,
    RitzPairs*    ritz,
    const Order*  order,
    const double* er,
    const double* ei,
    const double* vr,
    const double* vi,
    Complex*      y) {
  const size_t m    = ritz->count;
  const double beta = fabs(datamunge_cvec_f64_get(run.h[m], m - 1));
  for (size_t k = 0; k < m; ++k) {
    const size_t c     = order[k].index;
    double       norm2 = 0;
    for (size_t i = 0; i < m; ++i) {
      const Complex z = {vr[i * m + c], vi[i * m + c]};
      y[i]            = z;
      norm2 += z.real * z.real + z.imag * z.imag;
    }
    const double length = sqrt(norm2);
    for (size_t i = 0; i < m; ++i) {
      y[i].real /= length;
      y[i].imag /= length;
    }
    Complex* x = NULL;
    if (ritz->vectors) {
      x = ritz->vectors + k * ritz->dimension;
      project(x, ritz->dimension, run, m, y);
    }
    ritz->pairs[k] = (RitzPair){{er[c], ei[c]}, x, beta * hypot(y[m - 1].real, y[m - 1].imag)};
  }
}

/** @brief Extract the small square projection and dispatch to the requested eigensolver. */
static datamunge_status extract(
    View                           run,
    RitzPairs*                     ritz,
    datamunge_algorithms_RitzEigen eigen,
    void*                          context,
    double*                        work,
    Order*                         order,
    Complex*                       y) {
  const size_t m = ritz->count, square = m * m;
  double*      h  = work;
  double*      vr = h + square;
  double*      vi = vr + square;
  double*      er = vi + square;
  double*      ei = er + m;
  for (size_t i = 0; i < m; ++i)
    for (size_t j = 0; j < m; ++j)
      h[i * m + j] = datamunge_cvec_f64_get(run.h[i], j);
  DATAMUNGE_TRY(
      eigen ? eigen(context, h, m, er, ei, vr, vi) : datamunge_nn_eig_f64(h, m, er, ei, vr, vi));
  for (size_t i = 0; i < m; ++i)
    order[i] = (Order){i, hypot(er[i], ei[i])};
  qsort(order, m, sizeof *order, compare_ritz);
  pairs(run, ritz, order, er, ei, vr, vi, y);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_ritz_pairs(
    View                           run,
    bool                           vectors,
    datamunge_algorithms_RitzEigen eigen,
    void*                          context,
    RitzPairs*                     out) {
  if (!run.h_rows || !run.h[0].size)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ritz_pairs: empty Arnoldi result");
  const size_t m = run.h_rows - 1 < run.h[0].size ? run.h_rows - 1 : run.h[0].size;
  if (!m)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "ritz_pairs: need at least one Arnoldi step");
  for (size_t i = 0; i <= m; ++i)
    if (run.h[i].size < m)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ritz_pairs: incompatible H rows");
  size_t dim = 0;
  if (vectors) {
    if (run.basis_size < m)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ritz_pairs: too few basis vectors");
    dim = run.basis[0].size;
    for (size_t i = 0; i < m; ++i)
      if (run.basis[i].size < dim)
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ritz_pairs: incompatible basis rows");
  }
  const size_t limit = (size_t)PTRDIFF_MAX / sizeof(double);
  if (m > limit / 2 || m > (limit - 2 * m) / 3 / m ||
      dim > (size_t)PTRDIFF_MAX / sizeof(Complex) / m)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "ritz_pairs: output extent");
  RitzPairs ritz = {
      .pairs     = datamunge_calloc(m, sizeof(RitzPair)),
      .vectors   = dim ? datamunge_calloc(m * dim, sizeof(Complex)) : NULL,
      .count     = m,
      .dimension = dim};
  double*                work   = datamunge_alloc((3 * m * m + 2 * m) * sizeof *work);
  Order*                 order  = datamunge_calloc(m, sizeof *order);
  Complex*               y      = datamunge_calloc(m, sizeof *y);
  const datamunge_status status = ritz.pairs && (!dim || ritz.vectors) && work && order && y
                                      ? extract(run, &ritz, eigen, context, work, order, y)
                                      : DATAMUNGE_NO_MEMORY;
  datamunge_free(y);
  datamunge_free(order);
  datamunge_free(work);
  if (status == DATAMUNGE_OK)
    *out = ritz;
  else
    datamunge_algorithms_RitzPairs_free(&ritz);
  return status;
}
