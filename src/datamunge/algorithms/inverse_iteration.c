/** @file inverse_iteration.c
 *  @brief Fixed-shift widened LU and normalized inverse iterates. */
#include <datamunge/algorithms/inverse_iteration.h>
#include <datamunge/base/alloc.h>
#include <float.h>
#include <math.h>

typedef datamunge_algorithms_IterativeMatrix         Matrix;
typedef datamunge_algorithms_InverseDiagnostics      Diagnostics;
typedef datamunge_algorithms_InverseIterationOptions Options;
typedef datamunge_algorithms_InverseIterationRun     Run;

#define GET datamunge_cvec_f64_get
#define V datamunge_cvec_f64_of

static datamunge_status arithmetic_error(void) {
  return datamunge_error(DATAMUNGE_OVERFLOW, "inverse iteration arithmetic");
}

static datamunge_status narrow(long double value, double* out) {
  if (!isfinite(value))
    return arithmetic_error();
  if (fabsl(value) > DBL_MAX)
    return datamunge_error(DATAMUNGE_OVERFLOW, "inverse iteration diagnostic range");
  *out = (double)value;
  return DATAMUNGE_OK;
}

/** @brief Count dense storage before multiplying or accessing it. */
static datamunge_status dense_size(size_t n, size_t unit, size_t* bytes) {
  if (n && n > (size_t)PTRDIFF_MAX / unit / n)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "inverse iteration matrix size");
  *bytes = n * n * unit;
  return DATAMUNGE_OK;
}

static datamunge_status normalize(const long double* wide, size_t n, double* x) {
  long double norm = 0;
  for (size_t i = 0; i < n; ++i) {
    if (!isfinite(wide[i]))
      return arithmetic_error();
    norm = hypotl(norm, wide[i]);
    if (!isfinite(norm))
      return arithmetic_error();
  }
  if (norm == 0)
    return datamunge_error(DATAMUNGE_DOMAIN_ERROR, "inverse iteration zero direction");
  for (size_t i = 0; i < n; ++i)
    DATAMUNGE_TRY(narrow(wide[i] / norm, &x[i]));
  return DATAMUNGE_OK;
}

static datamunge_status
diagnose(Matrix a, const double* x, long double anorm, long double* ax, Diagnostics* result) {
  long double dot = 0, xx = 0;
  for (size_t i = 0; i < a.count; ++i) {
    ax[i] = 0;
    for (size_t j = 0; j < a.count; ++j) {
      ax[i] += (long double)GET(a.rows[i], j) * x[j];
      if (!isfinite(ax[i]))
        return arithmetic_error();
    }
    dot += (long double)x[i] * ax[i];
    if (!isfinite(dot))
      return arithmetic_error();
    xx += (long double)x[i] * x[i];
  }
  DATAMUNGE_TRY(narrow(dot / xx, &result->value));
  long double residual = 0;
  for (size_t i = 0; i < a.count; ++i) {
    residual = hypotl(residual, ax[i] - (long double)result->value * x[i]);
    if (!isfinite(residual))
      return arithmetic_error();
  }
  const long double denominator = (anorm + fabsl((long double)result->value)) * sqrtl(xx);
  if (!isfinite(denominator))
    return arithmetic_error();
  DATAMUNGE_TRY(narrow(residual, &result->residual));
  return narrow(denominator == 0 ? 0 : residual / denominator, &result->relative_residual);
}

/** @brief Pack one shifted LU and save chronological row swaps. */
static datamunge_status factor(Matrix a, double shift, long double* lu, size_t* pivots) {
  const size_t n = a.count;
  for (size_t i = 0; i < n; ++i) {
    for (size_t j = 0; j < n; ++j)
      lu[i * n + j] = GET(a.rows[i], j);
    lu[i * n + i] -= shift;
    if (!isfinite(lu[i * n + i]))
      return arithmetic_error();
  }
  for (size_t k = 0; k < n; ++k) {
    size_t pivot = k;
    for (size_t i = k + 1; i < n; ++i)
      if (fabsl(lu[i * n + k]) > fabsl(lu[pivot * n + k]))
        pivot = i;
    if (lu[pivot * n + k] == 0)
      return datamunge_error(DATAMUNGE_DOMAIN_ERROR, "inverse iteration singular shift");
    pivots[k] = pivot;
    if (pivot != k)
      for (size_t j = 0; j < n; ++j) {
        const long double value = lu[k * n + j];
        lu[k * n + j]           = lu[pivot * n + j];
        lu[pivot * n + j]       = value;
      }
    for (size_t i = k + 1; i < n; ++i) {
      lu[i * n + k] /= lu[k * n + k];
      if (!isfinite(lu[i * n + k]))
        return arithmetic_error();
      for (size_t j = k + 1; j < n; ++j) {
        lu[i * n + j] -= lu[i * n + k] * lu[k * n + j];
        if (!isfinite(lu[i * n + j]))
          return arithmetic_error();
      }
    }
  }
  return DATAMUNGE_OK;
}

static datamunge_status
solve(const long double* lu, const size_t* pivots, const double* x, size_t n, long double* y) {
  for (size_t i = 0; i < n; ++i)
    y[i] = x[i];
  for (size_t k = 0; k < n; ++k) {
    const long double value = y[k];
    y[k]                    = y[pivots[k]];
    y[pivots[k]]            = value;
  }
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < i; ++j) {
      y[i] -= lu[i * n + j] * y[j];
      if (!isfinite(y[i]))
        return arithmetic_error();
    }
  for (size_t i = n; i-- > 0;) {
    for (size_t j = i + 1; j < n; ++j) {
      y[i] -= lu[i * n + j] * y[j];
      if (!isfinite(y[i]))
        return arithmetic_error();
    }
    y[i] /= lu[i * n + i];
    if (!isfinite(y[i]))
      return arithmetic_error();
  }
  return DATAMUNGE_OK;
}

static datamunge_status validate(
    Matrix             a,
    double             shift,
    Options            options,
    datamunge_cvec_f64 start,
    bool               capture,
    long double*       norm) {
  const size_t n = a.count;
  if (options.max_order && n > options.max_order)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "inverse iteration order cap");
  if (!n || !isfinite(shift) || (start.size && start.size != n))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "inverse iteration matrix/shift/start");
  if (capture) {
    if (options.iterations == SIZE_MAX || options.iterations + 1 > SIZE_MAX / n)
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "inverse iteration history size");
    if (options.max_history_values && (options.iterations + 1) * n > options.max_history_values)
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "inverse iteration complete history cap");
  }
  *norm = 0;
  for (size_t i = 0; i < n; ++i) {
    const datamunge_cvec_f64 row = a.rows[i];
    if (row.size != n)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "inverse iteration square matrix");
    for (size_t j = 0; j < n; ++j) {
      const double value = GET(row, j);
      if (!isfinite(value))
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "inverse iteration finite matrix");
      *norm = hypotl(*norm, (long double)value);
      if (!isfinite(*norm))
        return arithmetic_error();
    }
  }
  for (size_t i = 0; i < start.size; ++i)
    if (!isfinite(GET(start, i)))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "inverse iteration finite start");
  return DATAMUNGE_OK;
}

/** @brief Normalize a working direction, update diagnostics, and expose the actual state. */
static datamunge_status record(
    Matrix                                        a,
    long double                                   norm,
    long double*                                  scratch,
    Run*                                          run,
    datamunge_algorithms_InverseIterationObserver observe,
    void*                                         user) {
  DATAMUNGE_TRY(normalize(scratch, run->size, run->vector));
  DATAMUNGE_TRY(diagnose(a, run->vector, norm, scratch, &run->diagnostics));
  return observe ? observe(user, run->solves, V(run->vector, run->size), run->diagnostics)
                 : DATAMUNGE_OK;
}

static datamunge_status iterate(
    Matrix                                        a,
    double                                        shift,
    size_t                                        solves,
    long double                                   norm,
    long double*                                  scratch,
    Run*                                          run,
    datamunge_algorithms_InverseIterationObserver observe,
    void*                                         user) {
  DATAMUNGE_TRY(record(a, norm, scratch, run, observe, user));
  if (!solves)
    return DATAMUNGE_OK;
  size_t bytes = 0;
  DATAMUNGE_TRY(dense_size(run->size, sizeof(long double), &bytes));
  long double*     lu     = datamunge_alloc(bytes);
  size_t*          pivots = datamunge_alloc(run->size * sizeof *pivots);
  datamunge_status status = DATAMUNGE_NO_MEMORY;
  if (lu && pivots) {
    status              = factor(a, shift, lu, pivots);
    run->factorizations = 1;
    while (status == DATAMUNGE_OK && run->solves < solves) {
      status = solve(lu, pivots, run->vector, run->size, scratch);
      if (status == DATAMUNGE_OK) {
        ++run->solves;
        status = record(a, norm, scratch, run, observe, user);
      }
    }
  }
  datamunge_free(pivots);
  datamunge_free(lu);
  return status;
}

datamunge_status datamunge_algorithms_inverse_iteration(
    Matrix                                        a,
    double                                        shift,
    Options                                       options,
    datamunge_cvec_f64                            start,
    datamunge_algorithms_InverseIterationObserver observe,
    void*                                         user,
    Run*                                          out) {
  long double norm = 0;
  DATAMUNGE_TRY(validate(a, shift, options, start, observe != NULL, &norm));
  const size_t n = a.count;
  if (n > (size_t)PTRDIFF_MAX / sizeof(long double) || n > (size_t)PTRDIFF_MAX / sizeof(double) ||
      n > (size_t)PTRDIFF_MAX / sizeof(size_t))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "inverse iteration vector size");
  Run              run     = {.vector = datamunge_alloc(n * sizeof(double)), .size = n};
  long double*     scratch = datamunge_alloc(n * sizeof *scratch);
  datamunge_status status  = DATAMUNGE_NO_MEMORY;
  if (run.vector && scratch) {
    for (size_t i = 0; i < n; ++i)
      scratch[i] = start.size ? (long double)GET(start, i) : 1;
    status = iterate(a, shift, options.iterations, norm, scratch, &run, observe, user);
  }
  datamunge_free(scratch);
  if (status == DATAMUNGE_OK)
    *out = run;
  else
    datamunge_algorithms_InverseIterationRun_free(&run);
  return status;
}

void datamunge_algorithms_InverseIterationRun_free(Run* out) {
  if (out) {
    datamunge_free(out->vector);
    *out = (Run){0};
  }
}

datamunge_status
datamunge_algorithms_eig_solve(Matrix matrix, datamunge_cvec_f64 rhs, double* out) {
  const size_t n = rhs.size;
  if (!n)
    return DATAMUNGE_OK;
  if (matrix.count < n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "eigen solve matrix shape");
  for (size_t i = 0; i < n; ++i)
    if (matrix.rows[i].size < n)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "eigen solve matrix shape");
  size_t bytes = 0;
  DATAMUNGE_TRY(dense_size(n, sizeof(double), &bytes));
  double* values = datamunge_alloc(bytes);
  if (!values)
    return DATAMUNGE_NO_MEMORY;
  for (size_t i = 0; i < n; ++i) {
    for (size_t j = 0; j < n; ++j)
      values[i * n + j] = GET(matrix.rows[i], j);
    out[i] = GET(rhs, i);
  }
  for (size_t col = 0; col < n; ++col) {
    size_t pivot = col;
    for (size_t row = col + 1; row < n; ++row)
      if (fabs(values[row * n + col]) > fabs(values[pivot * n + col]))
        pivot = row;
    if (pivot != col) {
      for (size_t j = 0; j < n; ++j) {
        const double tmp      = values[col * n + j];
        values[col * n + j]   = values[pivot * n + j];
        values[pivot * n + j] = tmp;
      }
      const double tmp = out[col];
      out[col]         = out[pivot];
      out[pivot]       = tmp;
    }
    const double diagonal = values[col * n + col];
    const double divisor  = fabs(diagonal) < 1e-300 ? 1e-300 : diagonal;
    for (size_t row = 0; row < n; ++row) {
      if (row == col)
        continue;
      const double weight = values[row * n + col] / divisor;
      for (size_t j = col; j < n; ++j)
        values[row * n + j] -= weight * values[col * n + j];
      out[row] -= weight * out[col];
    }
  }
  for (size_t i = 0; i < n; ++i)
    out[i] = values[i * n + i] != 0 ? out[i] / values[i * n + i] : 0.0;
  datamunge_free(values);
  return DATAMUNGE_OK;
}

datamunge_status
datamunge_algorithms_eig_matvec(Matrix matrix, datamunge_cvec_f64 vector, double* out) {
  const size_t n = matrix.count;
  if (vector.size < n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "eigen matrix-vector shape");
  for (size_t i = 0; i < n; ++i)
    if (matrix.rows[i].size < n)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "eigen matrix-vector shape");
  for (size_t i = 0; i < n; ++i) {
    out[i] = 0;
    for (size_t j = 0; j < n; ++j)
      out[i] += GET(matrix.rows[i], j) * GET(vector, j);
  }
  return DATAMUNGE_OK;
}

double datamunge_algorithms_eig_normalize(datamunge_vec_f64 vector) {
  const datamunge_cvec_f64 input = datamunge_vec_f64_const(vector);
  double                   norm  = 0;
  for (size_t i = 0; i < input.size; ++i) {
    const double value = GET(input, i);
    norm += value * value;
  }
  norm = sqrt(norm);
  if (norm > 1e-300)
    for (size_t i = 0; i < input.size; ++i)
      *datamunge_vec_f64_at(vector, i) = GET(input, i) / norm;
  return norm;
}
