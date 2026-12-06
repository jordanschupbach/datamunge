/** @file rayleigh_quotient_iteration.c
 *  @brief Changing-shift producer over the canonical fixed-shift solver. */
#include <datamunge/algorithms/rayleigh_quotient_iteration.h>
#include <datamunge/base/alloc.h>
#include <float.h>
#include <math.h>

typedef datamunge_algorithms_IterativeMatrix     Matrix;
typedef datamunge_algorithms_RayleighOptions     Options;
typedef datamunge_algorithms_RayleighRun         Run;
typedef datamunge_algorithms_InverseIterationRun InverseRun;
typedef datamunge_algorithms_RayleighObserver    Observer;

#define GET datamunge_cvec_f64_get
#define V datamunge_cvec_f64_of

static datamunge_status matrix_scale(Matrix matrix, long double* out) {
  long double scale = 0;
  for (size_t i = 0; i < matrix.count; ++i) {
    const datamunge_cvec_f64 row = matrix.rows[i];
    if (row.size != matrix.count)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Rayleigh: nonsquare matrix");
    for (size_t j = 0; j < matrix.count; ++j) {
      const double x = GET(row, j);
      if (!isfinite(x))
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Rayleigh: nonfinite matrix");
      scale = fmaxl(scale, fabsl((long double)x));
    }
  }
  *out = scale;
  return DATAMUNGE_OK;
}

/** @brief Materialize the finite symmetric matrix used by every nested inverse solve. */
static datamunge_status
symmetrize(Matrix matrix, long double scale, double* out, datamunge_cvec_f64* rows) {
  const size_t n = matrix.count;
  for (size_t i = 0; i < n; ++i) {
    out[i * n + i] = GET(matrix.rows[i], i);
    for (size_t j = 0; j < i; ++j) {
      const long double a = GET(matrix.rows[i], j), b = GET(matrix.rows[j], i);
      if (fabsl(a - b) > 64 * DBL_EPSILON * scale)
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Rayleigh: nonsymmetric matrix");
      out[i * n + j] = out[j * n + i] = (double)(a / 2 + b / 2);
    }
    rows[i] = V(out + i * n, n);
  }
  return DATAMUNGE_OK;
}

static datamunge_status admit(size_t size, size_t cap, size_t* history) {
  if (size == SIZE_MAX || size + 1 > SIZE_MAX - *history ||
      (cap && (*history > cap || size + 1 > cap - *history)))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Rayleigh: history policy");
  *history += size + 1;
  return DATAMUNGE_OK;
}

static datamunge_status record(
    const InverseRun* current,
    size_t            iteration,
    double            shift,
    double            tolerance,
    Observer          observe,
    void*             user,
    Run*              run) {
  run->converged = current->diagnostics.relative_residual <= tolerance;
  if (!observe)
    return DATAMUNGE_OK;
  const datamunge_algorithms_RayleighStep step = {
      iteration, shift, V(current->vector, current->size), current->diagnostics, run->converged};
  return observe(user, &step);
}

static datamunge_status refine(
    Matrix             matrix,
    datamunge_cvec_f64 start,
    Options            options,
    Observer           observe,
    void*              user,
    InverseRun*        current,
    Run*               run) {
  const datamunge_algorithms_InverseIterationOptions diagnostic   = {0, 0, 0};
  const datamunge_algorithms_InverseIterationOptions single_solve = {1, 0, 0};
  DATAMUNGE_TRY(
      datamunge_algorithms_inverse_iteration(matrix, 0, diagnostic, start, NULL, NULL, current));
  run->matrix_vector_products = 1;
  size_t history              = 0;
  if (observe)
    DATAMUNGE_TRY(admit(matrix.count, options.max_trace_entries, &history));
  DATAMUNGE_TRY(record(current, 0, 0, options.tolerance, observe, user, run));
  while (!run->converged && run->solves < options.max_iterations) {
    if (observe)
      DATAMUNGE_TRY(admit(matrix.count, options.max_trace_entries, &history));
    if (run->matrix_vector_products > SIZE_MAX - 2)
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Rayleigh: work counter capacity");
    const double shift = current->diagnostics.value;
    InverseRun   next  = {0};
    DATAMUNGE_TRY(datamunge_algorithms_inverse_iteration(
        matrix, shift, single_solve, V(current->vector, current->size), NULL, NULL, &next));
    datamunge_algorithms_InverseIterationRun_free(current);
    *current = next;
    ++run->solves;
    ++run->factorizations;
    run->matrix_vector_products += 2;
    DATAMUNGE_TRY(record(current, run->solves, shift, options.tolerance, observe, user, run));
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_rayleigh_iteration(
    Matrix             matrix,
    datamunge_cvec_f64 start,
    Options            options,
    Observer           observe,
    void*              user,
    Run*               out) {
  const size_t n = matrix.count;
  if (!n || start.size != n || !isfinite(options.tolerance) || options.tolerance < 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Rayleigh: shape/start/tolerance");
  if (options.max_order && n > options.max_order)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Rayleigh: order policy");
  long double scale = 0;
  DATAMUNGE_TRY(matrix_scale(matrix, &scale));
  if (n > (size_t)PTRDIFF_MAX / sizeof(double) / n ||
      n > (size_t)PTRDIFF_MAX / sizeof(datamunge_cvec_f64))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Rayleigh: matrix size");
  double*             symmetric = datamunge_alloc(n * n * sizeof *symmetric);
  datamunge_cvec_f64* rows      = datamunge_alloc(n * sizeof *rows);
  InverseRun          current   = {0};
  Run                 run       = {0};
  datamunge_status    status    = DATAMUNGE_NO_MEMORY;
  if (symmetric && rows) {
    status = symmetrize(matrix, scale, symmetric, rows);
    if (status == DATAMUNGE_OK)
      status = refine((Matrix){rows, n}, start, options, observe, user, &current, &run);
  }
  datamunge_free(rows);
  datamunge_free(symmetric);
  if (status == DATAMUNGE_OK) {
    run.vector      = current.vector;
    run.size        = current.size;
    run.diagnostics = current.diagnostics;
    *out            = run;
  } else {
    datamunge_algorithms_InverseIterationRun_free(&current);
  }
  return status;
}

void datamunge_algorithms_RayleighRun_free(Run* out) {
  if (out) {
    datamunge_free(out->vector);
    *out = (Run){0};
  }
}

datamunge_cmat_f64 datamunge_algorithms_rayleigh_example_matrix(void) {
  static const double values[] = {
      2.5555777899999996,
      -1.7776222099999999,
      0.44422221000000023,
      -1.7776222099999999,
      3.8891777899999997,
      -2.22257779,
      0.44422221000000023,
      -2.22257779,
      4.555977789999999};
  return datamunge_cmat_f64_of(values, 3, 3);
}
