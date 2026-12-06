/** @file conjugate_gradient.c
 *  @brief Shared checked arithmetic, conjugate gradient, and forward Gauss–Seidel. */
#include <datamunge/algorithms/gauss_seidel.h>
#include <datamunge/base/alloc.h>
#include <float.h>
#include <math.h>
#include <string.h>

#define V datamunge_cvec_f64_of
#define GET datamunge_cvec_f64_get

/** @brief Check that a widened intermediate rounds to a finite double. */
static datamunge_status narrow(long double value, double* out) {
  if (!isfinite(value) || fabsl(value) > DBL_MAX)
    return datamunge_error(
        DATAMUNGE_OVERFLOW, "linear iteration: computed value cannot fit double");
  *out = (double)value;
  return DATAMUNGE_OK;
}

/** @brief Check all vector entries before their use in a solve. */
static datamunge_status finite_vector(datamunge_cvec_f64 x) {
  for (size_t i = 0; i < x.size; ++i)
    if (!isfinite(GET(x, i)))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "linear iteration: nonfinite vector");
  return DATAMUNGE_OK;
}

/** @brief Validate the RHS and then the absolute stopping controls. */
static datamunge_status controls(datamunge_cvec_f64 b, int iterations, double tolerance) {
  DATAMUNGE_TRY(finite_vector(b));
  if (iterations < 0 || !isfinite(tolerance) || tolerance < 0)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "linear iteration: invalid budget/tolerance");
  return DATAMUNGE_OK;
}

/** @brief Validate row shapes and finiteness before the requested structural check. */
static datamunge_status
matrix_input(datamunge_algorithms_IterativeMatrix a, size_t n, bool symmetric) {
  if (a.count != n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "linear iteration: matrix/RHS dimension");
  for (size_t i = 0; i < n; ++i) {
    if (a.rows[i].size != n)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "linear iteration: nonsquare matrix");
    DATAMUNGE_TRY(finite_vector(a.rows[i]));
  }
  for (size_t i = 0; i < n; ++i) {
    if (!symmetric && GET(a.rows[i], i) == 0)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Gauss-Seidel: zero diagonal");
    if (symmetric)
      for (size_t j = 0; j < i; ++j)
        if (GET(a.rows[i], j) != GET(a.rows[j], i))
          return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "CG: matrix is not exactly symmetric");
  }
  return DATAMUNGE_OK;
}

/** @brief Ordered widened inner product. */
static datamunge_status inner(datamunge_cvec_f64 a, const double* b, long double* out) {
  long double sum = 0;
  for (size_t i = 0; i < a.size; ++i)
    sum += (long double)GET(a, i) * b[i];
  if (!isfinite(sum))
    return datamunge_error(DATAMUNGE_OVERFLOW, "CG: working inner product overflow");
  *out = sum;
  return DATAMUNGE_OK;
}

/** @brief Scale-safe widened Euclidean norm using one hypot per entry. */
static datamunge_status norm(datamunge_cvec_f64 x, long double* out) {
  long double sum = 0;
  for (size_t i = 0; i < x.size; ++i)
    sum = hypotl(sum, (long double)GET(x, i));
  if (!isfinite(sum))
    return datamunge_error(DATAMUNGE_OVERFLOW, "linear iteration: working norm overflow");
  *out = sum;
  return DATAMUNGE_OK;
}

/** @brief Recompute the true residual norm from the rounded product. */
static datamunge_status true_norm(const double* ax, datamunge_cvec_f64 b, long double* out) {
  long double sum = 0;
  for (size_t i = 0; i < b.size; ++i)
    sum = hypotl(sum, (long double)GET(b, i) - ax[i]);
  if (!isfinite(sum))
    return datamunge_error(DATAMUNGE_OVERFLOW, "linear iteration: true norm overflow");
  *out = sum;
  return DATAMUNGE_OK;
}

/** @brief Calculate a dense matvec with ordered widened row sums. */
static datamunge_status dense(void* data, const double* x, size_t n, double* y, size_t* size) {
  const datamunge_algorithms_IterativeMatrix* a = data;
  for (size_t i = 0; i < n; ++i) {
    long double row = 0;
    DATAMUNGE_TRY(inner(a->rows[i], x, &row));
    DATAMUNGE_TRY(narrow(row, &y[i]));
  }
  *size = n;
  return DATAMUNGE_OK;
}

/** @brief Check combined scratch geometry. */
static datamunge_status space(size_t n, size_t columns, double** out) {
  if (n > (size_t)PTRDIFF_MAX / sizeof(double) / columns)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "linear iteration: vector capacity");
  *out = datamunge_calloc(n ? n : 1, columns * sizeof(double));
  return *out ? DATAMUNGE_OK : DATAMUNGE_NO_MEMORY;
}

/** @brief Borrowed data for the CG operator and observer. */
typedef struct {
  datamunge_algorithms_LinearOperator            apply;
  void*                                          operator_data;
  datamunge_algorithms_ConjugateGradientObserver observe;
  void*                                          userdata;
} CGCallbacks;

/** @brief Count and validate one operator result before consuming it. */
static datamunge_status
product(CGCallbacks callbacks, const double* x, size_t n, double* y, size_t* calls) {
  if (*calls == SIZE_MAX)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "CG: product counter overflow");
  ++*calls;
  size_t count = 0;
  DATAMUNGE_TRY(callbacks.apply(callbacks.operator_data, x, n, y, &count));
  if (count != n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "CG: wrong operator result size");
  return finite_vector(V(y, n));
}

/** @brief Run the checked recurrence, optionally emitting actual snapshots. */
static datamunge_status cg_steps(
    datamunge_cvec_f64                            b,
    datamunge_algorithms_ConjugateGradientOptions options,
    CGCallbacks                                   callbacks,
    double*                                       scratch,
    datamunge_algorithms_ConjugateGradientRun*    run) {
  const size_t                            n      = b.size;
  double*                                 r      = scratch;
  double*                                 p      = r + n;
  double*                                 ap     = p + n;
  double*                                 ax     = ap + n;
  datamunge_algorithms_IterativeSolution* result = &run->solution;
  for (size_t i = 0; i < n; ++i)
    r[i] = p[i] = GET(b, i);
  long double rs = 0;
  DATAMUNGE_TRY(inner(V(r, n), r, &rs));
  if (rs == 0)
    return datamunge_error(DATAMUNGE_OVERFLOW, "CG: working residual square underflow");
  size_t stored = 0;
  for (int k = 0; k < options.max_iterations; ++k) {
    DATAMUNGE_TRY(product(callbacks, p, n, ap, &run->products));
    long double curvature = 0;
    DATAMUNGE_TRY(inner(V(p, n), ap, &curvature));
    if (curvature <= 0) {
      run->stop = DATAMUNGE_CG_NONPOSITIVE_CURVATURE;
      break;
    }
    if (callbacks.observe) {
      if (n > (SIZE_MAX - stored) / 4)
        return datamunge_error(DATAMUNGE_LENGTH_ERROR, "CG: snapshot size overflow");
      stored += 4 * n;
      if (options.max_trace_values && stored > options.max_trace_values)
        return datamunge_error(DATAMUNGE_LENGTH_ERROR, "CG: actual snapshot cap");
    }
    const long double alpha = rs / curvature;
    if (!isfinite(alpha))
      return datamunge_error(DATAMUNGE_OVERFLOW, "CG: nonfinite step");
    for (size_t i = 0; i < n; ++i) {
      DATAMUNGE_TRY(narrow((long double)result->x[i] + alpha * p[i], &result->x[i]));
      DATAMUNGE_TRY(narrow((long double)r[i] - alpha * ap[i], &r[i]));
    }
    result->iterations = k + 1;
    DATAMUNGE_TRY(norm(V(r, n), &run->recursive_residual));
    DATAMUNGE_TRY(product(callbacks, result->x, n, ax, &run->products));
    long double actual = 0, next_rs = 0;
    DATAMUNGE_TRY(true_norm(ax, b, &actual));
    DATAMUNGE_TRY(narrow(actual, &result->residual));
    DATAMUNGE_TRY(inner(V(r, n), r, &next_rs));
    long double beta = 0;
    bool        next = false;
    if (actual <= options.tolerance) {
      result->converged = true;
      run->stop         = DATAMUNGE_CG_CONVERGED;
    } else if (run->recursive_residual <= options.tolerance || next_rs == 0) {
      run->stop = DATAMUNGE_CG_RESIDUAL_GAP;
    } else if (k + 1 < options.max_iterations) {
      beta = next_rs / rs;
      if (!isfinite(beta))
        return datamunge_error(DATAMUNGE_OVERFLOW, "CG: nonfinite direction coefficient");
      next = true;
    }
    if (callbacks.observe) {
      const datamunge_algorithms_ConjugateGradientStep step = {
          k + 1,
          V(result->x, n),
          V(r, n),
          V(p, n),
          V(ap, n),
          alpha,
          beta,
          run->recursive_residual,
          actual,
          next};
      DATAMUNGE_TRY(callbacks.observe(callbacks.userdata, &step));
    }
    if (result->converged || run->stop == DATAMUNGE_CG_RESIDUAL_GAP)
      break;
    if (next)
      for (size_t i = 0; i < n; ++i)
        DATAMUNGE_TRY(narrow((long double)r[i] + beta * p[i], &p[i]));
    rs = next_rs;
  }
  return DATAMUNGE_OK;
}

/** @brief Compute the initial state and manage scratch across early exits. */
static datamunge_status cg_execute(
    datamunge_cvec_f64                            b,
    datamunge_algorithms_ConjugateGradientOptions options,
    CGCallbacks                                   callbacks,
    datamunge_algorithms_ConjugateGradientRun*    run) {
  DATAMUNGE_TRY(norm(b, &run->initial_residual));
  run->recursive_residual = run->initial_residual;
  DATAMUNGE_TRY(narrow(run->initial_residual, &run->solution.residual));
  if (run->initial_residual <= options.tolerance) {
    run->solution.converged = true;
    run->stop               = DATAMUNGE_CG_CONVERGED;
    return DATAMUNGE_OK;
  }
  if (!options.max_iterations)
    return DATAMUNGE_OK;
  double* scratch = NULL;
  DATAMUNGE_TRY(space(b.size, 4, &scratch));
  const datamunge_status status = cg_steps(b, options, callbacks, scratch, run);
  datamunge_free(scratch);
  return status;
}

/** @brief Own and publish the iterate only on success. */
static datamunge_status cg(
    datamunge_cvec_f64                            b,
    datamunge_algorithms_ConjugateGradientOptions options,
    CGCallbacks                                   callbacks,
    datamunge_algorithms_ConjugateGradientRun*    out) {
  datamunge_algorithms_ConjugateGradientRun run = {
      .solution = {.x_size = b.size}, .stop = DATAMUNGE_CG_ITERATION_LIMIT};
  if (b.size)
    DATAMUNGE_TRY(space(b.size, 1, &run.solution.x));
  const datamunge_status status = cg_execute(b, options, callbacks, &run);
  if (status != DATAMUNGE_OK)
    datamunge_algorithms_IterativeSolution_free(&run.solution);
  else
    *out = run;
  return status;
}

datamunge_status datamunge_algorithms_conjugate_gradient_dense(
    datamunge_algorithms_IterativeMatrix           a,
    datamunge_cvec_f64                             b,
    datamunge_algorithms_ConjugateGradientOptions  options,
    datamunge_algorithms_ConjugateGradientObserver observe,
    void*                                          userdata,
    datamunge_algorithms_ConjugateGradientRun*     out) {
  DATAMUNGE_TRY(controls(b, options.max_iterations, options.tolerance));
  DATAMUNGE_TRY(matrix_input(a, b.size, true));
  return cg(b, options, (CGCallbacks){dense, &a, observe, userdata}, out);
}

datamunge_status datamunge_algorithms_conjugate_gradient_operator(
    datamunge_algorithms_LinearOperator            apply,
    void*                                          operator_data,
    datamunge_cvec_f64                             b,
    datamunge_algorithms_ConjugateGradientOptions  options,
    datamunge_algorithms_ConjugateGradientObserver observe,
    void*                                          userdata,
    datamunge_algorithms_ConjugateGradientRun*     out) {
  DATAMUNGE_TRY(controls(b, options.max_iterations, options.tolerance));
  if (!apply)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "CG: empty operator");
  return cg(b, options, (CGCallbacks){apply, operator_data, observe, userdata}, out);
}

/** @brief Add a bounded Gauss–Seidel work or history count. */
static datamunge_status gs_add(size_t a, size_t b, size_t* out) {
  if (b > SIZE_MAX - a)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Gauss-Seidel: count overflow");
  *out = a + b;
  return DATAMUNGE_OK;
}

/** @brief Multiply bounded Gauss–Seidel history or work dimensions. */
static datamunge_status gs_mul(size_t a, size_t b, size_t* out) {
  if (a && b > SIZE_MAX / a)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Gauss-Seidel: count overflow");
  *out = a * b;
  return DATAMUNGE_OK;
}

datamunge_status
datamunge_algorithms_gauss_seidel_history_entries(size_t n, int iterations, size_t* out) {
  if (iterations < 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Gauss-Seidel: negative budget");
  size_t initial = 0;
  DATAMUNGE_TRY(gs_add(n, 1, &initial));
  if (!n || !iterations) {
    *out = initial;
    return DATAMUNGE_OK;
  }
  size_t coordinate = 0, sweep = 0;
  DATAMUNGE_TRY(gs_mul(2, n, &coordinate));
  DATAMUNGE_TRY(gs_add(1, coordinate, &coordinate));
  DATAMUNGE_TRY(gs_mul(n, coordinate, &sweep));
  DATAMUNGE_TRY(gs_add(sweep, initial, &sweep));
  DATAMUNGE_TRY(gs_mul((size_t)iterations, sweep, &sweep));
  return gs_add(initial, sweep, out);
}

/** @brief Gauss–Seidel capture mode, budget and optional observer. */
typedef struct {
  datamunge_algorithms_GaussSeidelCapture  mode;
  size_t                                   cap;
  datamunge_algorithms_GaussSeidelObserver observe;
  void*                                    userdata;
} GSCapture;

/** @brief Advance one stationarity sweep, recording the actual mixed vectors when requested. */
static datamunge_status sweep_coordinates(
    datamunge_algorithms_IterativeMatrix a,
    datamunge_cvec_f64                   b,
    int                                  sweep,
    GSCapture                            capture,
    double*                              before,
    datamunge_algorithms_GaussSeidelRun* run) {
  const size_t                          n    = b.size;
  double*                               x    = run->solution.x;
  datamunge_algorithms_GaussSeidelWork* work = &run->work;
  for (size_t i = 0; i < n; ++i) {
    long double value = GET(b, i);
    for (size_t j = 0; j < n; ++j)
      if (i != j)
        value -= (long double)GET(a.rows[i], j) * x[j];
    const double previous = x[i];
    if (before)
      memcpy(before, x, n * sizeof *before);
    DATAMUNGE_TRY(narrow(value / GET(a.rows[i], i), &x[i]));
    DATAMUNGE_TRY(gs_add(work->coordinate_updates, 1, &work->coordinate_updates));
    DATAMUNGE_TRY(gs_add(work->divisions, 1, &work->divisions));
    DATAMUNGE_TRY(gs_add(work->off_diagonal_products, n - 1, &work->off_diagonal_products));
    if (capture.mode == DATAMUNGE_GAUSS_SEIDEL_HISTORY) {
      if (capture.observe) {
        const datamunge_algorithms_GaussSeidelEvent event = {
            .kind      = DATAMUNGE_GAUSS_SEIDEL_COORDINATE,
            .sweep     = sweep,
            .row       = i,
            .numerator = value,
            .previous  = previous,
            .value     = x[i],
            .before    = V(before, n),
            .x         = V(x, n),
            .work      = *work};
        DATAMUNGE_TRY(capture.observe(capture.userdata, &event));
      }
      run->captured_entries += 1 + 2 * n;
    }
  }
  return DATAMUNGE_OK;
}

/** @brief Form the completed residual and report initial/sweep history controls in execution order.
 */
static datamunge_status gs_steps(
    datamunge_algorithms_IterativeMatrix a,
    datamunge_cvec_f64                   b,
    int                                  iterations,
    double                               tolerance,
    GSCapture                            capture,
    double*                              ax,
    double*                              before,
    datamunge_algorithms_GaussSeidelRun* run) {
  datamunge_algorithms_IterativeSolution* solution = &run->solution;
  datamunge_algorithms_GaussSeidelWork*   work     = &run->work;
  for (int k = 0; k < iterations && !solution->converged; ++k) {
    if (capture.mode == DATAMUNGE_GAUSS_SEIDEL_RESIDUAL && capture.cap &&
        (size_t)k + 1 >= capture.cap)
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Gauss-Seidel: actual history cap");
    DATAMUNGE_TRY(sweep_coordinates(a, b, k + 1, capture, before, run));
    solution->iterations = k + 1;
    size_t      unused = 0, terms = 0;
    long double residual = 0;
    DATAMUNGE_TRY(dense(&a, solution->x, b.size, ax, &unused));
    DATAMUNGE_TRY(true_norm(ax, b, &residual));
    DATAMUNGE_TRY(narrow(residual, &solution->residual));
    DATAMUNGE_TRY(gs_add(work->residual_evaluations, 1, &work->residual_evaluations));
    DATAMUNGE_TRY(gs_mul(b.size, b.size, &terms));
    DATAMUNGE_TRY(gs_add(work->residual_products, terms, &work->residual_products));
    if (capture.mode == DATAMUNGE_GAUSS_SEIDEL_HISTORY)
      run->captured_entries += 1 + b.size;
    if (capture.observe && capture.mode != DATAMUNGE_GAUSS_SEIDEL_NONE) {
      const datamunge_algorithms_GaussSeidelEvent event = {
          .kind     = DATAMUNGE_GAUSS_SEIDEL_SWEEP,
          .sweep    = k + 1,
          .residual = solution->residual,
          .x        = V(solution->x, b.size),
          .work     = *work};
      DATAMUNGE_TRY(capture.observe(capture.userdata, &event));
    }
    solution->converged = solution->residual <= tolerance;
  }
  return DATAMUNGE_OK;
}

/** @brief Publish the initial norm and own temporary vectors across sweep exits. */
static datamunge_status gs_execute(
    datamunge_algorithms_IterativeMatrix a,
    datamunge_cvec_f64                   b,
    int                                  iterations,
    double                               tolerance,
    GSCapture                            capture,
    datamunge_algorithms_GaussSeidelRun* run) {
  long double initial = 0;
  DATAMUNGE_TRY(norm(b, &initial));
  DATAMUNGE_TRY(narrow(initial, &run->solution.residual));
  run->work.residual_evaluations = 1;
  run->solution.converged        = run->solution.residual <= tolerance;
  if (capture.mode == DATAMUNGE_GAUSS_SEIDEL_HISTORY)
    run->captured_entries = b.size + 1;
  if (capture.observe && capture.mode != DATAMUNGE_GAUSS_SEIDEL_NONE) {
    const datamunge_algorithms_GaussSeidelEvent event = {
        .kind     = DATAMUNGE_GAUSS_SEIDEL_INITIAL,
        .residual = run->solution.residual,
        .x        = V(run->solution.x, b.size),
        .work     = run->work};
    DATAMUNGE_TRY(capture.observe(capture.userdata, &event));
  }
  if (!iterations || run->solution.converged)
    return DATAMUNGE_OK;
  double*    scratch  = NULL;
  const bool snapshot = capture.observe && capture.mode == DATAMUNGE_GAUSS_SEIDEL_HISTORY;
  DATAMUNGE_TRY(space(b.size, snapshot ? 2 : 1, &scratch));
  const datamunge_status status = gs_steps(
      a, b, iterations, tolerance, capture, scratch, snapshot ? scratch + b.size : NULL, run);
  datamunge_free(scratch);
  return status;
}

datamunge_status datamunge_algorithms_gauss_seidel_run(
    datamunge_algorithms_IterativeMatrix     a,
    datamunge_cvec_f64                       b,
    int                                      iterations,
    double                                   tolerance,
    datamunge_algorithms_GaussSeidelCapture  capture,
    size_t                                   cap,
    datamunge_algorithms_GaussSeidelObserver observe,
    void*                                    userdata,
    datamunge_algorithms_GaussSeidelRun*     out) {
  DATAMUNGE_TRY(controls(b, iterations, tolerance));
  DATAMUNGE_TRY(matrix_input(a, b.size, false));
  if (capture == DATAMUNGE_GAUSS_SEIDEL_HISTORY) {
    size_t entries = 0;
    DATAMUNGE_TRY(datamunge_algorithms_gauss_seidel_history_entries(b.size, iterations, &entries));
    if (cap && entries > cap)
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Gauss-Seidel: whole history cap");

  }
  datamunge_algorithms_GaussSeidelRun run = {.solution = {.x_size = b.size}};
  if (b.size)
    DATAMUNGE_TRY(space(b.size, 1, &run.solution.x));
  const datamunge_status status =
      gs_execute(a, b, iterations, tolerance, (GSCapture){capture, cap, observe, userdata}, &run);
  if (status != DATAMUNGE_OK)
    datamunge_algorithms_IterativeSolution_free(&run.solution);
  else
    *out = run;
  return status;
}

datamunge_status datamunge_algorithms_laplacian_1d_matrix_check(size_t n, size_t cap) {
  if (n && n > SIZE_MAX / n)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Laplacian: matrix size overflow");
  if (cap && n * n > cap)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Laplacian: complete matrix cap");
  return DATAMUNGE_OK;
}

void datamunge_algorithms_laplacian_1d_row(size_t n, size_t row, double* out) {
  for (size_t i = 0; i < n; ++i)
    out[i] = 0;
  out[row] = 2;
  if (row)
    out[row - 1] = -1;
  if (row + 1 < n)
    out[row + 1] = -1;
}

datamunge_status datamunge_algorithms_laplacian_1d_apply(datamunge_cvec_f64 x, double* out) {
  DATAMUNGE_TRY(finite_vector(x));
  for (size_t i = 0; i < x.size; ++i) {
    long double value = 2 * (long double)GET(x, i);
    if (i)
      value -= GET(x, i - 1);
    if (i + 1 < x.size)
      value -= GET(x, i + 1);
    DATAMUNGE_TRY(narrow(value, &out[i]));
  }
  return DATAMUNGE_OK;
}

datamunge_status
datamunge_algorithms_laplacian_1d_unit_solution(size_t n, size_t cap, double* out) {
  if (cap && n > cap)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Laplacian: complete dimension cap");
  for (size_t i = 0; i < n; ++i)
    DATAMUNGE_TRY(narrow(((long double)i + 1) * (n - i) / 2, &out[i]));
  return DATAMUNGE_OK;
}
