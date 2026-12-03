/** @file group_lasso.c
 *  @brief Sparse group lasso proximal operators, stationarity residuals and warm-started paths. */
#include <datamunge/base/alloc.h>
#include <datamunge/stats/group_lasso.h>

#include "proximal_least_squares.h"

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

datamunge_stats_GroupLassoOptions datamunge_stats_GroupLassoOptions_default(void) {
  datamunge_stats_GroupLassoOptions o;
  memset(&o, 0, sizeof o);
  o.alpha = 0;
  o.path_length = 40;
  o.lambda_min_ratio = .01;
  o.standardize = 1;
  o.max_iterations = 10000;
  o.tolerance = 1e-8;
  return o;
}

void datamunge_stats_GroupLassoPath_clear(datamunge_stats_GroupLassoPath* path) {
  if (!path) return;
  datamunge_free(path->fits);
  datamunge_free(path->coefficient_storage);
  datamunge_free(path->group_storage);
  memset(path, 0, sizeof *path);
}

/** @brief Midpoint of two long doubles without overflow (from the P0811R3 specification). */
static long double midpoint_ld(long double a, long double b) {
  const long double lo = LDBL_MIN * 2, hi = LDBL_MAX / 2;
  const long double abs_a = fabsl(a), abs_b = fabsl(b);
  if (abs_a <= hi && abs_b <= hi) return (a + b) / 2;
  if (abs_a < lo) return a + b / 2;
  if (abs_b < lo) return a / 2 + b;
  return a / 2 + b / 2;
}

/** @brief Groups in ascending label order: columns[start[g] .. start[g+1]). */
typedef struct Problem {
  datamunge_stats_ProximalProblem quadratic;
  const long double* centers;
  const long double* scales;
  long double intercept;
  size_t count;        /* number of groups */
  const size_t* label; /* per group */
  const size_t* start; /* count + 1 offsets into columns */
  const size_t* columns;
  const long double* weight; /* per group */
  long double alpha;
} Problem;

/** @brief Combined L1 and group L2 proximal operation, in this order. */
static void proximal(const Problem* p, long double* candidate, long double lambda, long double lipschitz) {
  const long double individual = (lambda / lipschitz) * p->alpha;
  const long double grouped = (lambda / lipschitz) * (1 - p->alpha);
  size_t g, k;
  for (g = 0; g < p->count; ++g) {
    long double norm = 0, cutoff, multiplier;
    for (k = p->start[g]; k < p->start[g + 1]; ++k) {
      const size_t j = p->columns[k];
      candidate[j] = datamunge_stats_proximal_soft_threshold(candidate[j], individual);
      norm = hypotl(norm, candidate[j]);
    }
    cutoff = grouped * p->weight[g];
    multiplier = norm > cutoff ? 1 - cutoff / norm : 0;
    for (k = p->start[g]; k < p->start[g + 1]; ++k) candidate[p->columns[k]] *= multiplier;
  }
}

/** @brief Stationarity residual for active slopes and for whole groups at zero. */
static long double kkt(const Problem* p, const long double* beta, const long double* gradient, long double lambda) {
  long double residual = 0;
  const long double individual = lambda * p->alpha, grouped = lambda * (1 - p->alpha);
  size_t g, k;
  for (g = 0; g < p->count; ++g) {
    long double norm = 0, threshold;
    for (k = p->start[g]; k < p->start[g + 1]; ++k) norm = hypotl(norm, beta[p->columns[k]]);
    threshold = grouped * p->weight[g];
    if (norm == 0) {
      long double excess = 0, v;
      for (k = p->start[g]; k < p->start[g + 1]; ++k)
        excess = hypotl(excess, datamunge_stats_proximal_soft_threshold(gradient[p->columns[k]], individual));
      v = excess - threshold;
      residual = residual < v ? v : residual;
    } else {
      for (k = p->start[g]; k < p->start[g + 1]; ++k) {
        const size_t j = p->columns[k];
        const long double violation =
            beta[j] == 0 ? datamunge_stats_proximal_soft_threshold(gradient[j], individual)
                         : gradient[j] + threshold * (beta[j] / norm) + copysignl(individual, beta[j]);
        const long double a = fabsl(violation);
        residual = residual < a ? a : residual;
      }
    }
  }
  return residual;
}

/** @brief Largest automatic-path penalty that makes every group zero. */
static long double lambda_maximum(const Problem* p, const long double* gradient, size_t d, long double peak_score,
                                  long double* zero) {
  long double upper = 0, lower = 0;
  size_t g, k;
  int i;
  if (peak_score == 0 || p->alpha == 1) return peak_score;
  for (g = 0; g < p->count; ++g) {
    long double norm = 0, v;
    for (k = p->start[g]; k < p->start[g + 1]; ++k) norm = hypotl(norm, gradient[p->columns[k]]);
    v = norm / p->weight[g] / (1 - p->alpha);
    upper = upper < v ? v : upper;
  }
  if (p->alpha == 0) return upper;
  {
    const long double cap = peak_score / p->alpha;
    upper = cap < upper ? cap : upper;
  }
  memset(zero, 0, d * sizeof(long double));
  for (i = 0; i < 80; ++i) {
    const long double middle = midpoint_ld(lower, upper);
    if (kkt(p, zero, gradient, middle) > 0)
      lower = middle;
    else
      upper = middle;
  }
  return upper;
}

/** @brief Penalty of one path point for the callbacks. */
typedef struct Point {
  const Problem* problem;
  long double lambda;
  long double tolerance;
} Point;

static datamunge_status prox_cb(long double* values, size_t count, long double curvature, void* userdata) {
  const Point* pt = (const Point*)userdata;
  (void)count;
  proximal(pt->problem, values, pt->lambda, curvature);
  return DATAMUNGE_OK;
}

static datamunge_status stationary_cb(const long double* beta, const long double* gradient, size_t count, bool* done,
                                      void* userdata) {
  const Point* pt = (const Point*)userdata;
  (void)count;
  *done = kkt(pt->problem, beta, gradient, pt->lambda) <= pt->tolerance;
  return DATAMUNGE_OK;
}

/** @brief Solves one penalty (warm start in beta) and writes the fit in original units. */
static datamunge_status fit_lambda(const Problem* p, long double* beta, long double* gradient, size_t d,
                                   long double lambda, long double* lipschitz, long double kkt_tolerance, size_t limit,
                                   datamunge_stats_GroupLassoFit* fit) {
  Point pt;
  long double loss = 0, residual, intercept = p->intercept, l1 = 0, grouped = 0;
  size_t iterations = 0, j, g, k;
  bool converged = false;
  pt.problem = p;
  pt.lambda = lambda;
  pt.tolerance = kkt_tolerance;
  DATAMUNGE_TRY(datamunge_stats_proximal_solve(&p->quadratic, beta, d, lipschitz, limit, prox_cb, &pt, stationary_cb,
                                               &pt, &loss, gradient, &iterations, &converged));
  residual = kkt(p, beta, gradient, lambda);
  DATAMUNGE_TRY(datamunge_stats_proximal_output(lambda, &fit->lambda));
  DATAMUNGE_TRY(datamunge_stats_proximal_output(residual, &fit->kkt_residual));
  fit->iterations = iterations;
  fit->converged = converged ? 1 : 0;
  for (j = 0; j < d; ++j) {
    const long double raw = beta[j] / p->scales[j];
    DATAMUNGE_TRY(datamunge_stats_proximal_output(raw, &fit->coefficients[j]));
    intercept = fmal(-raw, p->centers[j], intercept);
    l1 += fabsl(beta[j]);
  }
  fit->active_group_count = 0;
  for (g = 0; g < p->count; ++g) {
    long double norm = 0;
    int active = 0;
    for (k = p->start[g]; k < p->start[g + 1]; ++k) norm = hypotl(norm, beta[p->columns[k]]);
    grouped += p->weight[g] * norm;
    for (k = p->start[g]; k < p->start[g + 1] && !active; ++k) active = fit->coefficients[p->columns[k]] != 0;
    if (active) fit->active_groups[fit->active_group_count++] = p->label[g];
  }
  DATAMUNGE_TRY(datamunge_stats_proximal_output(intercept, &fit->intercept));
  DATAMUNGE_TRY(datamunge_stats_proximal_output(loss + lambda * (p->alpha * l1 + (1 - p->alpha) * grouped),
                                                &fit->objective));
  return DATAMUNGE_OK;
}

static int positive_finite(double v) {
  return v > 0 && isfinite(v);
}

/** @brief Stable merge sort of column indices by group label. */
static void sort_by_label(size_t* order, size_t* tmp, size_t n, const size_t* labels) {
  size_t width, i;
  for (width = 1; width < n; width *= 2) {
    for (i = 0; i < n; i += 2 * width) {
      size_t mid = i + width < n ? i + width : n, end = i + 2 * width < n ? i + 2 * width : n;
      size_t a = i, b = mid, k = i;
      while (a < mid && b < end) tmp[k++] = labels[order[b]] < labels[order[a]] ? order[b++] : order[a++];
      while (a < mid) tmp[k++] = order[a++];
      while (b < end) tmp[k++] = order[b++];
    }
    memcpy(order, tmp, n * sizeof(size_t));
  }
}

datamunge_status datamunge_stats_group_lasso_path(datamunge_cmat_f64 design, const double* response, size_t n_response,
                                                  const size_t* groups, size_t n_groups,
                                                  const datamunge_stats_GroupLassoOptions* options,
                                                  datamunge_stats_GroupLassoPath* path) {
  const datamunge_stats_GroupLassoOptions defaults = datamunge_stats_GroupLassoOptions_default();
  const datamunge_stats_GroupLassoOptions* o = options ? options : &defaults;
  const size_t n = design.rows, d = design.cols;
  int valid;
  size_t i, j, g, count = 0, lambda_count = 0, *index = NULL, *labels, *start, *tmp;
  long double *work = NULL, *x, *y, *centers, *scales, *beta, *gradient, *weight, *lambdas = NULL, *zero;
  long double curvature = 0, loss = 0, peak_score = 0;
  Problem problem;
  datamunge_status status = DATAMUNGE_OK;
  datamunge_stats_GroupLassoPath result;
  memset(path, 0, sizeof *path);
  memset(&result, 0, sizeof result);

  valid = !(n == 0 || d == 0 || n_response != n || n_groups != d || (o->weight_count != 0 && o->weight_count != n) ||
            !(o->alpha >= 0 && o->alpha <= 1) || o->max_iterations == 0 || !positive_finite(o->tolerance) ||
            (o->lambda_count == 0 && (o->path_length == 0 || !(o->lambda_min_ratio > 0 && o->lambda_min_ratio < 1))));
  for (i = 0; valid && i < o->lambda_count; ++i) valid = o->lambdas[i] >= 0 && isfinite(o->lambdas[i]);
  for (i = 0; valid && i + 1 < o->lambda_count; ++i) valid = !(o->lambdas[i] <= o->lambdas[i + 1]);
  for (i = 0; valid && i < o->group_weight_count; ++i) valid = positive_finite(o->group_weights[i]);
  for (i = 0; valid && i < o->weight_count; ++i) valid = positive_finite(o->weights[i]);
  for (i = 0; valid && i < n; ++i)
    for (j = 0; valid && j < d; ++j)
      valid = isfinite(design.data[(ptrdiff_t)i * design.row_stride + (ptrdiff_t)j * design.col_stride]);
  for (i = 0; valid && i < n_response; ++i) valid = isfinite(response[i]);
  if (!valid) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "group lasso: invalid data or path controls");

  /* Partition columns by label (ascending labels, columns in input order). */
  index = (size_t*)datamunge_alloc((4 * d + 2) * sizeof(size_t));
  if (!index) return datamunge_error(DATAMUNGE_NO_MEMORY, "group lasso: out of memory");
  tmp = index + d;
  labels = tmp + d;
  start = labels + d;
  for (j = 0; j < d; ++j) index[j] = j;
  sort_by_label(index, tmp, d, groups);
  for (j = 0; j < d; ++j) {
    if (j == 0 || groups[index[j]] != groups[index[j - 1]]) {
      labels[count] = groups[index[j]];
      start[count] = j;
      ++count;
    }
  }
  start[count] = d;
  if (o->group_weight_count != 0 && o->group_weight_count != count) {
    datamunge_free(index);
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "group lasso: expected one penalty weight per distinct group");
  }
  if (n > SIZE_MAX / sizeof(long double) / (d + 1) - 8) {
    datamunge_free(index);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "group lasso: out of memory");
  }
  work = (long double*)datamunge_alloc((n * d + n + 5 * d + count) * sizeof(long double));
  if (!work) {
    datamunge_free(index);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "group lasso: out of memory");
  }
  memset(work, 0, (n * d + n + 5 * d + count) * sizeof(long double));
  x = work;
  y = x + n * d;
  centers = y + n;
  scales = centers + d;
  beta = scales + d;
  gradient = beta + d;
  zero = gradient + d;
  weight = zero + d;
  for (j = 0; j < d; ++j) scales[j] = 1;
  status = datamunge_stats_proximal_prepare(design, response, o->weights, o->weight_count, o->standardize != 0, x, y,
                                            centers, scales, &problem.intercept, &curvature);
  problem.quadratic.x = x;
  problem.quadratic.rows = n;
  problem.quadratic.cols = d;
  problem.quadratic.y = y;
  problem.centers = centers;
  problem.scales = scales;
  problem.count = count;
  problem.label = labels;
  problem.start = start;
  problem.columns = index;
  problem.weight = weight;
  problem.alpha = o->alpha;
  for (g = 0; g < count; ++g)
    weight[g] = o->group_weight_count == 0 ? sqrtl((long double)(start[g + 1] - start[g]))
                                           : (long double)o->group_weights[g];
  if (status == DATAMUNGE_OK) status = datamunge_stats_proximal_evaluate(&problem.quadratic, beta, d, &loss, gradient);
  if (status == DATAMUNGE_OK) {
    for (j = 0; j < d; ++j) {
      const long double a = fabsl(gradient[j]);
      peak_score = peak_score < a ? a : peak_score;
    }
    lambda_count = o->lambda_count != 0 ? o->lambda_count : o->path_length;
    lambdas = (long double*)datamunge_alloc((lambda_count + 1) * sizeof(long double));
    if (!lambdas) status = datamunge_error(DATAMUNGE_NO_MEMORY, "group lasso: out of memory");
  }
  if (status == DATAMUNGE_OK) {
    if (o->lambda_count != 0) {
      for (i = 0; i < o->lambda_count; ++i) lambdas[i] = o->lambdas[i];
    } else {
      const long double maximum = lambda_maximum(&problem, gradient, d, peak_score, zero);
      lambda_count = 0;
      lambdas[lambda_count++] = maximum;
      if (maximum > 0)
        for (j = 1; j < o->path_length && status == DATAMUNGE_OK; ++j) {
          const long double fraction = (long double)j / (o->path_length - 1);
          const long double lambda = maximum * powl((long double)o->lambda_min_ratio, fraction);
          double a = 0, b = 0;
          status = datamunge_stats_proximal_output(lambda, &a);
          if (status == DATAMUNGE_OK) status = datamunge_stats_proximal_output(lambdas[lambda_count - 1], &b);
          if (status == DATAMUNGE_OK && a < b) lambdas[lambda_count++] = lambda;
        }
    }
  }
  if (status == DATAMUNGE_OK) {
    result.count = lambda_count;
    result.fits = (datamunge_stats_GroupLassoFit*)datamunge_alloc(lambda_count * sizeof(datamunge_stats_GroupLassoFit));
    result.coefficient_storage = (double*)datamunge_alloc(lambda_count * d * sizeof(double));
    result.group_storage = (size_t*)datamunge_alloc(lambda_count * count * sizeof(size_t));
    if (!result.fits || !result.coefficient_storage || !result.group_storage)
      status = datamunge_error(DATAMUNGE_NO_MEMORY, "group lasso: out of memory");
  }
  if (status == DATAMUNGE_OK) {
    long double lipschitz = curvature;
    const long double tolerance = o->tolerance * peak_score;
    for (i = 0; i < lambda_count && status == DATAMUNGE_OK; ++i) {
      datamunge_stats_GroupLassoFit* fit = &result.fits[i];
      memset(fit, 0, sizeof *fit);
      fit->coefficients = result.coefficient_storage + i * d;
      fit->coefficient_count = d;
      fit->active_groups = result.group_storage + i * count;
      status = fit_lambda(&problem, beta, gradient, d, lambdas[i], &lipschitz, tolerance, o->max_iterations, fit);
    }
  }
  datamunge_free(lambdas);
  datamunge_free(work);
  datamunge_free(index);
  if (status != DATAMUNGE_OK) {
    datamunge_stats_GroupLassoPath_clear(&result);
    return status;
  }
  *path = result;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_group_lasso_predict(datamunge_cmat_f64 design, const double* coefficients,
                                                     size_t count, double intercept, double* out) {
  return datamunge_stats_proximal_predict(design, coefficients, count, intercept, out);
}
