/** @file fused_lasso.c
 *  @brief Condat's total-variation prox, stationarity certificates and the fused lasso fit. */
#include <datamunge/base/alloc.h>
#include <datamunge/stats/fused_lasso.h>

#include "proximal_least_squares.h"

#include <float.h>
#include <math.h>
#include <string.h>

datamunge_stats_FusedLassoOptions datamunge_stats_FusedLassoOptions_default(void) {
  datamunge_stats_FusedLassoOptions o;
  o.lambda_l1 = 0;
  o.lambda_difference = 0;
  o.weights = NULL;
  o.weight_count = 0;
  o.max_iterations = 10000;
  o.tolerance = 1e-8;
  return o;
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

static void fill_ld(long double* begin, long double* end, long double value) {
  for (; begin != end; ++begin) *begin = value;
}

/** @brief Condat's direct total-variation proximal operator, in place. */
static void fuse(long double* values, size_t size, long double lambda) {
  long double origin, difference = 0, cumulative = 0, maximum = 0, low, high, dual_low, dual_high;
  size_t i, last, first = 0, cursor = 0, low_end = 0, high_end = 0;
  if (size < 2 || lambda == 0) return;
  origin = values[0];
  for (i = 0; i < size; ++i) difference += (values[i] - origin) / size;
  for (i = 0; i < size; ++i) {
    const long double a = fabsl(cumulative += (values[i] - origin) - difference);
    maximum = maximum < a ? a : maximum;
  }
  if (maximum <= lambda) {
    fill_ld(values, values + size, origin + difference);
    return;
  }
  last = size - 1;
  low = values[0] - lambda;
  high = values[0] + lambda;
  dual_low = lambda;
  dual_high = -lambda;
  for (;;) {
    int falling;
    size_t stop;
    if (cursor == last) {
      if (dual_low >= 0 && dual_high <= 0) {
        fill_ld(values + first, values + size, low + dual_low / (cursor - first + 1));
        return;
      }
      falling = dual_low < 0;
    } else {
      const long double next = values[cursor + 1];
      const long double lower = dual_low + (next - low);
      const long double upper = dual_high + (next - high);
      if (lower >= -lambda && upper <= lambda) {
        size_t width;
        ++cursor;
        width = cursor - first + 1;
        dual_low = lower;
        dual_high = upper;
        if (lower >= lambda) {
          low += (lower - lambda) / width;
          dual_low = lambda;
          low_end = cursor;
        }
        if (upper <= -lambda) {
          high += (upper + lambda) / width;
          dual_high = -lambda;
          high_end = cursor;
        }
        continue;
      }
      falling = lower < -lambda;
    }
    stop = falling ? low_end : high_end;
    fill_ld(values + first, values + stop + 1, falling ? low : high);
    if (stop == last) return;
    first = cursor = low_end = high_end = stop + 1;
    low = falling ? values[first] : values[first] - 2 * lambda;
    high = falling ? values[first] + 2 * lambda : values[first];
    dual_low = lambda;
    dual_high = -lambda;
  }
}

/** @brief Whether admissible subgradient intervals satisfy every slope equation with @p slack. */
static int stationary(const long double* slopes, const long double* gradient, size_t size, long double l1,
                      long double difference, long double slack) {
  long double lower = 0, upper = 0;
  size_t j;
  for (j = 0; j < size; ++j) {
    const long double signed_l1 = copysignl(l1, slopes[j]);
    long double allowed_lower = 0, allowed_upper = 0;
    lower += gradient[j] + (slopes[j] == 0 ? -l1 : signed_l1) - slack;
    upper += gradient[j] + (slopes[j] == 0 ? l1 : signed_l1) + slack;
    if (j + 1 < size) {
      allowed_lower = slopes[j + 1] > slopes[j] ? difference : -difference;
      allowed_upper = slopes[j + 1] < slopes[j] ? -difference : difference;
    }
    lower = lower < allowed_lower ? allowed_lower : lower;
    upper = allowed_upper < upper ? allowed_upper : upper;
    if (lower > upper) return 0;
  }
  return 1;
}

/** @brief Smallest uniform slack admitting a stationarity certificate (bisection). */
static long double kkt_error(const long double* beta, const long double* gradient, size_t size, long double l1,
                             long double difference, long double tolerance) {
  long double lower = 0, upper = tolerance;
  int i;
  if (stationary(beta, gradient, size, l1, difference, 0)) return 0;
  if (!stationary(beta, gradient, size, l1, difference, upper)) {
    long double previous = 0;
    size_t j;
    for (j = 0; j < size; ++j) {
      const long double next = j + 1 == size || beta[j + 1] == beta[j] ? 0 : copysignl(difference, beta[j + 1] - beta[j]);
      const long double individual = beta[j] == 0 ? 0 : copysignl(l1, beta[j]);
      const long double a = fabsl(gradient[j] + individual + (previous - next));
      upper = upper < a ? a : upper;
      previous = next;
    }
    upper *= 1 + 64 * LDBL_EPSILON;
  }
  for (i = 0; i < 64; ++i) {
    const long double middle = midpoint_ld(lower, upper);
    if (stationary(beta, gradient, size, l1, difference, middle))
      upper = middle;
    else
      lower = middle;
  }
  return upper;
}

/** @brief Penalties shared by the prox and the stopping rule. */
typedef struct Penalty {
  long double l1, difference, tolerance;
} Penalty;

static datamunge_status prox(long double* values, size_t count, long double curvature, void* userdata) {
  const Penalty* p = (const Penalty*)userdata;
  size_t i;
  fuse(values, count, p->difference / curvature);
  for (i = 0; i < count; ++i) values[i] = datamunge_stats_proximal_soft_threshold(values[i], p->l1 / curvature);
  return DATAMUNGE_OK;
}

static datamunge_status done(const long double* beta, const long double* gradient, size_t count, bool* out,
                             void* userdata) {
  const Penalty* p = (const Penalty*)userdata;
  *out = stationary(beta, gradient, count, p->l1, p->difference, p->tolerance) != 0;
  return DATAMUNGE_OK;
}

static int finite_nonnegative(double v) {
  return v >= 0 && isfinite(v);
}

datamunge_status datamunge_stats_fused_lasso(datamunge_cmat_f64 design, const double* response, size_t n_response,
                                             const datamunge_stats_FusedLassoOptions* options,
                                             datamunge_stats_FusedLassoFit* fit, double* coefficients,
                                             datamunge_stats_FusedLassoSegment* segments) {
  const datamunge_stats_FusedLassoOptions defaults = datamunge_stats_FusedLassoOptions_default();
  const datamunge_stats_FusedLassoOptions* o = options ? options : &defaults;
  const size_t n = design.rows, d = design.cols;
  int valid;
  size_t i, j, segment_count = 0, iterations = 0;
  long double *x, *y, *centers, *scales, *beta, *gradient, intercept = 0, curvature = 0, loss = 0, score = 0, kkt;
  long double objective;
  bool converged = false;
  datamunge_stats_ProximalProblem problem;
  Penalty penalty = {0};
  datamunge_status status;
  datamunge_stats_FusedLassoFit result;

  valid = !(n == 0 || d == 0 || n_response != n || (o->weight_count != 0 && o->weight_count != n) ||
            !finite_nonnegative(o->lambda_l1) || !finite_nonnegative(o->lambda_difference) || !isfinite(o->tolerance) ||
            !(o->tolerance > 0) || o->max_iterations == 0);
  for (i = 0; valid && i < n; ++i)
    for (j = 0; valid && j < d; ++j) valid = isfinite(design.data[(ptrdiff_t)i * design.row_stride + (ptrdiff_t)j * design.col_stride]);
  for (i = 0; valid && i < n_response; ++i) valid = isfinite(response[i]);
  for (i = 0; valid && i < o->weight_count; ++i) valid = o->weights[i] > 0 && isfinite(o->weights[i]);
  if (!valid) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "fused lasso: invalid data or solver controls");

  if (n > ((size_t)-1) / sizeof(long double) / (d + 1) - 4)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "fused lasso: out of memory");
  x = (long double*)datamunge_alloc((n * d + n + 4 * d) * sizeof(long double));
  if (!x) return datamunge_error(DATAMUNGE_NO_MEMORY, "fused lasso: out of memory");
  y = x + n * d;
  centers = y + n;
  scales = centers + d;
  beta = scales + d;
  gradient = beta + d;
  memset(x, 0, (n * d + n + 4 * d) * sizeof(long double));
  for (j = 0; j < d; ++j) {
    scales[j] = 1;
    beta[j] = 0;
  }
  status = datamunge_stats_proximal_prepare(design, response, o->weights, o->weight_count, false, x, y, centers, scales,
                                            &intercept, &curvature);
  problem.x = x;
  problem.rows = n;
  problem.cols = d;
  problem.y = y;
  if (status == DATAMUNGE_OK) status = datamunge_stats_proximal_evaluate(&problem, beta, d, &loss, gradient);
  if (status == DATAMUNGE_OK) {
    for (j = 0; j < d; ++j) {
      const long double a = fabsl(gradient[j]);
      score = score < a ? a : score;
    }
    penalty.tolerance = o->tolerance * score;
    penalty.l1 = o->lambda_l1;
    penalty.difference = o->lambda_difference;
    status = datamunge_stats_proximal_solve(&problem, beta, d, &curvature, o->max_iterations, prox, &penalty, done,
                                            &penalty, &loss, gradient, &iterations, &converged);
  }
  if (status == DATAMUNGE_OK) {
    kkt = kkt_error(beta, gradient, d, penalty.l1, penalty.difference, penalty.tolerance);
    status = datamunge_stats_proximal_output(kkt, &result.kkt_residual);
  }
  objective = loss;
  for (j = 0; status == DATAMUNGE_OK && j < d; ++j) {
    double value = 0;
    status = datamunge_stats_proximal_output(beta[j], &value);
    if (status != DATAMUNGE_OK) break;
    coefficients[j] = value;
    intercept = fmal(-beta[j], centers[j], intercept);
    objective += penalty.l1 * fabsl(beta[j]);
    if (j > 0) objective += penalty.difference * fabsl(beta[j] - beta[j - 1]);
    if (segment_count == 0 || value != segments[segment_count - 1].level) {
      segments[segment_count].begin = j;
      segments[segment_count].end = j + 1;
      segments[segment_count].level = value;
      ++segment_count;
    } else {
      segments[segment_count - 1].end = j + 1;
    }
  }
  if (status == DATAMUNGE_OK) status = datamunge_stats_proximal_output(intercept, &result.intercept);
  if (status == DATAMUNGE_OK) status = datamunge_stats_proximal_output(objective, &result.objective);
  datamunge_free(x);
  if (status != DATAMUNGE_OK) return status;
  result.iterations = iterations;
  result.converged = converged ? 1 : 0;
  result.segment_count = segment_count;
  *fit = result;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_fused_lasso_predict(datamunge_cmat_f64 design, const double* coefficients,
                                                     size_t count, double intercept, double* out) {
  return datamunge_stats_proximal_predict(design, coefficients, count, intercept, out);
}
