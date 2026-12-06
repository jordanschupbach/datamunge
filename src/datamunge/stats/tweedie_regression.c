/** @file tweedie_regression.c
 *  @brief Compound Poisson-gamma log density by a mode-centred series, conditional Newton mean fits
 *         and golden-section profiles over log dispersion and power.
 */
#include <datamunge/algorithms/golden_section_search.h>
#include <datamunge/base/alloc.h>
#include <datamunge/linalg/decompositions.h>
#include <datamunge/linalg/dense_matrix.h>
#include <datamunge/random/distributions.h>
#include <datamunge/stats/tweedie_regression.h>

#include "../random/kernels.h"
#include "likelihood_newton.h"

#include <float.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define AT(m, i, j) ((m).data[(ptrdiff_t)(i) * (m).row_stride + (ptrdiff_t)(j) * (m).col_stride])

static datamunge_status no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "Tweedie regression: out of memory");
}

static long double ld_max(long double a, long double b) { return a < b ? b : a; }

static datamunge_status output(long double value, double* out) {
  if (!isfinite(value) || fabsl(value) > DBL_MAX)
    return datamunge_error(DATAMUNGE_OVERFLOW, "Tweedie regression: result exceeds the finite reporting range");
  *out = (double)value;
  return DATAMUNGE_OK;
}

/** @brief std::lerp for double (exact at the ends, monotonic, bounded). */
static double lerp_f64(double a, double b, double t) {
  if ((a <= 0 && b >= 0) || (a >= 0 && b <= 0)) return t * b + (1 - t) * a;
  if (t == 1) return b;
  const double x = a + t * (b - a);
  return (t > 1) == (b > a) ? (b < x ? x : b) : (b > x ? x : b);
}

/** @brief Observations and normalized case weights. */
typedef struct Problem {
  const long double* x; /**< n x p column-scaled design */
  const double* response;
  const long double* log_response;
  const long double* offset;
  const long double* weights; /**< Normalized to sum to one. */
  size_t n, p;
  long double power;   /**< Power of the current mean fit. */
  long double* linear; /**< n scratch */
  long double* score[2];
  long double* info[2];
} Problem;

/** @brief Mean and dispersion maximized at one power. */
typedef struct Profile {
  double power;
  long double log_phi;
  long double value;
  long double* beta; /**< p */
  long double* eta;  /**< n */
  bool has_beta;
  bool bracketed;
} Profile;

/** @brief exp(x) - 1 - x without cancellation near zero. */
static long double exponential_remainder(long double x) {
  if (fabsl(x) > .003L) return expm1l(x) - x;
  return x * x * (.5L + x * (1.0L / 6 + x * (1.0L / 24 + x * (1.0L / 120 + x * (1.0L / 720 + x / 5040)))));
}

static datamunge_status linear_of(const Problem* pr, const long double* beta, long double* out) {
  return datamunge_linalg_dense_matvec_ld(datamunge_cmat_ld_of(pr->x, pr->n, pr->p), datamunge_cvec_ld_of(beta, pr->p),
                                          datamunge_vec_ld_of(out, pr->n));
}

/** @brief Conditional mean likelihood, score and information into @p sc / @p in; *ok is 0 on a
 *         nonfinite term (value -inf). */
static datamunge_status evaluate_mean(Problem* pr, const long double* beta, long double power, long double* value,
                                      long double* sc, long double* in, int* ok) {
  const size_t d = pr->p;
  memset(sc, 0, d * sizeof(long double));
  memset(in, 0, d * d * sizeof(long double));
  const long double a = power - 1, b = 2 - power;
  DATAMUNGE_TRY(linear_of(pr, beta, pr->linear));
  long double total = 0;
  *ok = 1;
  for (size_t i = 0; i < pr->n; ++i) {
    const long double eta = pr->linear[i] + pr->offset[i];
    const long double mean_power = expl(b * eta);
    const double y = pr->response[i];
    const long double log_y = pr->log_response[i];
    const long double scaled_y = y > 0 ? expl(log_y - a * eta) : 0;
    const long double weight = pr->weights[i];
    long double half_deviance = mean_power / b;
    long double score = -mean_power;
    if (y > 0) {
      const long double delta = eta - log_y;
      half_deviance = expl(b * log_y) * (exponential_remainder(-a * delta) / a + exponential_remainder(b * delta) / b);
      score = fabsl(delta) < .5L ? mean_power * expm1l(-delta) : scaled_y - mean_power;
    }
    if (!isfinite(half_deviance) || !isfinite(score)) {
      *ok = 0;
      *value = -(long double)INFINITY;
      return DATAMUNGE_OK;
    }
    const long double curvature = a * scaled_y + b * mean_power;
    total -= weight * half_deviance;
    for (size_t j = 0; j < d; ++j) {
      const long double x = pr->x[i * d + j];
      sc[j] += weight * x * score;
      for (size_t k = 0; k <= j; ++k) in[j * d + k] += weight * curvature * x * pr->x[i * d + k];
    }
  }
  *value = total;
  return DATAMUNGE_OK;
}

static datamunge_status mean_evaluate(void* user, const long double* beta, size_t d, int slot, long double* value,
                                      const long double** score, size_t* score_size, datamunge_cmat_ld* info) {
  Problem* pr = (Problem*)user;
  (void)d;
  int ok = 0;
  DATAMUNGE_TRY(evaluate_mean(pr, beta, pr->power, value, pr->score[slot], pr->info[slot], &ok));
  *score = pr->score[slot];
  *score_size = ok ? pr->p : 0;
  *info = ok ? datamunge_cmat_ld_of(pr->info[slot], pr->p, pr->p) : datamunge_cmat_ld_of(pr->info[slot], 0, 0);
  return DATAMUNGE_OK;
}

static datamunge_status mean_accept(void* user) {
  Problem* pr = (Problem*)user;
  long double* t = pr->score[0];
  pr->score[0] = pr->score[1];
  pr->score[1] = t;
  t = pr->info[0];
  pr->info[0] = pr->info[1];
  pr->info[1] = t;
  return DATAMUNGE_OK;
}

static datamunge_status mean_step_effect(void* user, const long double* step, size_t dim, long double* maximum_out,
                                         int* separates) {
  Problem* pr = (Problem*)user;
  (void)dim;
  DATAMUNGE_TRY(linear_of(pr, step, pr->linear));
  long double maximum = 0;
  for (size_t i = 0; i < pr->n; ++i) maximum = ld_max(maximum, fabsl(pr->linear[i]));
  *maximum_out = maximum;
  *separates = 0;
  return DATAMUNGE_OK;
}

/** @brief Log gamma density from the response, its log and the scale-one variate. */
static long double gamma_log_density(long double log_y, long double log_scaled, long double scaled, long double shape) {
  if (shape < 16) return shape * log_scaled - scaled - lgammal(shape) - log_y;
  const long double delta = (scaled - shape) / shape;
  const long double loss = delta < -.5L ? shape * (logl(shape) - log_scaled) + scaled - shape
                                        : shape * datamunge_random_gamma_divergence(delta);
  return .5L * (logl(shape) - logl(2 * 3.141592653589793238462643383279502884L)) -
         datamunge_random_stirling_remainder(shape) - loss - log_y;
}

/** @brief Ratio data of consecutive positive series terms. */
typedef struct Series {
  long double ratio_base, shape;
} Series;

static long double series_ratio(const Series* s, uint64_t index) {
  return s->ratio_base - logl((long double)index + 1) - datamunge_random_gamma_increment(s->shape * index, s->shape);
}

/** @brief One Tweedie response by a mode-centred positive series. */
static long double log_density(double y, long double log_y, long double eta, long double log_phi, long double power) {
  const long double failure = -(long double)INFINITY;
  const long double a = power - 1, b = 2 - power, shape = b / a;
  const long double log_rate = b * eta - log_phi - logl(b);
  const long double rate = expl(log_rate);
  if (y == 0) return -rate;
  const long double log_scaled = log_y - log_phi - logl(a) - a * eta;
  const long double scaled = expl(log_scaled);
  const long double ratio_base = -log_phi - logl(b) + shape * (log_y - log_phi - logl(a));
  if (!isfinite(rate) || !isfinite(scaled) || !isfinite(ratio_base)) return failure;
  const Series s = {ratio_base, shape};
  const uint64_t largest = (uint64_t)1 << 50;
  const long double approximate = expl(b * log_y - log_phi - logl(b));
  const long double clamped0 = approximate < 1.0L ? 1.0L : approximate;
  const long double clamped = (long double)largest < clamped0 ? (long double)largest : clamped0;
  uint64_t upper = (uint64_t)clamped;
  uint64_t lower = 1;
  while (series_ratio(&s, upper) > 0 && upper < largest) {
    lower = upper + 1;
    upper = 2 * upper < largest ? 2 * upper : largest;
  }
  if (upper == largest && series_ratio(&s, upper) > 0) return failure;
  while (lower < upper) {
    const uint64_t mid = lower + (upper - lower) / 2;
    if (series_ratio(&s, mid) > 0)
      lower = mid + 1;
    else
      upper = mid;
  }
  const uint64_t mode = lower;
  const long double peak = datamunge_random_poisson_log_mass((long double)mode, log_rate, rate) +
                           gamma_log_density(log_y, log_scaled, scaled, shape * mode);
  if (!isfinite(peak)) return failure;
  long double sum = 1;
  for (int direction = -1; direction <= 1; direction += 2) {
    uint64_t index = mode;
    long double relative = 0;
    for (size_t j = 0;; ++j) {
      if (direction < 0 && index == 1) break;
      if (j == 20000) return failure;
      const long double step = direction < 0 ? -series_ratio(&s, index - 1) : series_ratio(&s, index);
      if (step < 0 && expl(relative + step) <= 1e-15L * sum * -expm1l(step)) break;
      relative += step;
      sum += expl(relative);
      if (direction < 0)
        --index;
      else
        ++index;
    }
  }
  return peak + logl(sum);
}

/** @brief Average weighted likelihood at the fitted log means @p eta. */
static long double likelihood(const Problem* pr, const long double* eta, long double log_phi, long double power) {
  long double result = 0;
  for (size_t i = 0; i < pr->n; ++i) {
    const long double value = log_density(pr->response[i], pr->log_response[i], eta[i], log_phi, power);
    if (!isfinite(value)) return -(long double)INFINITY;
    result += pr->weights[i] * value;
  }
  return result;
}

/** @brief Dispersion objective state at a fixed power. */
typedef struct DispersionState {
  const Problem* pr;
  Profile* result;
} DispersionState;

static double consider_dispersion_value(DispersionState* s, double log_phi) {
  /* Promote both arguments before the call so TinyCC passes each value separately. */
  const long double log_dispersion = log_phi;
  const long double power = s->result->power;
  const long double value = likelihood(s->pr, s->result->eta, log_dispersion, power);
  if (isfinite(value) && value > s->result->value) {
    s->result->value = value;
    s->result->log_phi = log_phi;
  }
  return (double)ld_max(value, -(long double)DBL_MAX);
}

static datamunge_status consider_dispersion(void* context, double log_phi, double* out) {
  *out = consider_dispersion_value((DispersionState*)context, log_phi);
  return DATAMUNGE_OK;
}

/** @brief Fits the mean coefficients and profiles dispersion at @p power into @p result (whose
 *         beta / eta arrays are preallocated). */
static datamunge_status at_power(Problem* pr, const long double* start, double power, Profile* result) {
  result->power = power;
  result->log_phi = 0;
  result->value = -(long double)INFINITY;
  result->has_beta = false;
  result->bracketed = false;
  memcpy(result->beta, start, pr->p * sizeof(long double));
  pr->power = power;
  datamunge_stats_NewtonFit fit;
  memset(&fit, 0, sizeof fit);
  const datamunge_stats_NewtonObjective objective = {mean_evaluate, mean_accept, mean_step_effect, pr};
  DATAMUNGE_TRY(datamunge_stats_maximize_likelihood_newton(result->beta, pr->p, 200, 1e-10, 0, &objective, &fit));
  const int converged = fit.found && fit.status == DATAMUNGE_STATS_NEWTON_CONVERGED;
  datamunge_stats_NewtonFit_clear(&fit);
  if (!converged) return DATAMUNGE_OK;
  result->has_beta = true;
  DATAMUNGE_TRY(linear_of(pr, result->beta, result->eta));
  long double pearson = 0, reference = 0;
  for (size_t i = 0; i < pr->n; ++i) {
    long double* eta = &result->eta[i];
    *eta += pr->offset[i];
    const long double observed = pr->response[i];
    const long double mean = expl(*eta);
    const long double difference = observed - mean;
    const long double scale = expl(-.5L * power * *eta);
    const long double d = difference * scale;
    pearson += pr->weights[i] * d * d;
    reference += pr->weights[i] * expl((2 - power) * *eta);
  }
  const long double floor_ = ld_max(reference * 1e-14L, (long double)DBL_MIN);
  const long double lc = logl(ld_max(pearson, floor_));
  const long double lc0 = lc < -700.0L ? -700.0L : lc;
  const double center = (double)(700.0L < lc0 ? 700.0L : lc0);
  DispersionState state = {pr, result};
  const double raw_spacing = .35 * sqrt((power - 1) / (2 - power));
  const double sp0 = raw_spacing < .02 ? .02 : raw_spacing;
  const double spacing = .5 < sp0 ? .5 : sp0;
  const int half_grid = (int)ceil(3.5 / spacing);
  const size_t base_count = (size_t)(2 * half_grid + 1), front = 20;
  double* grid = (double*)datamunge_alloc((base_count + 40) * sizeof(double));
  double* values = (double*)datamunge_alloc((base_count + 40) * sizeof(double));
  datamunge_status st = DATAMUNGE_OK;
  if (!grid || !values) {
    st = no_memory();
    goto done;
  }
  {
    size_t first = front, last = front; /* [first, last) */
    for (int i = -half_grid; i <= half_grid; ++i) {
      grid[last] = center + i * spacing;
      values[last] = consider_dispersion_value(&state, grid[last]);
      ++last;
    }
    for (int i = 0; i < 20 && values[first] > values[first + 1]; ++i) {
      --first;
      grid[first] = grid[first + 1] + -1;
      values[first] = consider_dispersion_value(&state, grid[first]);
    }
    for (int i = 0; i < 20 && values[last - 1] > values[last - 2]; ++i) {
      grid[last] = grid[last - 1] + 1;
      values[last] = consider_dispersion_value(&state, grid[last]);
      ++last;
    }
    for (size_t i = first + 1; i + 1 < last; ++i)
      if (values[i] != -DBL_MAX && values[i] >= values[i - 1] && values[i] >= values[i + 1] &&
          (values[i] > values[i - 1] || values[i] > values[i + 1])) {
        datamunge_algorithms_GoldenRun run;
        if ((st = datamunge_algorithms_golden_section_run(consider_dispersion, &state, grid[i - 1], grid[i + 1], 1e-8,
                                                          80, &run)) != DATAMUNGE_OK)
          goto done;
      }
  }
  {
    const long double fixed_power = power;
    const long double ahead = likelihood(pr, result->eta, result->log_phi + .01L, fixed_power);
    const long double behind = likelihood(pr, result->eta, result->log_phi - .01L, fixed_power);
    result->bracketed = isfinite(ahead) && isfinite(behind) && result->value >= ahead && result->value >= behind;
  }
done:
  datamunge_free(grid);
  datamunge_free(values);
  return st;
}

/** @brief Conditional or joint covariance in public coordinates; *out_size is 0 when the
 *         information is not usable. */
static datamunge_status covariance(Problem* pr, const Profile* fit, const long double* scales, long double weight_sum,
                                   bool joint_power, double** out, size_t* out_size) {
  const size_t p = pr->p, d = p + 1 + (size_t)joint_power;
  const long double phi = expl(fit->log_phi);
  const long double power = fit->power;
  *out = NULL;
  *out_size = 0;
  datamunge_status st = DATAMUNGE_OK;
  long double* hessian = (long double*)datamunge_calloc(d * d, sizeof(long double));
  long double* sc = (long double*)datamunge_alloc(p * sizeof(long double));
  long double* in = (long double*)datamunge_alloc(p * p * sizeof(long double));
  long double* normalization = (long double*)datamunge_calloc(d, sizeof(long double));
  long double* corr = (long double*)datamunge_calloc(d * d, sizeof(long double));
  long double* L = (long double*)datamunge_calloc(d * d, sizeof(long double));
  long double* ident = (long double*)datamunge_alloc(d * d * sizeof(long double));
  long double* inverse = (long double*)datamunge_alloc(d * d * sizeof(long double));
  long double* scale = (long double*)datamunge_alloc(d * sizeof(long double));
  double* result = NULL;
  if (!hessian || !sc || !in || !normalization || !corr || !L || !ident || !inverse || !scale) {
    st = no_memory();
    goto done;
  }
#define H(i, j) hessian[(i) * d + (j)]
  {
    long double value = 0;
    int ok = 0;
    if ((st = evaluate_mean(pr, fit->beta, power, &value, sc, in, &ok)) != DATAMUNGE_OK) goto done;
    for (size_t j = 0; j < p; ++j)
      for (size_t k = 0; k <= j; ++k) H(j, k) = (ok ? in[j * p + k] : 0) / phi;
  }
  for (size_t i = 0; i < pr->n; ++i) {
    const long double eta = fit->eta[i];
    const long double mean_power = expl((2 - power) * eta);
    const long double score =
        pr->response[i] == 0 ? -mean_power : mean_power * expm1l(pr->log_response[i] - eta);
    for (size_t j = 0; j < p; ++j) {
      const long double entry = pr->weights[i] * pr->x[i * p + j] * score / phi;
      H(p, j) += entry;
      if (joint_power) H(p + 1, j) += eta * entry;
    }
  }
  {
    const long double delta = .0002L;
    const long double m1 = power - 1, m2 = 2 - power;
    const long double inner = (m2 < m1 ? m2 : m1) / 8;
    const long double power_delta = inner < delta ? inner : delta;
#define AT_(v, u) likelihood(pr, fit->eta, fit->log_phi + (v), power + (u))
#define CURV(F, h) \
  (((F(2 * (h)) - fit->value) + (F(-2 * (h)) - fit->value) - 16 * ((F(h) - fit->value) + (F(-(h)) - fit->value))) / \
   (12 * (h) * (h)))
#define FV(v) AT_(v, 0)
#define FU(u) AT_(0, u)
    H(p, p) = CURV(FV, delta);
    if (joint_power) {
      H(p + 1, p + 1) = CURV(FU, power_delta);
      H(p + 1, p) = ((AT_(delta, -power_delta) - AT_(delta, power_delta)) -
                     (AT_(-delta, -power_delta) - AT_(-delta, power_delta))) /
                    (4 * delta * power_delta);
    }
#undef FU
#undef FV
#undef CURV
#undef AT_
  }
  for (size_t j = 0; j < d; ++j) {
    if (!(H(j, j) > 0) || !isfinite(H(j, j))) goto done;
    normalization[j] = sqrtl(H(j, j));
    corr[j * d + j] = 1;
    for (size_t k = 0; k < j; ++k) {
      corr[j * d + k] = H(j, k) / normalization[j] / normalization[k];
      if (!isfinite(corr[j * d + k])) goto done;
    }
  }
#undef H
  {
    int ok = 0;
    if ((st = datamunge_linalg_cholesky_ld(datamunge_cmat_ld_of(corr, d, d), datamunge_mat_ld_of(L, d, d), &ok)) !=
        DATAMUNGE_OK)
      goto done;
    if (!ok) goto done;
    datamunge_linalg_dense_set_identity_ld(datamunge_mat_ld_of(ident, d, d));
    if ((st = datamunge_linalg_CholeskyDecomposition_solve_matrix_ld(datamunge_cmat_ld_of(L, d, d), ok,
                                                                     datamunge_cmat_ld_of(ident, d, d),
                                                                     datamunge_mat_ld_of(inverse, d, d))) != DATAMUNGE_OK)
      goto done;
  }
  for (size_t j = 0; j < d; ++j) scale[j] = 1;
  for (size_t j = 0; j < p; ++j) scale[j] = 1 / scales[j];
  scale[p] = phi;
  result = (double*)datamunge_alloc(d * d * sizeof(double));
  if (!result) {
    st = no_memory();
    goto done;
  }
  for (size_t j = 0; j < d; ++j)
    for (size_t k = 0; k <= j; ++k) {
      double v = 0;
      if ((st = output(inverse[j * d + k] * (scale[j] / normalization[j]) * (scale[k] / normalization[k]) / weight_sum,
                       &v)) != DATAMUNGE_OK)
        goto done;
      result[j * d + k] = result[k * d + j] = v;
    }
  *out = result;
  *out_size = d;
  result = NULL;
done:
  datamunge_free(result);
  datamunge_free(hessian);
  datamunge_free(sc);
  datamunge_free(in);
  datamunge_free(normalization);
  datamunge_free(corr);
  datamunge_free(L);
  datamunge_free(ident);
  datamunge_free(inverse);
  datamunge_free(scale);
  return st;
}

datamunge_stats_TweedieRegressionOptions datamunge_stats_TweedieRegressionOptions_default(void) {
  datamunge_stats_TweedieRegressionOptions o;
  memset(&o, 0, sizeof o);
  o.minimum_power = 1.01;
  o.maximum_power = 1.99;
  return o;
}

void datamunge_stats_TweedieRegressionResult_clear(datamunge_stats_TweedieRegressionResult* result) {
  if (!result) return;
  datamunge_free(result->coefficients);
  datamunge_free(result->fitted_mean);
  datamunge_free(result->covariance);
  datamunge_free(result->profile);
  memset(result, 0, sizeof *result);
}

datamunge_status datamunge_stats_tweedie_regression_predict(const double* coefficients, size_t n_coefficients,
                                                            datamunge_cmat_f64 design, const double* offset,
                                                            size_t offset_size, double* out) {
  int ok = !(design.cols != n_coefficients || (offset_size != 0 && offset_size != design.rows));
  for (size_t i = 0; i < design.rows && ok; ++i)
    for (size_t j = 0; j < design.cols && ok; ++j) ok = isfinite(AT(design, i, j));
  for (size_t j = 0; j < n_coefficients && ok; ++j) ok = isfinite(coefficients[j]);
  for (size_t i = 0; i < offset_size && ok; ++i) ok = isfinite(offset[i]);
  if (!ok) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Tweedie regression: incompatible prediction inputs");
  for (size_t i = 0; i < design.rows; ++i) {
    long double eta = offset_size == 0 ? 0 : offset[i];
    for (size_t j = 0; j < design.cols; ++j) {
      const long double predictor = AT(design, i, j);
      const long double coefficient = coefficients[j];
      eta = fmal(predictor, coefficient, eta);
    }
    DATAMUNGE_TRY(output(expl(eta), &out[i]));
    if (!(out[i] > 0)) return datamunge_error(DATAMUNGE_OVERFLOW, "Tweedie regression: predicted mean rounds to zero");
  }
  return DATAMUNGE_OK;
}

/** @brief State of the power profile. */
typedef struct PowerState {
  Problem* pr;
  const long double* start;
  long double weight_sum;
  Profile* best;
  Profile* trial;
  datamunge_stats_TweedieProfilePoint* points;
  size_t n_points;
} PowerState;

static datamunge_status consider_power_value(PowerState* s, double power, bool save, double* out) {
  DATAMUNGE_TRY(at_power(s->pr, s->start, power, s->trial));
  const long double value = s->trial->value;
  if (save && isfinite(value)) {
    datamunge_stats_TweedieProfilePoint pt;
    pt.power = power;
    DATAMUNGE_TRY(output(expl(s->trial->log_phi), &pt.dispersion));
    DATAMUNGE_TRY(output(s->weight_sum * value, &pt.log_likelihood));
    s->points[s->n_points++] = pt;
  }
  if (value > s->best->value) {
    Profile* t = s->best;
    s->best = s->trial;
    s->trial = t;
  }
  *out = (double)ld_max(value, -(long double)DBL_MAX);
  return DATAMUNGE_OK;
}

static datamunge_status consider_power(void* context, double power, double* out) {
  return consider_power_value((PowerState*)context, power, false, out);
}

static int compare_points(const void* a, const void* b) {
  const double x = ((const datamunge_stats_TweedieProfilePoint*)a)->power;
  const double y = ((const datamunge_stats_TweedieProfilePoint*)b)->power;
  return (x > y) - (x < y);
}

datamunge_status datamunge_stats_tweedie_regression(datamunge_cmat_f64 design, const double* response,
                                                    size_t n_response,
                                                    const datamunge_stats_TweedieRegressionOptions* options,
                                                    datamunge_stats_TweedieRegressionResult* out) {
  const datamunge_stats_TweedieRegressionOptions opt =
      options ? *options : datamunge_stats_TweedieRegressionOptions_default();
  const size_t n = design.rows, d = design.cols;
  int valid = !(d == 0 || n <= d || n_response != n ||
                !(opt.minimum_power > 1 && opt.minimum_power <= opt.maximum_power && opt.maximum_power < 2) ||
                (opt.offset_size != 0 && opt.offset_size != n) || (opt.weights_size != 0 && opt.weights_size != n));
  for (size_t i = 0; i < n && valid; ++i)
    for (size_t j = 0; j < d && valid; ++j) valid = isfinite(AT(design, i, j));
  for (size_t i = 0; i < opt.offset_size && valid; ++i) valid = isfinite(opt.offset[i]);
  for (size_t i = 0; i < n_response && valid; ++i) valid = response[i] >= 0 && isfinite(response[i]);
  if (valid) {
    int all_zero = 1;
    for (size_t i = 0; i < n_response && all_zero; ++i) all_zero = response[i] == 0;
    valid = !all_zero;
  }
  for (size_t i = 0; i < opt.weights_size && valid; ++i) valid = opt.weights[i] > 0 && isfinite(opt.weights[i]);
  if (!valid) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Tweedie regression: invalid response, design, or options");
  if (d > SIZE_MAX - 2 || d + 2 > SIZE_MAX / (d + 2))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Tweedie regression: coefficient matrix exceeds capacity");

  datamunge_status st = DATAMUNGE_OK;
  datamunge_stats_TweedieRegressionResult result;
  memset(&result, 0, sizeof result);
  Problem pr;
  memset(&pr, 0, sizeof pr);
  Profile profiles[2];
  memset(profiles, 0, sizeof profiles);
  PowerState ps;
  memset(&ps, 0, sizeof ps);
  long double *x = NULL, *log_response = NULL, *offset = NULL, *weights = NULL, *scales = NULL, *U = NULL, *s = NULL,
              *V = NULL, *rough = NULL, *start = NULL;
  double *grid = NULL, *values = NULL;

  x = (long double*)datamunge_alloc(n * d * sizeof(long double));
  log_response = (long double*)datamunge_calloc(n, sizeof(long double));
  offset = (long double*)datamunge_calloc(n, sizeof(long double));
  weights = (long double*)datamunge_alloc(n * sizeof(long double));
  scales = (long double*)datamunge_calloc(d, sizeof(long double));
  if (!x || !log_response || !offset || !weights || !scales) {
    st = no_memory();
    goto done;
  }
  for (size_t i = 0; i < n; ++i) weights[i] = 1;
  for (size_t j = 0; j < d; ++j) {
    for (size_t i = 0; i < n; ++i) scales[j] = ld_max(scales[j], fabsl((long double)AT(design, i, j)));
    if (scales[j] == 0) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Tweedie regression: zero design column");
      goto done;
    }
    for (size_t i = 0; i < n; ++i) x[i * d + j] = AT(design, i, j) / scales[j];
  }
  U = (long double*)datamunge_calloc(n * d, sizeof(long double));
  s = (long double*)datamunge_calloc(d, sizeof(long double));
  V = (long double*)datamunge_calloc(d * d, sizeof(long double));
  rough = (long double*)datamunge_alloc(n * sizeof(long double));
  start = (long double*)datamunge_calloc(d, sizeof(long double));
  if (!U || !s || !V || !rough || !start) {
    st = no_memory();
    goto done;
  }
  {
    datamunge_linalg_SVDInfo info = {0, 0, 0};
    if ((st = datamunge_linalg_svd_ld(datamunge_cmat_ld_of(x, n, d), 0.0L, 60, datamunge_mat_ld_of(U, n, d), s,
                                      datamunge_mat_ld_of(V, d, d), &info)) != DATAMUNGE_OK)
      goto done;
    if (!info.converged || datamunge_linalg_SVDDecomposition_rank_ld(s, d, n, d, -1.0L) != d) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Tweedie regression: rank-deficient design");
      goto done;
    }
  }
  for (size_t i = 0; i < opt.offset_size; ++i) offset[i] = opt.offset[i];
  for (size_t i = 0; i < opt.weights_size; ++i) weights[i] = opt.weights[i];
  long double weight_sum = 0.0L;
  for (size_t i = 0; i < n; ++i) weight_sum = weight_sum + weights[i];
  if (!isfinite(weight_sum)) {
    st = datamunge_error(DATAMUNGE_OVERFLOW, "Tweedie regression: weight sum exceeds the working range");
    goto done;
  }
  {
    long double mean = 0;
    for (size_t i = 0; i < n; ++i) {
      weights[i] /= weight_sum;
      log_response[i] = response[i] > 0 ? logl((long double)response[i]) : 0;
      mean += weights[i] * response[i];
    }
    for (size_t i = 0; i < n; ++i) rough[i] = logl(response[i] + .1L * mean) - offset[i];
  }
  if ((st = datamunge_linalg_SVDDecomposition_solve_ld(datamunge_cmat_ld_of(U, n, d), s, datamunge_cmat_ld_of(V, d, d),
                                                       -1.0L, datamunge_cvec_ld_of(rough, n),
                                                       datamunge_vec_ld_of(start, d))) != DATAMUNGE_OK)
    goto done;
  pr.x = x, pr.response = response, pr.log_response = log_response, pr.offset = offset, pr.weights = weights;
  pr.n = n, pr.p = d;
  pr.linear = (long double*)datamunge_alloc(n * sizeof(long double));
  for (int sl = 0; sl < 2; ++sl) {
    pr.score[sl] = (long double*)datamunge_alloc(d * sizeof(long double));
    pr.info[sl] = (long double*)datamunge_alloc(d * d * sizeof(long double));
    profiles[sl].beta = (long double*)datamunge_alloc(d * sizeof(long double));
    profiles[sl].eta = (long double*)datamunge_alloc(n * sizeof(long double));
    profiles[sl].value = -(long double)INFINITY;
  }
  if (!pr.linear || !pr.score[0] || !pr.score[1] || !pr.info[0] || !pr.info[1] || !profiles[0].beta ||
      !profiles[1].beta || !profiles[0].eta || !profiles[1].eta) {
    st = no_memory();
    goto done;
  }
  const bool fixed = opt.minimum_power == opt.maximum_power;
  const int intervals = fixed ? 0 : 32;
  ps.pr = &pr, ps.start = start, ps.weight_sum = weight_sum, ps.best = &profiles[0], ps.trial = &profiles[1];
  ps.points = (datamunge_stats_TweedieProfilePoint*)datamunge_alloc((size_t)(intervals + 2) *
                                                                    sizeof(datamunge_stats_TweedieProfilePoint));
  grid = (double*)datamunge_alloc((size_t)(intervals + 1) * sizeof(double));
  values = (double*)datamunge_alloc((size_t)(intervals + 1) * sizeof(double));
  if (!ps.points || !grid || !values) {
    st = no_memory();
    goto done;
  }
  for (int i = 0; i <= intervals; ++i) {
    const double phase = fixed ? 0. : 3.14159265358979323846 * i / intervals;
    const double fraction = .5 * (1 - cos(phase));
    grid[i] = lerp_f64(opt.minimum_power, opt.maximum_power, fraction);
    if ((st = consider_power_value(&ps, grid[i], true, &values[i])) != DATAMUNGE_OK) goto done;
  }
  for (int i = 0; i <= intervals && !fixed; ++i) {
    const int left = 0 < i - 1 ? i - 1 : 0, right = i + 1 < intervals ? i + 1 : intervals;
    if (values[i] != -DBL_MAX && values[i] >= values[left] && values[i] >= values[right] &&
        (values[i] > values[left] || values[i] > values[right])) {
      datamunge_algorithms_GoldenRun run;
      if ((st = datamunge_algorithms_golden_section_run(consider_power, &ps, grid[left], grid[right], 1e-8, 80, &run)) !=
          DATAMUNGE_OK)
        goto done;
    }
  }
  const Profile* best = ps.best;
  if (!best->has_beta) {
    st = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "Tweedie regression: no usable finite profile point");
    goto done;
  }
  {
    const double span = (opt.maximum_power - opt.minimum_power) / 16;
    const double power_tolerance = span < 1e-8 ? span : 1e-8;
    const double lo_gap = best->power - opt.minimum_power, hi_gap = opt.maximum_power - best->power;
    const bool boundary = !fixed && (hi_gap < lo_gap ? hi_gap : lo_gap) <= power_tolerance;
    if ((st = output(expl(best->log_phi), &result.dispersion)) != DATAMUNGE_OK) goto done;
    result.power = best->power;
    if ((st = output(weight_sum * best->value, &result.log_likelihood)) != DATAMUNGE_OK) goto done;
    result.status = DATAMUNGE_STATS_TWEEDIE_NUMERICAL_FAILURE;
    if (!(result.dispersion > 0)) {
      st = datamunge_error(DATAMUNGE_OVERFLOW, "Tweedie regression: dispersion rounds to zero");
      goto done;
    }
    if (best->bracketed) {
      if ((st = covariance(&pr, best, scales, weight_sum, !fixed && !boundary, &result.covariance,
                           &result.covariance_size)) != DATAMUNGE_OK)
        goto done;
      if (result.covariance_size > 0)
        result.status = boundary ? DATAMUNGE_STATS_TWEEDIE_POWER_BOUNDARY : DATAMUNGE_STATS_TWEEDIE_CONVERGED;
    }
  }
  result.p = d;
  result.n = n;
  result.coefficients = (double*)datamunge_alloc(d * sizeof(double));
  result.fitted_mean = (double*)datamunge_alloc(n * sizeof(double));
  if (!result.coefficients || !result.fitted_mean) {
    st = no_memory();
    goto done;
  }
  for (size_t j = 0; j < d; ++j)
    if ((st = output(best->beta[j] / scales[j], &result.coefficients[j])) != DATAMUNGE_OK) goto done;
  if ((st = datamunge_stats_tweedie_regression_predict(result.coefficients, d, design, opt.offset, opt.offset_size,
                                                       result.fitted_mean)) != DATAMUNGE_OK)
    goto done;
  {
    bool present = false;
    for (size_t i = 0; i < ps.n_points && !present; ++i) present = ps.points[i].power == result.power;
    if (!present) {
      datamunge_stats_TweedieProfilePoint pt = {result.power, result.dispersion, result.log_likelihood};
      ps.points[ps.n_points++] = pt;
    }
    qsort(ps.points, ps.n_points, sizeof *ps.points, compare_points);
    result.profile = ps.points;
    result.profile_size = ps.n_points;
    ps.points = NULL;
  }
  *out = result;
  memset(&result, 0, sizeof result);
done:
  datamunge_stats_TweedieRegressionResult_clear(&result);
  datamunge_free(ps.points);
  datamunge_free(grid);
  datamunge_free(values);
  datamunge_free(pr.linear);
  for (int sl = 0; sl < 2; ++sl) {
    datamunge_free(pr.score[sl]);
    datamunge_free(pr.info[sl]);
    datamunge_free(profiles[sl].beta);
    datamunge_free(profiles[sl].eta);
  }
  datamunge_free(x);
  datamunge_free(log_response);
  datamunge_free(offset);
  datamunge_free(weights);
  datamunge_free(scales);
  datamunge_free(U);
  datamunge_free(s);
  datamunge_free(V);
  datamunge_free(rough);
  datamunge_free(start);
  return st;
}
