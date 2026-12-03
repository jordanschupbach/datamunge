/** @file importance_sampling.c
 *  @brief Gaussian-proposal importance sampling with Cholesky draws and stabilized weights. */
#include <datamunge/bayes/importance_sampling.h>
#include <datamunge/base/alloc.h>
#include <datamunge/base/view.h>
#include <datamunge/linalg/decompositions.h>
#include <datamunge/random/random.h>

#include <math.h>
#include <stdint.h>
#include <string.h>

/** @brief Covariance shape error. */
#define SHAPE_MESSAGE "ImportanceSampling::sample: proposal_covariance must be d x d, matching proposal_mean"

/** @brief 2 pi. */
static const double kTwoPi = 6.283185307179586476925286766559;

datamunge_bayes_ImportanceSamplingOptions datamunge_bayes_ImportanceSamplingOptions_default(void) {
  datamunge_bayes_ImportanceSamplingOptions o;
  o.num_samples = 1000;
  o.seed = 42;
  return o;
}

void datamunge_bayes_ImportanceSamplingResult_free(datamunge_bayes_ImportanceSamplingResult* r) {
  if (!r) return;
  datamunge_free(r->samples);
  datamunge_free(r->normalized_weights);
  memset(r, 0, sizeof *r);
}

static datamunge_status no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "ImportanceSampling::sample: out of memory");
}

datamunge_status datamunge_bayes_importance_sample(const datamunge_bayes_ImportanceSamplingOptions* options,
                                                   datamunge_optim_ArbitraryFunction log_target,
                                                   const double* proposal_mean, size_t d,
                                                   const double* const* covariance_rows,
                                                   const size_t* covariance_sizes, size_t covariance_count,
                                                   datamunge_bayes_ImportanceSamplingResult* out) {
  const datamunge_bayes_ImportanceSamplingOptions defaults = datamunge_bayes_ImportanceSamplingOptions_default();
  const datamunge_bayes_ImportanceSamplingOptions* o = options ? options : &defaults;

  const size_t n = o->num_samples;
  double *cov = NULL, *L = NULL, *z = NULL, *log_weights = NULL, log_det_cov = 0, log_norm_const, max_lw = -INFINITY,
         sum_exp = 0, sum_sq = 0;
  size_t i, j, k, s;
  int ok = 0;
  datamunge_random_MersenneTwister64 engine;
  datamunge_random_Source rng;
  datamunge_bayes_ImportanceSamplingResult result;
  datamunge_status status = DATAMUNGE_OK;
  memset(out, 0, sizeof *out);
  memset(&result, 0, sizeof result);
  if (covariance_count != d) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, SHAPE_MESSAGE);
  if (d > SIZE_MAX / sizeof(double) / (2 * d + 2)) return no_memory();
  cov = (double*)datamunge_calloc(2 * d * d + d + 1, sizeof(double));
  if (!cov) return no_memory();
  L = cov + d * d;
  z = L + d * d;
  for (i = 0; i < d; ++i) {
    if (covariance_sizes[i] != d) {
      datamunge_free(cov);
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, SHAPE_MESSAGE);
    }
    for (j = 0; j < d; ++j) cov[i * d + j] = covariance_rows[i][j];
  }
  status = datamunge_linalg_cholesky_f64(datamunge_cmat_f64_of(cov, d, d), datamunge_mat_f64_of(L, d, d), &ok);
  if (status == DATAMUNGE_OK && !ok)
    status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                             "ImportanceSampling::sample: proposal_covariance is not positive definite");
  if (status != DATAMUNGE_OK) {
    datamunge_free(cov);
    return status;
  }
  for (i = 0; i < d; ++i) log_det_cov += 2.0 * log(L[i * d + i]);
  log_norm_const = -0.5 * (double)d * log(kTwoPi) - 0.5 * log_det_cov;
  datamunge_random_MersenneTwister64_seed(&engine, o->seed);
  rng = datamunge_random_MersenneTwister64_source(&engine);

  if (n > SIZE_MAX / sizeof(double) / (d + 3)) {
    datamunge_free(cov);
    return no_memory();
  }
  result.samples = (double*)datamunge_alloc((n * d != 0 ? n * d : 1) * sizeof(double));
  result.normalized_weights = (double*)datamunge_alloc((n != 0 ? n : 1) * sizeof(double));
  log_weights = (double*)datamunge_alloc((n != 0 ? n : 1) * sizeof(double));
  if (!result.samples || !result.normalized_weights || !log_weights) {
    status = no_memory();
    goto done;
  }
  result.sample_count = n;
  result.dim = d;
  for (s = 0; s < n; ++s) {
    double* x = result.samples + s * d;
    double quad = 0.0, target = 0;
    for (i = 0; i < d; ++i)
      if ((status = datamunge_random_normal(&rng, &z[i])) != DATAMUNGE_OK) goto done;
    for (i = 0; i < d; ++i) {
      double v = proposal_mean[i];
      for (k = 0; k <= i; ++k) v += L[i * d + k] * z[k];
      x[i] = v;
    }
    for (i = 0; i < d; ++i) quad += z[i] * z[i];
    if ((status = log_target.evaluate(log_target.self, x, d, &target)) != DATAMUNGE_OK) goto done;
    log_weights[s] = target - (log_norm_const - 0.5 * quad);
  }
  for (s = 0; s < n; ++s) max_lw = max_lw < log_weights[s] ? log_weights[s] : max_lw;
  for (s = 0; s < n; ++s) {
    log_weights[s] = exp(log_weights[s] - max_lw);
    sum_exp += log_weights[s];
  }
  for (s = 0; s < n; ++s) {
    result.normalized_weights[s] = log_weights[s] / sum_exp;
    sum_sq += result.normalized_weights[s] * result.normalized_weights[s];
  }
  result.effective_sample_size = 1.0 / sum_sq;
  result.log_evidence = max_lw + log(sum_exp) - log((double)n);
done:
  datamunge_free(log_weights);
  datamunge_free(cov);
  if (status != DATAMUNGE_OK) {
    datamunge_bayes_ImportanceSamplingResult_free(&result);
    return status;
  }
  *out = result;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_bayes_gaussian_importance_efficiency(double scale, int dimension, double* out) {
  double k2;
  if (!(scale > 0.0) || dimension < 1)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "gaussian_importance_efficiency: scale and dimension must be positive");
  k2 = scale * scale;
  if (k2 <= 0.5) {
    *out = 0.0;
    return DATAMUNGE_OK;
  }
  *out = pow(sqrt(2.0 * k2 - 1.0) / k2, dimension);
  return DATAMUNGE_OK;
}
