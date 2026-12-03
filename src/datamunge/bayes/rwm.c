/** @file rwm.c
 *  @brief Random-walk Metropolis with optional adaptive proposal covariance (see rwm.h).
 */
#include <datamunge/bayes/detail/dual_averaging.h>
#include <datamunge/bayes/rwm.h>
#include <datamunge/base/alloc.h>
#include <datamunge/random/random.h>

#include <math.h>
#include <stdint.h>
#include <string.h>

void datamunge_bayes_RWMResult_free(datamunge_bayes_RWMResult* r) {
  if (!r) return;
  datamunge_free(r->samples);
  datamunge_free(r->proposal_covariance);
  memset(r, 0, sizeof *r);
}

static datamunge_status no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "RandomWalkMetropolis: out of memory");
}

/* Shrunk sample covariance of n draws (row-major n x d) into cov (d x d). */
static void regularized_covariance(const double* draws, size_t n, size_t d, double* mean, double* cov) {
  for (size_t j = 0; j < d; ++j) mean[j] = 0.0;
  for (size_t r = 0; r < n; ++r)
    for (size_t j = 0; j < d; ++j) mean[j] += draws[r * d + j] / (double)n;
  for (size_t i = 0; i < d * d; ++i) cov[i] = 0.0;
  for (size_t r = 0; r < n; ++r) {
    const double* x = draws + r * d;
    for (size_t i = 0; i < d; ++i)
      for (size_t j = 0; j < d; ++j) cov[i * d + j] += (x[i] - mean[i]) * (x[j] - mean[j]);
  }
  const double nn = (double)n;
  for (size_t i = 0; i < d; ++i)
    for (size_t j = 0; j < d; ++j) {
      cov[i * d + j] = cov[i * d + j] / (nn - 1.0) * nn / (nn + 5.0);
      if (i == j) cov[i * d + j] += 1e-3 * 5.0 / (nn + 5.0);
    }
}

static datamunge_status cholesky_lower(const double* a, size_t d, double* l) {
  for (size_t i = 0; i < d * d; ++i) l[i] = 0.0;
  for (size_t i = 0; i < d; ++i)
    for (size_t j = 0; j <= i; ++j) {
      double sum = a[i * d + j];
      for (size_t k = 0; k < j; ++k) sum -= l[i * d + k] * l[j * d + k];
      if (i == j) {
        if (!(sum > 0.0))
          return datamunge_error(DATAMUNGE_RUNTIME_ERROR,
                                 "RandomWalkMetropolis: adapted covariance is not positive definite");
        l[i * d + i] = sqrt(sum);
      } else {
        l[i * d + j] = sum / l[j * d + j];
      }
    }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_bayes_rwm_sample(const datamunge_bayes_RWMOptions* options,
                                            datamunge_optim_ArbitraryFunction f, const double* initial_params,
                                            size_t d, datamunge_bayes_RWMResult* out) {
  memset(out, 0, sizeof *out);
  const datamunge_bayes_RWMOptions o = *options;
  const bool shaped = o.adapt_covariance && o.num_warmup >= 8;
  const size_t switch_at = o.num_warmup / 2;
  const size_t window_rows = shaped ? switch_at - switch_at / 2 : 0;
  const size_t n = d ? d : 1;
  if (n > SIZE_MAX / (6 * sizeof(double)) || n > SIZE_MAX / sizeof(double) / n ||
      (d && (o.num_samples > SIZE_MAX / sizeof(double) / d || window_rows > SIZE_MAX / sizeof(double) / d)))
    return no_memory();
  double* work = datamunge_alloc(5 * n * sizeof(double));
  double* chol = shaped && d ? datamunge_alloc(d * d * sizeof(double)) : NULL;
  double* window = shaped && d ? datamunge_alloc(window_rows * d * sizeof(double)) : NULL;
  out->samples = d && o.num_samples ? datamunge_alloc(o.num_samples * d * sizeof(double)) : NULL;
  datamunge_status st = DATAMUNGE_OK;
  if (!work || (shaped && d && (!chol || !window)) || (d && o.num_samples && !out->samples)) {
    st = no_memory();
    goto done;
  }
  out->dim = d;
  double *x = work, *proposal = work + n, *z = work + 2 * n, *mean = work + 3 * n;
  if (d) memcpy(x, initial_params, d * sizeof(double));
  datamunge_random_MersenneTwister64 engine;
  datamunge_random_MersenneTwister64_seed(&engine, o.seed);
  datamunge_random_Source rng = datamunge_random_MersenneTwister64_source(&engine);
  double log_p_x = 0;
  if ((st = f.evaluate(f.self, x, d, &log_p_x)) != DATAMUNGE_OK) goto done;
  datamunge_bayes_DualAveraging adaptation;
  datamunge_bayes_DualAveraging_init(&adaptation, o.initial_step_size, o.target_accept_rate);
  double step_size = o.initial_step_size;
  bool use_chol = false;
  size_t window_count = 0, accepted = 0;
  const size_t total_iters = o.num_warmup + o.num_samples;
  for (size_t iter = 0; iter < total_iters; ++iter) {
    if (shaped && iter == switch_at) {
      out->proposal_covariance = datamunge_alloc(n * n * sizeof(double));
      if (!out->proposal_covariance) {
        st = no_memory();
        goto done;
      }
      regularized_covariance(window, window_count, d, mean, out->proposal_covariance);
      if ((st = cholesky_lower(out->proposal_covariance, d, chol)) != DATAMUNGE_OK) goto done;
      use_chol = d > 0;
      step_size = 2.38 / sqrt((double)d);
      datamunge_bayes_DualAveraging_init(&adaptation, step_size, o.target_accept_rate);
    }
    if (!use_chol) {
      for (size_t j = 0; j < d; ++j) {
        double e = 0;
        if ((st = datamunge_random_normal(&rng, &e)) != DATAMUNGE_OK) goto done;
        proposal[j] = x[j] + step_size * e;
      }
    } else {
      for (size_t j = 0; j < d; ++j)
        if ((st = datamunge_random_normal(&rng, &z[j])) != DATAMUNGE_OK) goto done;
      for (size_t i = 0; i < d; ++i) {
        double shift = 0.0;
        for (size_t k = 0; k <= i; ++k) shift += chol[i * d + k] * z[k];
        proposal[i] = x[i] + step_size * shift;
      }
    }
    double log_p_proposal = 0, u = 0;
    if ((st = f.evaluate(f.self, proposal, d, &log_p_proposal)) != DATAMUNGE_OK) goto done;
    const double e = exp(log_p_proposal - log_p_x);
    const double accept_prob = e < 1.0 ? e : 1.0;
    if ((st = datamunge_random_uniform01(&rng, &u)) != DATAMUNGE_OK) goto done;
    if (u < accept_prob) {
      if (d) memcpy(x, proposal, d * sizeof(double));
      log_p_x = log_p_proposal;
      ++accepted;
    }
    if (shaped && iter >= switch_at / 2 && iter < switch_at) {
      if (d) memcpy(window + window_count * d, x, d * sizeof(double));
      ++window_count;
    }
    if (iter < o.num_warmup) {
      datamunge_bayes_DualAveraging_update(&adaptation, accept_prob);
      step_size = adaptation.step_size;
      if (iter + 1 == o.num_warmup) step_size = datamunge_bayes_DualAveraging_finalized_step_size(&adaptation);
    } else {
      if (d) memcpy(out->samples + out->sample_count * d, x, d * sizeof(double));
      ++out->sample_count;
    }
  }
  out->accept_rate = (double)accepted / (double)total_iters;
  out->final_step_size = step_size;
done:
  datamunge_free(work);
  datamunge_free(chol);
  datamunge_free(window);
  if (st != DATAMUNGE_OK) datamunge_bayes_RWMResult_free(out);
  return st;
}
