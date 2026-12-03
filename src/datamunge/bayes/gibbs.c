/** @file gibbs.c
 *  @brief Metropolis-within-Gibbs sampler (see gibbs.h).
 */
#include <datamunge/bayes/detail/dual_averaging.h>
#include <datamunge/bayes/gibbs.h>
#include <datamunge/base/alloc.h>
#include <datamunge/random/random.h>

#include <math.h>
#include <stdint.h>
#include <string.h>

void datamunge_bayes_GibbsResult_free(datamunge_bayes_GibbsResult* r) {
  if (!r) return;
  datamunge_free(r->samples);
  datamunge_free(r->accept_rates);
  datamunge_free(r->final_step_sizes);
  memset(r, 0, sizeof *r);
}

datamunge_status datamunge_bayes_gibbs_sample(const datamunge_bayes_GibbsOptions* options,
                                              datamunge_optim_ArbitraryFunction f, const double* initial_params,
                                              size_t d, datamunge_bayes_GibbsResult* out) {
  memset(out, 0, sizeof *out);
  const datamunge_bayes_GibbsOptions o = *options;
  if (!(o.initial_step_size_count == d || (o.initial_step_size_count == 1 && d > 1)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GibbsSampler::sample: initial_step_sizes must have length 1 "
                                                       "or match initial_params's length");
  const size_t n = d ? d : 1;
  if (n > SIZE_MAX / (4 * sizeof(double)) || (d && o.num_samples > SIZE_MAX / sizeof(double) / d))
    return datamunge_error(DATAMUNGE_NO_MEMORY, "GibbsSampler::sample: out of memory");
  double* work = datamunge_alloc(4 * n * sizeof(double));
  datamunge_bayes_DualAveraging* adaptations = datamunge_alloc(n * sizeof *adaptations);
  out->accept_rates = datamunge_alloc(n * sizeof(double));
  out->final_step_sizes = datamunge_alloc(n * sizeof(double));
  out->samples = d && o.num_samples ? datamunge_alloc(o.num_samples * d * sizeof(double)) : NULL;
  datamunge_status st = DATAMUNGE_OK;
  if (!work || !adaptations || !out->accept_rates || !out->final_step_sizes || (d && o.num_samples && !out->samples)) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "GibbsSampler::sample: out of memory");
    goto done;
  }
  out->dim = d;
  double *step_sizes = work, *x = work + n, *proposal = work + 2 * n, *accept_counts = work + 3 * n;
  for (size_t j = 0; j < d; ++j) {
    step_sizes[j] = o.initial_step_size_count == 1 ? o.initial_step_sizes[0] : o.initial_step_sizes[j];
    x[j] = initial_params[j];
    accept_counts[j] = 0.0;
  }
  datamunge_random_MersenneTwister64 engine;
  datamunge_random_MersenneTwister64_seed(&engine, o.seed);
  datamunge_random_Source rng = datamunge_random_MersenneTwister64_source(&engine);
  double log_p_x = 0;
  if ((st = f.evaluate(f.self, x, d, &log_p_x)) != DATAMUNGE_OK) goto done;
  for (size_t j = 0; j < d; ++j) datamunge_bayes_DualAveraging_init(&adaptations[j], step_sizes[j], o.target_accept_rate);
  const size_t total_iters = o.num_warmup + o.num_samples;
  for (size_t iter = 0; iter < total_iters; ++iter) {
    for (size_t j = 0; j < d; ++j) {
      memcpy(proposal, x, d * sizeof(double));
      double z = 0, u = 0, log_p_proposal = 0;
      if ((st = datamunge_random_normal(&rng, &z)) != DATAMUNGE_OK) goto done;
      proposal[j] = x[j] + step_sizes[j] * z;
      if ((st = f.evaluate(f.self, proposal, d, &log_p_proposal)) != DATAMUNGE_OK) goto done;
      const double e = exp(log_p_proposal - log_p_x);
      const double accept_prob = e < 1.0 ? e : 1.0;
      if ((st = datamunge_random_uniform01(&rng, &u)) != DATAMUNGE_OK) goto done;
      if (u < accept_prob) {
        memcpy(x, proposal, d * sizeof(double));
        log_p_x = log_p_proposal;
        accept_counts[j] += 1.0;
      }
      if (iter < o.num_warmup) {
        datamunge_bayes_DualAveraging_update(&adaptations[j], accept_prob);
        step_sizes[j] = adaptations[j].step_size;
        if (iter + 1 == o.num_warmup) step_sizes[j] = datamunge_bayes_DualAveraging_finalized_step_size(&adaptations[j]);
      }
    }
    if (iter >= o.num_warmup) {
      if (d) memcpy(out->samples + out->sample_count * d, x, d * sizeof(double));
      ++out->sample_count;
    }
  }
  for (size_t j = 0; j < d; ++j) {
    out->accept_rates[j] = accept_counts[j] / (double)total_iters;
    out->final_step_sizes[j] = step_sizes[j];
  }
done:
  datamunge_free(work);
  datamunge_free(adaptations);
  if (st != DATAMUNGE_OK) datamunge_bayes_GibbsResult_free(out);
  return st;
}
