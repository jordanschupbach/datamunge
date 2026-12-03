/** @file hmc.c
 *  @brief HMC sampling, single proposals and the Gaussian leapfrog acceptance (see hmc.h). */
#include <datamunge/base/alloc.h>
#include <datamunge/bayes/detail/dual_averaging.h>
#include <datamunge/bayes/detail/leapfrog.h>
#include <datamunge/bayes/hmc.h>
#include <datamunge/random/random.h>

#include <math.h>
#include <stdint.h>
#include <string.h>

static const double PI = 3.141592653589793238462643383279502884;

datamunge_bayes_HMCOptions datamunge_bayes_HMCOptions_default(void) {
  datamunge_bayes_HMCOptions o = {1000, 1000, 10, 0.1, 0.8, 42};
  return o;
}

void datamunge_bayes_HMCResult_free(datamunge_bayes_HMCResult* r) {
  if (!r) return;
  datamunge_free(r->samples);
  memset(r, 0, sizeof *r);
}

static datamunge_status oom(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory"); }

static datamunge_status sample(const datamunge_bayes_HMCOptions* o, const datamunge_optim_DifferentiableFunction* f,
                               size_t d, double* q, double* p0, double* sq, double* sp, datamunge_bayes_HMCResult* r) {
  datamunge_random_MersenneTwister64 engine;
  datamunge_random_MersenneTwister64_seed(&engine, o->seed);
  datamunge_random_Source rng = datamunge_random_MersenneTwister64_source(&engine);
  datamunge_bayes_DualAveraging adaptation;
  datamunge_bayes_DualAveraging_init(&adaptation, o->initial_step_size, o->target_accept_rate);
  double step_size = o->initial_step_size;
  size_t accepted = 0;
  const size_t total_iters = o->num_warmup + o->num_samples;
  for (size_t iter = 0; iter < total_iters; ++iter) {
    for (size_t i = 0; i < d; ++i) DATAMUNGE_TRY(datamunge_random_normal(&rng, &p0[i]));
    double h0 = 0.0, h1 = 0.0;
    DATAMUNGE_TRY(datamunge_bayes_hamiltonian(f, q, d, p0, d, &h0));
    if (d) {
      memcpy(sq, q, d * sizeof(double));
      memcpy(sp, p0, d * sizeof(double));
    }
    for (size_t step = 0; step < o->num_leapfrog_steps; ++step)
      DATAMUNGE_TRY(datamunge_bayes_leapfrog_step(f, sq, d, sp, d, step_size, sq, sp));
    DATAMUNGE_TRY(datamunge_bayes_hamiltonian(f, sq, d, sp, d, &h1));
    const double e = exp(h0 - h1);
    const double accept_prob = e < 1.0 ? e : 1.0;
    double u = 0.0;
    DATAMUNGE_TRY(datamunge_random_uniform01(&rng, &u));
    if (u < accept_prob) {
      if (d) memcpy(q, sq, d * sizeof(double));
      ++accepted;
    }
    if (iter < o->num_warmup) {
      datamunge_bayes_DualAveraging_update(&adaptation, accept_prob);
      step_size = adaptation.step_size;
      if (iter + 1 == o->num_warmup) step_size = datamunge_bayes_DualAveraging_finalized_step_size(&adaptation);
    } else {
      if (d) memcpy(r->samples + r->sample_count * d, q, d * sizeof(double));
      ++r->sample_count;
    }
  }
  r->accept_rate = (double)accepted / (double)total_iters;
  r->final_step_size = step_size;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_bayes_hmc_sample(const datamunge_bayes_HMCOptions* options,
                                            const datamunge_optim_DifferentiableFunction* log_posterior,
                                            const double* initial, size_t d, datamunge_bayes_HMCResult* out) {
  memset(out, 0, sizeof *out);
  const datamunge_bayes_HMCOptions o = options ? *options : datamunge_bayes_HMCOptions_default();
  if (d && o.num_samples > SIZE_MAX / sizeof(double) / d) return oom();
  if (d > SIZE_MAX / sizeof(double) / 4) return oom();
  datamunge_bayes_HMCResult r;
  memset(&r, 0, sizeof r);
  r.dim = d;
  const size_t bytes = (o.num_samples * d) * sizeof(double);
  r.samples = (double*)datamunge_alloc(bytes ? bytes : 1);
  double* work = (double*)datamunge_alloc(d ? 4 * d * sizeof(double) : 1);
  datamunge_status st;
  if (!r.samples || !work) {
    st = oom();
  } else {
    if (d) memcpy(work, initial, d * sizeof(double));
    st = sample(&o, log_posterior, d, work, work + d, work + 2 * d, work + 3 * d, &r);
  }
  datamunge_free(work);
  if (st != DATAMUNGE_OK) {
    datamunge_bayes_HMCResult_free(&r);
    return st;
  }
  *out = r;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_bayes_hmc_proposal(const datamunge_optim_DifferentiableFunction* log_posterior,
                                              const double* position, size_t d, const double* momentum, size_t p_size,
                                              double step_size, size_t num_steps, double* position_out,
                                              double* momentum_out, double* energy_change) {
  int ok = d != 0 && d == p_size && isfinite(step_size) && !(step_size <= 0) && num_steps != 0;
  for (size_t i = 0; ok && i < d; ++i) ok = isfinite(position[i]);
  for (size_t i = 0; ok && i < p_size; ++i) ok = isfinite(momentum[i]);
  if (!ok) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "HMC proposal requires finite position, momentum and step size");
  double h0 = 0.0, h1 = 0.0;
  DATAMUNGE_TRY(datamunge_bayes_hamiltonian(log_posterior, position, d, momentum, d, &h0));
  memmove(position_out, position, d * sizeof(double));
  memmove(momentum_out, momentum, d * sizeof(double));
  for (size_t step = 0; step < num_steps; ++step)
    DATAMUNGE_TRY(datamunge_bayes_leapfrog_step(log_posterior, position_out, d, momentum_out, d, step_size,
                                                position_out, momentum_out));
  DATAMUNGE_TRY(datamunge_bayes_hamiltonian(log_posterior, position_out, d, momentum_out, d, &h1));
  *energy_change = h1 - h0;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_bayes_leapfrog_gaussian_acceptance(double step_size, size_t num_steps, double sd,
                                                              size_t angles, double* out) {
  if (!(step_size > 0.0) || num_steps == 0 || !(sd > 0.0) || angles < 8)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "leapfrog_gaussian_acceptance: arguments must be positive (angles >= 8)");
  const double h = step_size / sd;
  double total = 0.0;
  for (size_t k = 0; k < angles; ++k) {
    const double phi = 2.0 * PI * ((double)k + 0.5) / (double)angles;
    double q = cos(phi), p = sin(phi);
    for (size_t l = 0; l < num_steps; ++l) {
      p -= 0.5 * h * q;
      q += h * p;
      p -= 0.5 * h * q;
    }
    const double f = 0.5 * (q * q + p * p - 1.0);
    total += f > 0.0 ? 1.0 / (1.0 + 2.0 * f) : 1.0;
  }
  *out = total / (double)angles;
  return DATAMUNGE_OK;
}
