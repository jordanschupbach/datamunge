/* C tests for datamunge/bayes/smc.h. */
#include <datamunge/bayes/smc.h>

#include <math.h>

#include "../check.h"

/* Prior N(0, 1), likelihood of one observation y = 1 with unit noise: posterior N(0.5, 0.5),
 * evidence N(1; 0, 2). */
static datamunge_status log_prior(void* self, const double* x, size_t n, double* value) {
  (void)self;
  (void)n;
  *value = -0.5 * x[0] * x[0] - 0.5 * log(2 * 3.141592653589793);
  return DATAMUNGE_OK;
}

static datamunge_status log_like(void* self, const double* x, size_t n, double* value) {
  (void)self;
  (void)n;
  *value = -0.5 * (1 - x[0]) * (1 - x[0]) - 0.5 * log(2 * 3.141592653589793);
  return DATAMUNGE_OK;
}

static datamunge_status draw(datamunge_random_Source* rng, void* user, const double** out, size_t* size) {
  double* slot = user;
  DATAMUNGE_TRY(datamunge_random_normal(rng, slot));
  *out = slot;
  *size = 1;
  return DATAMUNGE_OK;
}

static datamunge_status empty_draw(datamunge_random_Source* rng, void* user, const double** out, size_t* size) {
  (void)rng;
  *out = user;
  *size = 0;
  return DATAMUNGE_OK;
}

int main(void) {
  const datamunge_optim_ArbitraryFunction p = {NULL, log_prior}, l = {NULL, log_like};
  datamunge_bayes_SmcOptions o = {2000, 0.5, 0.5, 5, 1.0, 0.3, DATAMUNGE_BAYES_SMC_PROPOSAL_FULL_COVARIANCE, NULL, 0, 1000, 1};
  double slot = 0;
  datamunge_bayes_SmcResult r;
  CHECK_OK(datamunge_bayes_sequential_monte_carlo(p, l, draw, &slot, &o, &r));
  CHECK(r.particle_count == 2000 && r.dim == 1 && r.stage_count >= 1);
  CHECK(r.stages[r.stage_count - 1].temperature == 1);
  const double evidence = -0.25 - 0.5 * log(2 * 3.141592653589793 * 2);
  CHECK_NEAR(r.log_evidence, evidence, 0.1);
  double mean = 0;
  for (size_t i = 0; i < r.particle_count; ++i) mean += exp(r.log_weights[i]) * r.particles[i];
  CHECK_NEAR(mean, 0.5, 0.1);
  size_t resampled = 0;
  for (size_t s = 0; s < r.stage_count; ++s)
    if (r.stages[s].resampled) {
      ++resampled;
      CHECK(r.stages[s].ancestor_count == 2000 && r.ancestors[r.stages[s].ancestors_offset + 1999] < 2000);
    }
  CHECK(r.ess > 0 && r.ess <= 2000.0001);
  datamunge_bayes_SmcResult_free(&r);

  const double schedule[3] = {0.25, 0.5, 1};
  o.temperatures = schedule;
  o.temperature_count = 3;
  o.particles = 200;
  CHECK_OK(datamunge_bayes_sequential_monte_carlo(p, l, draw, &slot, &o, &r));
  CHECK(r.stage_count == 3 && r.stages[0].temperature == 0.25 && r.stages[1].scale > 0);
  datamunge_bayes_SmcResult_free(&r);

  const double bad_schedule[2] = {0.5, 0.9};
  o.temperatures = bad_schedule;
  o.temperature_count = 2;
  CHECK_STATUS(datamunge_bayes_sequential_monte_carlo(p, l, draw, &slot, &o, &r), DATAMUNGE_INVALID_ARGUMENT);
  o.temperatures = NULL;
  o.temperature_count = 0;
  CHECK_STATUS(datamunge_bayes_sequential_monte_carlo(p, l, empty_draw, &slot, &o, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "sequential_monte_carlo: prior draws must share a nonzero dimension");
  o.particles = 1;
  CHECK_STATUS(datamunge_bayes_sequential_monte_carlo(p, l, draw, &slot, &o, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "sequential_monte_carlo: bad options");
  o.particles = 200;
  o.max_stages = 1;
  o.target_cess = 0.99;
  CHECK_STATUS(datamunge_bayes_sequential_monte_carlo(p, l, draw, &slot, &o, &r), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "sequential_monte_carlo: too many tempering stages");
  CHECK(r.particles == NULL);
  return check_finish();
}
