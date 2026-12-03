/** @file particle_swarm_variants_test.c
 *  @brief C tests for optim/particle_swarm_variants.h (continuous rules and binary swarm). */
#include "../check.h"

#include <datamunge/optim/particle_swarm_variants.h>

static size_t calls;

static datamunge_status sphere(void* self, const double* x, size_t n, double* value) {
  double s = 0;
  size_t i;
  (void)self;
  ++calls;
  for (i = 0; i < n; ++i) s += (x[i] - 0.25) * (x[i] - 0.25);
  *value = s;
  return DATAMUNGE_OK;
}

/* Loss: number of bits that differ from 1,0,1,0,... */
static datamunge_status hamming(void* user, const size_t* point, size_t dimension, double* loss) {
  size_t i, d = 0;
  (void)user;
  ++calls;
  for (i = 0; i < dimension; ++i) d += point[i] != (size_t)(i % 2 == 0);
  *loss = (double)d;
  return DATAMUNGE_OK;
}

static datamunge_status nan_loss(void* user, const size_t* point, size_t dimension, double* loss) {
  (void)user, (void)point, (void)dimension;
  *loss = NAN;
  return DATAMUNGE_OK;
}

int main(void) {
  datamunge_optim_ParticleSwarmSearchOptions o = datamunge_optim_ParticleSwarmSearchOptions_default();
  datamunge_optim_BinarySwarmOptions         b = datamunge_optim_BinarySwarmOptions_default();
  datamunge_optim_DiscreteDistributionResult r = {NULL, 0, 0, 0};
  const datamunge_optim_ArbitraryFunction    f = {NULL, sphere};
  const double lower[3] = {-1, -1, 0.5}, upper[3] = {1, 1, 0.5};
  int          rule;

  CHECK(o.evaluations == 1000 && o.seed == 42 && o.rule == DATAMUNGE_OPTIM_SWARM_BARE_BONES && o.population == 20);
  CHECK(o.inertia == 0.7298 && o.attraction == 1.49618 && o.velocity_limit == 0.5 && o.ring_radius == 2);
  CHECK(o.refresh_after == 7);
  CHECK(b.evaluations == 1000 && b.population == 20 && b.cognitive == 1.49618 && b.velocity_limit == 6);
  for (rule = 0; rule < 3; ++rule) {
    double x[3] = {0.9, -0.9, 0}, value = 0;
    o.rule = (datamunge_optim_ParticleSwarmRule)rule;
    calls  = 0;
    CHECK_OK(datamunge_optim_ParticleSwarmSearch_optimize(&o, &f, x, 3, lower, 3, upper, 3, &value));
    CHECK(calls == 1000 && x[2] == 0.5);
    CHECK(value - 0.0625 < 1e-3);
    CHECK_NEAR((x[0] - 0.25) * (x[0] - 0.25) + (x[1] - 0.25) * (x[1] - 0.25) + 0.0625, value, 1e-15);
  }
  {
    double x[3] = {0, 0, 0}, value = 0;
    o.population = 2;
    CHECK_STATUS(datamunge_optim_ParticleSwarmSearch_optimize(&o, &f, x, 3, lower, 3, upper, 3, &value),
                 DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "Invalid continuous swarm controls");
  }

  b.evaluations = 400;
  calls         = 0;
  CHECK_OK(datamunge_optim_binary_particle_swarm(hamming, NULL, 8, &b, &r));
  CHECK(calls == 400 && r.evaluations == 400 && r.dimension == 8 && r.value == 0);
  CHECK(r.point[0] == 1 && r.point[1] == 0 && r.point[6] == 1 && r.point[7] == 0);
  datamunge_optim_DiscreteDistributionResult_free(&r);
  CHECK_STATUS(datamunge_optim_binary_particle_swarm(nan_loss, NULL, 8, &b, &r), DATAMUNGE_DOMAIN_ERROR);
  CHECK_STR(datamunge_last_error(), "Binary swarm loss must be finite");
  CHECK_STATUS(datamunge_optim_binary_particle_swarm(NULL, NULL, 8, &b, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Invalid binary swarm domain or options");
  return check_finish();
}
