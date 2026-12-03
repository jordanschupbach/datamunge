/* C tests for optim/parallel_tempering (replica-exchange Metropolis search). */
#include <datamunge/optim/parallel_tempering.h>

#include "../check.h"

/** Shifted sphere sum (x_i - c_i)^2 with call counting and an optional failure. */
typedef struct Sphere {
  double c[2];
  int fail_after;
  int calls;
} Sphere;

static datamunge_status sphere(void* self, const double* x, size_t n, double* value) {
  Sphere* s = (Sphere*)self;
  double v = 0.0;
  size_t i;
  if (s->fail_after >= 0 && s->calls >= s->fail_after) return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "boom");
  ++s->calls;
  for (i = 0; i < n; ++i) v += (x[i] - s->c[i]) * (x[i] - s->c[i]);
  *value = v;
  return DATAMUNGE_OK;
}

int main(void) {
  Sphere s = {{1.0, -2.0}, -1, 0};
  datamunge_optim_ArbitraryFunction f = {&s, sphere};
  datamunge_optim_ParallelTemperingOptions o = datamunge_optim_ParallelTemperingOptions_default();
  datamunge_optim_TemperingHistory h;
  double x[2] = {4.0, 4.0};
  double value = -1.0;
  size_t k, r;
  int monotone = 1, perm = 1, swaps_ok = 1;

  o.num_replicas = 4;
  o.initial_temperature = 10.0;
  o.final_temperature = 0.01;
  o.step_std_dev = 0.2;
  o.swap_interval = 5;
  o.max_sweeps = 1000;

  CHECK_OK(datamunge_optim_ParallelTempering_optimize(&o, &f, x, 2, &value, &h));
  CHECK_NEAR(x[0], 1.0, 0.1);
  CHECK_NEAR(x[1], -2.0, 0.1);
  {
    double check = 0.0;
    sphere(&s, x, 2, &check);
    CHECK(check == value);
  }

  /* Geometric ladder from hottest to coldest, exact at both ends. */
  CHECK(h.num_replicas == 4);
  CHECK(h.temperatures[0] == 10.0);
  CHECK_NEAR(h.temperatures[3], 0.01, 1e-15);
  CHECK_NEAR(h.temperatures[1] / h.temperatures[0], h.temperatures[2] / h.temperatures[1], 1e-12);

  /* One record per sweep; replica identities stay a permutation; best never rises. */
  CHECK(h.sweeps == 1000);
  for (k = 0; k < h.sweeps; ++k) {
    unsigned seen = 0;
    for (r = 0; r < h.num_replicas; ++r) seen |= 1u << h.replica[k * h.num_replicas + r];
    if (seen != 15u) perm = 0;
    if (k && h.best_value[k] > h.best_value[k - 1]) monotone = 0;
  }
  CHECK(perm);
  CHECK(monotone);
  CHECK(h.best_value[h.sweeps - 1] == value);

  /* Swap attempts every fifth sweep for each adjacent pair, probabilities in [0, 1]. */
  CHECK(h.swap_count == (1000 / 5) * 3);
  for (k = 0; k < h.swap_count; ++k) {
    const datamunge_optim_SwapAttempt* a = &h.swaps[k];
    if ((a->sweep + 1) % 5 != 0 || a->slot != k % 3 || !(a->probability >= 0.0 && a->probability <= 1.0)) swaps_ok = 0;
    if (a->probability == 1.0 && !a->accepted) swaps_ok = 0;
  }
  CHECK(swaps_ok);
  datamunge_optim_TemperingHistory_free(&h);
  CHECK(h.sweeps == 0 && h.swaps == NULL);
  datamunge_optim_TemperingHistory_free(NULL);

  /* Seeded: equal seeds reproduce the run. */
  {
    double y1[2] = {0.0, 0.0}, y2[2] = {0.0, 0.0}, v1 = 0.0, v2 = 0.0;
    datamunge_optim_ParallelTemperingOptions q = o;
    q.max_sweeps = 30;
    CHECK_OK(datamunge_optim_ParallelTempering_optimize(&q, &f, y1, 2, &v1, NULL));
    CHECK_OK(datamunge_optim_ParallelTempering_optimize(&q, &f, y2, 2, &v2, NULL));
    CHECK(memcmp(y1, y2, sizeof y1) == 0 && v1 == v2);
  }

  /* Validation, with the C++ messages. */
  {
    datamunge_optim_ParallelTemperingOptions bad = o;
    bad.num_replicas = 1;
    CHECK_STATUS(datamunge_optim_ParallelTempering_optimize(&bad, &f, x, 2, &value, NULL), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "ParallelTempering: num_replicas must be at least 2");
    bad = o;
    bad.final_temperature = 0.0;
    CHECK_STATUS(datamunge_optim_ParallelTempering_optimize(&bad, &f, x, 2, &value, NULL), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "ParallelTempering: final_temperature must be positive");
    bad = o;
    bad.initial_temperature = 0.01;
    CHECK_STATUS(datamunge_optim_ParallelTempering_optimize(&bad, &f, x, 2, &value, NULL), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "ParallelTempering: initial_temperature must exceed final_temperature");
    bad = o;
    bad.step_std_dev = 0.0;
    CHECK_STATUS(datamunge_optim_ParallelTempering_optimize(&bad, &f, x, 2, &value, NULL), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "ParallelTempering: step_std_dev must be positive");
    bad = o;
    bad.swap_interval = 0;
    CHECK_STATUS(datamunge_optim_ParallelTempering_optimize(&bad, &f, x, 2, &value, NULL), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "ParallelTempering: swap_interval must be at least 1");
  }

  /* A failing callback: the error propagates, the point is untouched, the partial history is freed by the caller. */
  s.fail_after = 10;
  s.calls = 0;
  x[0] = x[1] = 0.0;
  CHECK_STATUS(datamunge_optim_ParallelTempering_optimize(&o, &f, x, 2, &value, &h), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "boom");
  CHECK(x[0] == 0.0 && x[1] == 0.0);
  CHECK(h.sweeps == 1); /* 4 initial evaluations, then 4 per sweep */
  datamunge_optim_TemperingHistory_free(&h);

  return check_finish();
}
