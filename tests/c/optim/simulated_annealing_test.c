/* C tests for optim/simulated_annealing (Metropolis search with a geometric schedule). */
#include <datamunge/optim/simulated_annealing.h>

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
  datamunge_optim_SimulatedAnnealingOptions o = datamunge_optim_SimulatedAnnealingOptions_default();
  datamunge_optim_AnnealingHistory h;
  double x[2] = {4.0, 4.0};
  double value = -1.0;
  size_t k;
  int monotone = 1, schedule = 1, consistent = 1;

  o.initial_temperature = 1.0;
  o.cooling_rate = 0.99;
  o.max_iterations = 3000;
  o.step_std_dev = 0.1;

  /* Converges near the centre and records one entry per iteration. */
  CHECK_OK(datamunge_optim_SimulatedAnnealing_optimize(&o, &f, x, 2, &value, &h));
  CHECK_NEAR(x[0], 1.0, 0.1);
  CHECK_NEAR(x[1], -2.0, 0.1);
  CHECK(h.size == 3000);
  CHECK(s.calls == 3001);
  for (k = 0; k < h.size; ++k) {
    double t = o.initial_temperature;
    size_t i;
    for (i = 0; i < k; ++i) t *= o.cooling_rate;
    if (h.temperature[k] != t) schedule = 0;
    if (k && h.best_value[k] > h.best_value[k - 1]) monotone = 0;
    if (h.accepted[k] && h.current_value[k] != h.proposal_value[k]) consistent = 0;
    if (h.best_value[k] > h.current_value[k]) consistent = 0;
  }
  CHECK(schedule);
  CHECK(monotone);
  CHECK(consistent);
  CHECK(h.best_value[h.size - 1] == value);
  {
    double check = 0.0;
    sphere(&s, x, 2, &check);
    CHECK(check == value);
  }
  datamunge_optim_AnnealingHistory_free(&h);
  CHECK(h.size == 0 && h.temperature == NULL);
  datamunge_optim_AnnealingHistory_free(NULL);

  /* Seeded: equal seeds reproduce the run; no history is also fine. */
  {
    double y1[2] = {0.0, 0.0}, y2[2] = {0.0, 0.0}, v1 = 0.0, v2 = 0.0;
    datamunge_optim_SimulatedAnnealingOptions r = o;
    r.max_iterations = 50;
    CHECK_OK(datamunge_optim_SimulatedAnnealing_optimize(&r, &f, y1, 2, &v1, NULL));
    CHECK_OK(datamunge_optim_SimulatedAnnealing_optimize(&r, &f, y2, 2, &v2, NULL));
    CHECK(memcmp(y1, y2, sizeof y1) == 0 && v1 == v2);
  }

  /* Zero iterations: the start is the best point and the history is empty. */
  {
    datamunge_optim_SimulatedAnnealingOptions z = o;
    double y[2] = {1.0, 0.0};
    z.max_iterations = 0;
    CHECK_OK(datamunge_optim_SimulatedAnnealing_optimize(&z, &f, y, 2, &value, &h));
    CHECK(y[0] == 1.0 && y[1] == 0.0 && value == 4.0 && h.size == 0);
    datamunge_optim_AnnealingHistory_free(&h);
  }

  /* A failing callback: the error propagates and the partial history covers the finished
     iterations (caller frees it). */
  s.fail_after = 6;
  s.calls = 0;
  x[0] = x[1] = 0.0;
  CHECK_STATUS(datamunge_optim_SimulatedAnnealing_optimize(&o, &f, x, 2, &value, &h), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "boom");
  CHECK(h.size == 5);
  CHECK(x[0] == 0.0 && x[1] == 0.0);
  datamunge_optim_AnnealingHistory_free(&h);

  return check_finish();
}
