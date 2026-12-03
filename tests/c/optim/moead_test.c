/** @file moead_test.c
 *  @brief C tests for datamunge/optim/moead.h. */
#include "../check.h"

#include <datamunge/optim/moead.h>

#include <math.h>

/* Two-objective test problem f = (x0, 1 - x0 + sum(x1..)) with a scratch output buffer. */
typedef struct problem {
  double f[3];
  int objectives;
  int calls;
} problem;

static datamunge_status objectives(void* self, const double* x, size_t n, const double** out, size_t* size) {
  problem* p = (problem*)self;
  double s = 0;
  for (size_t i = 1; i < n; ++i) s += x[i];
  p->f[0] = x[0];
  p->f[1] = 1 - x[0] + s;
  p->f[2] = s;
  ++p->calls;
  *out = p->f;
  *size = (size_t)p->objectives;
  return DATAMUNGE_OK;
}

int main(void) {
  const double lo[2] = {0, 0}, hi[2] = {1, 1};
  datamunge_optim_MOEADOptions o = datamunge_optim_MOEADOptions_default();
  CHECK(o.population_size == 100 && o.max_generations == 250 && o.neighborhood_size == 20 && o.seed == 42);
  o.population_size = 11;
  o.max_generations = 20;
  o.neighborhood_size = 3;
  problem p = {{0, 0, 0}, 2, 0};
  const datamunge_optim_MultiObjectiveFunction fn = {&p, objectives}, none = {&p, NULL};
  datamunge_optim_MOEADResult r;
  CHECK_OK(datamunge_optim_moead_run(&fn, lo, 2, hi, 2, &o, 0, 0, &r));
  CHECK(r.n == 2 && r.m == 2 && r.population == 11 && r.neighborhood == 3);
  CHECK(p.calls == 1 + 11 + 20 * 11);
  CHECK(r.front_count >= 1 && r.front_count <= 11);
  for (size_t k = 0; k < r.front_count; ++k) {
    const double* x = r.final_x + r.front[k] * 2;
    CHECK(x[0] >= 0 && x[0] <= 1 && x[1] >= 0 && x[1] <= 1);
  }
  CHECK(r.steps == NULL && r.weights == NULL);
  datamunge_optim_MOEADResult_free(&r);
  CHECK(r.final_x == NULL);
  datamunge_optim_MOEADResult_free(NULL);

  /* trace: Das-Dennis weights of 11 rows over two objectives are i / 10 */
  p.calls = 0;
  CHECK_OK(datamunge_optim_moead_run(&fn, lo, 2, hi, 2, &o, 1, 0, &r));
  CHECK(r.evaluations == (size_t)p.calls && r.step_count == 220);
  CHECK(r.weights[0] == 0 && r.weights[1] == 1 && r.weights[2 * 10] == 1 && r.weights[2 * 3] == 0.3);
  CHECK(r.neighbors[0] == 0 && r.neighbors[3 * 5] == 5);
  CHECK(r.replacements[0].neighbor == r.neighbors[0]);
  CHECK(r.final_ideal[0] <= r.initial_ideal[0]);
  const size_t entries = r.captured_entries;
  datamunge_optim_MOEADResult_free(&r);
  CHECK_OK(datamunge_optim_moead_run(&fn, lo, 2, hi, 2, &o, 1, entries, &r));
  datamunge_optim_MOEADResult_free(&r);
  CHECK_STATUS(datamunge_optim_moead_run(&fn, lo, 2, hi, 2, &o, 1, entries - 1, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "MOEAD: capture quota exceeded");
  CHECK(r.final_x == NULL);

  /* three objectives: population grows to at least m */
  p.objectives = 3;
  o.max_generations = 1;
  CHECK_OK(datamunge_optim_moead_run(&fn, lo, 2, hi, 2, &o, 0, 0, &r));
  CHECK(r.m == 3 && r.population == 10); /* C(3+2, 2) = 10 <= 11 < C(4+2, 2) = 15 */
  datamunge_optim_MOEADResult_free(&r);

  /* errors */
  p.objectives = 1;
  CHECK_STATUS(datamunge_optim_moead_run(&fn, lo, 2, hi, 2, &o, 0, 0, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "MOEAD: at least two objectives required");
  p.objectives = 2;
  CHECK_STATUS(datamunge_optim_moead_run(&fn, lo, 0, hi, 0, &o, 0, 0, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "MOEAD::optimize: bounds must not be empty");
  CHECK_STATUS(datamunge_optim_moead_run(&fn, lo, 2, hi, 1, &o, 0, 0, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_optim_moead_run(&fn, hi, 2, lo, 2, &o, 0, 0, &r), DATAMUNGE_INVALID_ARGUMENT);
  o.decomposition = "other";
  o.decomposition_size = 5;
  CHECK_STATUS(datamunge_optim_moead_run(&fn, lo, 2, hi, 2, &o, 0, 0, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "MOEAD::optimize: decomposition must be 'tchebycheff' or 'weighted_sum'");
  o.decomposition = "weighted_sum";
  o.decomposition_size = 12;
  o.population_size = 1000001;
  CHECK_STATUS(datamunge_optim_moead_run(&fn, lo, 2, hi, 2, &o, 0, 0, &r), DATAMUNGE_LENGTH_ERROR);
  o.population_size = 11;
  o.crossover_rate = NAN;
  CHECK_STATUS(datamunge_optim_moead_run(&fn, lo, 2, hi, 2, &o, 0, 0, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "MOEAD: invalid variation options");
  o.crossover_rate = 0.9;
  CHECK_OK(datamunge_optim_moead_run(&fn, lo, 2, hi, 2, &o, 0, 0, &r));
  datamunge_optim_MOEADResult_free(&r);
  CHECK_STATUS(datamunge_optim_moead_run(&none, lo, 2, hi, 2, &o, 0, 0, &r), DATAMUNGE_INVALID_ARGUMENT);
  return check_finish();
}
