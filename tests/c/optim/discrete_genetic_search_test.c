/* C tests for optim/discrete_genetic_search: OneMax-style bits and a sorted permutation. */
#include <datamunge/optim/discrete_genetic_search.h>

#include "../check.h"

/** Loss = number of zero bits (binary) or sum of |p_i - i| (permutation). */
typedef struct Target {
  int    permutation;
  int    calls;
  int    fail_after;
  double override_value;
  int    use_override;
} Target;

static datamunge_status loss(void* user, const size_t* point, size_t size, double* value) {
  Target* t = (Target*)user;
  double  s = 0.0;
  size_t  i;
  if (t->fail_after >= 0 && t->calls >= t->fail_after)
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "objective failed");
  ++t->calls;
  for (i = 0; i < size; ++i) {
    if (t->permutation)
      s += point[i] > i ? (double)(point[i] - i) : (double)(i - point[i]);
    else
      s += point[i] == 0;
  }
  *value = t->use_override ? t->override_value : s;
  return DATAMUNGE_OK;
}

static int is_permutation(const size_t* p, size_t n) {
  size_t i, j;
  for (i = 0; i < n; ++i) {
    if (p[i] >= n)
      return 0;
    for (j = 0; j < i; ++j)
      if (p[j] == p[i])
        return 0;
  }
  return 1;
}

int main(void) {
  Target                                 t = {0, 0, -1, 0.0, 0};
  datamunge_optim_DiscreteGeneticOptions o = datamunge_optim_DiscreteGeneticOptions_default();
  datamunge_optim_DiscreteGeneticResult  r = {0};
  size_t                                 i;
  CHECK(
      o.evaluations == 1000 && o.seed == 42 &&
      o.encoding == DATAMUNGE_OPTIM_GENETIC_ENCODING_BINARY && o.population == 24 &&
      o.tournament == 3 && o.crossover == 0.9 && o.mutation == 0.1 && o.inversion == 0.5 &&
      !o.steady_state && o.islands == 1 && o.migration_interval == 8);

  /* Binary: all ones within the budget; the evaluation count is exact. */
  o.evaluations = 2000;
  CHECK_OK(datamunge_optim_discrete_genetic_search(loss, &t, 12, &o, &r));
  CHECK(r.size == 12 && r.value == 0.0 && r.evaluations == 2000 && t.calls == 2000);
  for (i = 0; i < r.size; ++i)
    CHECK(r.point[i] == 1);
  datamunge_optim_DiscreteGeneticResult_free(&r);
  CHECK(r.point == NULL && r.size == 0);

  /* Permutation, steady state, islands with migration. */
  t.permutation        = 1;
  t.calls              = 0;
  o.encoding           = DATAMUNGE_OPTIM_GENETIC_ENCODING_PERMUTATION;
  o.steady_state       = 1;
  o.islands            = 3;
  o.migration_interval = 2;
  o.evaluations        = 3000;
  CHECK_OK(datamunge_optim_discrete_genetic_search(loss, &t, 6, &o, &r));
  CHECK(r.size == 6 && is_permutation(r.point, 6));
  CHECK(r.value == 0.0);
  CHECK(r.evaluations == 3000);
  datamunge_optim_DiscreteGeneticResult_free(&r);

  /* Budget smaller than one population. */
  t.calls       = 0;
  o.evaluations = 2;
  CHECK_OK(datamunge_optim_discrete_genetic_search(loss, &t, 4, &o, &r));
  CHECK(r.evaluations == 2 && t.calls == 2 && is_permutation(r.point, 4));
  datamunge_optim_DiscreteGeneticResult_free(&r);

  /* Invalid domain or controls. */
  o = datamunge_optim_DiscreteGeneticOptions_default();
  CHECK_STATUS(
      datamunge_optim_discrete_genetic_search(NULL, &t, 4, &o, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Invalid discrete genetic search domain or controls");
  CHECK_STATUS(
      datamunge_optim_discrete_genetic_search(loss, &t, 0, &o, &r), DATAMUNGE_INVALID_ARGUMENT);
  o.encoding = 7;
  CHECK_STATUS(
      datamunge_optim_discrete_genetic_search(loss, &t, 4, &o, &r), DATAMUNGE_INVALID_ARGUMENT);
  o          = datamunge_optim_DiscreteGeneticOptions_default();
  o.mutation = 1.5;
  CHECK_STATUS(
      datamunge_optim_discrete_genetic_search(loss, &t, 4, &o, &r), DATAMUNGE_INVALID_ARGUMENT);
  o            = datamunge_optim_DiscreteGeneticOptions_default();
  o.population = 1;
  CHECK_STATUS(
      datamunge_optim_discrete_genetic_search(loss, &t, 4, &o, &r), DATAMUNGE_INVALID_ARGUMENT);

  /* Nonfinite losses and callback failures. */
  o                = datamunge_optim_DiscreteGeneticOptions_default();
  t.use_override   = 1;
  t.override_value = HUGE_VAL;
  CHECK_STATUS(
      datamunge_optim_discrete_genetic_search(loss, &t, 4, &o, &r), DATAMUNGE_DOMAIN_ERROR);
  CHECK_STR(datamunge_last_error(), "Discrete genetic loss must be finite");
  t.use_override = 0;
  t.calls        = 0;
  t.fail_after   = 5;
  CHECK_STATUS(
      datamunge_optim_discrete_genetic_search(loss, &t, 4, &o, &r), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "objective failed");
  datamunge_optim_DiscreteGeneticResult_free(NULL);
  return check_finish();
}
