/** @file likelihood_newton_test.c
 *  @brief C tests for the private safeguarded Newton maximizer (likelihood_newton.h). */
#include "../../../src/datamunge/stats/likelihood_newton.h"

#include "../check.h"

#include <math.h>

/* Poisson mean model: log likelihood y*b - n*exp(b) per slot; maximum at b = log(y/n). */
typedef struct {
  long double y, n;
  long double score[2][1];
  long double info[2][1];
  int square;
} Poisson;

static datamunge_status evaluate(void* user, const long double* beta, size_t d, int slot, long double* value,
                                 const long double** score, size_t* score_size, datamunge_cmat_ld* info) {
  Poisson* p = (Poisson*)user;
  const long double mu = p->n * expl(beta[0]);
  (void)d;
  *value = p->y * beta[0] - mu;
  p->score[slot][0] = p->y - mu;
  p->info[slot][0] = mu;
  *score = p->score[slot];
  *score_size = 1;
  *info = datamunge_cmat_ld_of(p->info[slot], 1, p->square ? 1 : 0);
  return DATAMUNGE_OK;
}

static datamunge_status accept(void* user) {
  Poisson* p = (Poisson*)user;
  p->score[0][0] = p->score[1][0];
  p->info[0][0] = p->info[1][0];
  return DATAMUNGE_OK;
}

static datamunge_status effect(void* user, const long double* step, size_t n, long double* maximum, int* separates) {
  (void)user;
  (void)n;
  *maximum = fabsl(step[0]);
  *separates = 0;
  return DATAMUNGE_OK;
}

static datamunge_status failing_effect(void* user, const long double* step, size_t n, long double* maximum,
                                       int* separates) {
  (void)user, (void)step, (void)n, (void)maximum, (void)separates;
  return datamunge_error(DATAMUNGE_DOMAIN_ERROR, "effect failed");
}

int main(void) {
  Poisson p = {6, 2, {{0}}, {{0}}, 1};
  datamunge_stats_NewtonObjective obj = {evaluate, accept, effect, &p};
  long double beta[1] = {0};
  datamunge_stats_NewtonFit fit;
  CHECK_OK(datamunge_stats_maximize_likelihood_newton(beta, 1, 100, 1e-12, 0, &obj, &fit));
  CHECK(fit.found);
  CHECK(fit.status == DATAMUNGE_STATS_NEWTON_CONVERGED);
  CHECK_NEAR((double)beta[0], log(3.0), 1e-12);
  CHECK_NEAR((double)fit.null_value, -2.0, 1e-15);
  CHECK_NEAR((double)fit.value, 6 * log(3.0) - 6, 1e-12);
  CHECK(fit.factor_size == 1 && fit.factor_ok);
  CHECK_NEAR((double)fit.factor[0], sqrt(6.0), 1e-9);
  CHECK(fit.iterations > 0);
  datamunge_stats_NewtonFit_clear(&fit);
  CHECK(fit.factor == NULL);

  /* Iteration limit 0: no step accepted. */
  beta[0] = 0;
  CHECK_OK(datamunge_stats_maximize_likelihood_newton(beta, 1, 0, 1e-12, 0, &obj, &fit));
  CHECK(fit.found && fit.status == DATAMUNGE_STATS_NEWTON_ITERATION_LIMIT && fit.iterations == 0);
  CHECK(beta[0] == 0);
  datamunge_stats_NewtonFit_clear(&fit);

  /* Wrong-shaped starting information: no fit. */
  p.square = 0;
  CHECK_OK(datamunge_stats_maximize_likelihood_newton(beta, 1, 10, 1e-12, 0, &obj, &fit));
  CHECK(!fit.found && fit.factor == NULL);
  p.square = 1;

  /* Callback errors propagate. */
  obj.step_effect = failing_effect;
  CHECK_STATUS(datamunge_stats_maximize_likelihood_newton(beta, 1, 10, 1e-12, 0, &obj, &fit), DATAMUNGE_DOMAIN_ERROR);
  CHECK_STR(datamunge_last_error(), "effect failed");
  datamunge_stats_NewtonFit_clear(NULL);
  return check_finish();
}
