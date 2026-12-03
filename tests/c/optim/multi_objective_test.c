/* C tests for datamunge/optim/multi_objective.h. */
#include <datamunge/optim/multi_objective.h>

#include "../check.h"

static datamunge_status mt_next(void* engine, uint64_t* out) {
  *out = datamunge_random_MersenneTwister64_next((datamunge_random_MersenneTwister64*)engine);
  return DATAMUNGE_OK;
}

int main(void) {
  const double a[] = {1, 1}, b[] = {2, 2}, c[] = {1, 3}, d[] = {2, 2};
  CHECK(datamunge_optim_dominates(a, b, 2));
  CHECK(!datamunge_optim_dominates(b, d, 2));
  CHECK(!datamunge_optim_dominates(c, b, 2) && !datamunge_optim_dominates(b, c, 2));

  const double p0[] = {0, 1}, p1[] = {1, 0}, p2[] = {1, 1};
  const double* rows[] = {p0, p1, p2};
  const size_t sizes[] = {2, 2, 2};
  size_t idx[3], count = 0;
  datamunge_optim_non_dominated_front(rows, sizes, 3, idx, &count);
  CHECK(count == 2 && idx[0] == 0 && idx[1] == 1);

  const double ref[] = {2, 2};
  double hv = 0;
  CHECK_OK(datamunge_optim_hypervolume(rows, sizes, 3, ref, 2, &hv));
  CHECK(hv == 3.0);
  const double q0[] = {1, 1, 1};
  const double* rows3[] = {q0};
  const size_t sizes3[] = {3};
  const double ref3[] = {2, 3, 4};
  CHECK_OK(datamunge_optim_hypervolume(rows3, sizes3, 1, ref3, 3, &hv));
  CHECK(hv == 6.0);
  CHECK_OK(datamunge_optim_hypervolume(rows3, sizes3, 0, ref3, 3, &hv));
  CHECK(hv == 0.0);
  CHECK_STATUS(datamunge_optim_hypervolume(rows, sizes, 3, ref3, 3, &hv), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "hypervolume: objective length differs from the reference");
  CHECK_STATUS(datamunge_optim_hypervolume(rows, sizes, 3, ref, 1, &hv), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "hypervolume: exact hypervolume supports 2 or 3 objectives");

  static datamunge_random_MersenneTwister64 e;
  datamunge_random_MersenneTwister64_seed(&e, 5);
  datamunge_random_Source s = datamunge_random_source(mt_next, &e);
  const double lo[] = {0, 0, 0}, up[] = {1, 1, 1}, x1[] = {0.2, 0.5, 0.9}, x2[] = {0.8, 0.5, 0.1};
  double c1[3], c2[3];
  for (int rep = 0; rep < 200; ++rep) {
    CHECK_OK(datamunge_optim_sbx_crossover(x1, x2, c1, c2, 3, lo, up, 0.9, 15, &s));
    for (int j = 0; j < 3; ++j) CHECK(c1[j] >= 0 && c1[j] <= 1 && c2[j] >= 0 && c2[j] <= 1);
    CHECK(c1[1] == 0.5 && c2[1] == 0.5); /* identical genes are copied */
  }
  CHECK_OK(datamunge_optim_sbx_crossover(x1, x2, c1, c2, 3, lo, up, -1.0, 15, &s));
  CHECK(c1[0] == 0.2 && c2[2] == 0.1); /* rate < 0: parents pass through */
  double m[3] = {0.5, 0.5, 0.5};
  for (int rep = 0; rep < 200; ++rep) {
    CHECK_OK(datamunge_optim_polynomial_mutation(m, 3, lo, up, 1.0, 20, &s));
    for (int j = 0; j < 3; ++j) CHECK(m[j] >= 0 && m[j] <= 1);
  }
  double z[2] = {0.3, 0.4};
  CHECK_OK(datamunge_optim_polynomial_mutation(z, 2, lo, up, -1.0, 20, &s));
  CHECK(z[0] == 0.3 && z[1] == 0.4);
  return check_finish();
}
