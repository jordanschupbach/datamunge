/* C tests for datamunge/optim/discrete_distribution_search.h. */
#include <datamunge/optim/discrete_distribution_search.h>

#include <math.h>

#include "../check.h"

/* Loss = number of ones away from the all-ones target, plus call counting. */
static datamunge_status onemax(void* user, const size_t* point, size_t dimension, double* loss) {
  ++*(size_t*)user;
  double s = 0;
  for (size_t j = 0; j < dimension; ++j) s += point[j] == 1 ? 0 : 1;
  *loss = s;
  return DATAMUNGE_OK;
}

static datamunge_status first_label(void* user, const size_t* point, size_t dimension, double* loss) {
  (void)user;
  (void)dimension;
  *loss = (double)point[0];
  return DATAMUNGE_OK;
}

static datamunge_status nan_loss(void* user, const size_t* point, size_t dimension, double* loss) {
  (void)user;
  (void)point;
  (void)dimension;
  *loss = NAN;
  return DATAMUNGE_OK;
}

static datamunge_status failing(void* user, const size_t* point, size_t dimension, double* loss) {
  (void)user;
  (void)point;
  (void)dimension;
  (void)loss;
  return datamunge_error(DATAMUNGE_IO_ERROR, "callback failed");
}

int main(void) {
  datamunge_optim_DiscreteDistributionOptions o = datamunge_optim_DiscreteDistributionOptions_default();
  CHECK(o.evaluations == 1000 && o.seed == 42 && o.method == DATAMUNGE_OPTIM_DISCRETE_DISTRIBUTION_CROSS_ENTROPY);
  CHECK(o.population == 32 && o.maximum_parents == 2 && o.virtual_population == 32);

  const size_t binary[6] = {2, 2, 2, 2, 2, 2};
  for (int m = 0; m <= DATAMUNGE_OPTIM_DISCRETE_DISTRIBUTION_BOA; ++m) {
    datamunge_optim_DiscreteDistributionOptions opt = datamunge_optim_DiscreteDistributionOptions_default();
    opt.method = m;
    opt.evaluations = 401;
    size_t calls = 0, calls2 = 0;
    datamunge_optim_DiscreteDistributionResult r, r2;
    CHECK_OK(datamunge_optim_discrete_distribution_search(onemax, &calls, binary, 6, &opt, &r));
    CHECK(r.evaluations == 401 && calls == 401 && r.dimension == 6);
    CHECK(r.value == 0); /* every method finds all ones on six bits */
    for (size_t j = 0; j < 6; ++j) CHECK(r.point[j] == 1);
    CHECK_OK(datamunge_optim_discrete_distribution_search(onemax, &calls2, binary, 6, &opt, &r2));
    CHECK(r2.value == r.value && calls2 == calls); /* seeded replay */
    datamunge_optim_DiscreteDistributionResult_free(&r);
    datamunge_optim_DiscreteDistributionResult_free(&r2);
    CHECK(r.point == NULL);
  }

  const size_t mixed[3] = {8, 1, 3};
  datamunge_optim_DiscreteDistributionResult r;
  o.evaluations = 11;
  CHECK_OK(datamunge_optim_discrete_distribution_search(first_label, NULL, mixed, 3, &o, &r));
  CHECK(r.evaluations == 11 && r.point[1] == 0 && r.point[2] < 3 && r.value == (double)r.point[0]);
  datamunge_optim_DiscreteDistributionResult_free(&r);

  CHECK_STATUS(datamunge_optim_discrete_distribution_search(NULL, NULL, mixed, 3, &o, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Invalid discrete distribution search domain or budget");
  o.method = DATAMUNGE_OPTIM_DISCRETE_DISTRIBUTION_UMDA;
  CHECK_STATUS(datamunge_optim_discrete_distribution_search(first_label, NULL, mixed, 3, &o, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Invalid discrete distribution search domain or budget");
  o.method = DATAMUNGE_OPTIM_DISCRETE_DISTRIBUTION_BOA;
  o.maximum_parents = 4;
  CHECK_STATUS(datamunge_optim_discrete_distribution_search(first_label, NULL, binary, 6, &o, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Invalid discrete distribution update controls");
  o.maximum_parents = 2;
  CHECK_STATUS(datamunge_optim_discrete_distribution_search(nan_loss, NULL, binary, 6, &o, &r), DATAMUNGE_DOMAIN_ERROR);
  CHECK_STR(datamunge_last_error(), "Discrete distribution search requires finite loss");
  CHECK(r.point == NULL && r.evaluations == 0);
  CHECK_STATUS(datamunge_optim_discrete_distribution_search(failing, NULL, binary, 6, &o, &r), DATAMUNGE_IO_ERROR);
  return check_finish();
}
