/* C tests for optim/linkage_search (linkage-tree / gene-pool optimal mixing over bits). */
#include <datamunge/optim/linkage_search.h>

#include <math.h>

#include "../check.h"

/** Loss = number of bits differing from an alternating target, plus call counting. */
static datamunge_status alternating(void* user, const size_t* point, size_t dimension, double* loss) {
  size_t j;
  double s = 0.0;
  ++*(size_t*)user;
  for (j = 0; j < dimension; ++j) s += point[j] == (j % 2) ? 0.0 : 1.0;
  *loss = s;
  return DATAMUNGE_OK;
}

/** Deceptive trap over blocks of four bits: all-ones is best, all-zeros a strong local optimum. */
static datamunge_status trap4(void* user, const size_t* point, size_t dimension, double* loss) {
  size_t b, j;
  double s = 0.0;
  ++*(size_t*)user;
  for (b = 0; b + 4 <= dimension; b += 4) {
    size_t ones = 0;
    for (j = b; j < b + 4; ++j) ones += point[j];
    s += ones == 4 ? 0.0 : 1.0 + (double)ones; /* 4 ones: 0; otherwise 1 + ones (0 ones: 1) */
  }
  *loss = s;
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
  size_t* calls = (size_t*)user;
  (void)point;
  (void)dimension;
  if (++*calls >= 5) return datamunge_error(DATAMUNGE_IO_ERROR, "callback failed");
  *loss = 1.0;
  return DATAMUNGE_OK;
}

int main(void) {
  datamunge_optim_LinkageSearchOptions o = datamunge_optim_LinkageSearchOptions_default();
  datamunge_optim_DiscreteDistributionResult r = {NULL, 0, 0.0, 0};
  size_t calls = 0, j;
  int exact = 1;

  CHECK(o.evaluations == 1000 && o.seed == 42 && o.population == 24 && o.method == DATAMUNGE_OPTIM_LINKAGE_GENE_POOL);

  /* Gene-pool mixing solves a separable problem; the budget is respected and counted exactly. */
  o.evaluations = 3000;
  CHECK_OK(datamunge_optim_linkage_search(alternating, &calls, 16, &o, &r));
  CHECK(r.dimension == 16);
  CHECK(r.value == 0.0);
  for (j = 0; j < 16; ++j)
    if (r.point[j] != j % 2) exact = 0;
  CHECK(exact);
  CHECK(r.evaluations == calls);
  CHECK(r.evaluations <= 3000);
  datamunge_optim_DiscreteDistributionResult_free(&r);
  CHECK(r.point == NULL);

  /* Parent-pair mixing on deceptive traps: the result is a valid bit vector with a consistent loss. */
  {
    datamunge_optim_LinkageSearchOptions p = o;
    double check = 0.0;
    size_t extra = 0;
    int bits = 1;
    p.method = DATAMUNGE_OPTIM_LINKAGE_PARENT_PAIR;
    p.population = 40;
    p.evaluations = 4000;
    calls = 0;
    CHECK_OK(datamunge_optim_linkage_search(trap4, &calls, 12, &p, &r));
    for (j = 0; j < 12; ++j)
      if (r.point[j] > 1) bits = 0;
    CHECK(bits);
    trap4(&extra, r.point, 12, &check);
    CHECK(check == r.value);
    CHECK(r.value <= 1.0);
    CHECK(r.evaluations == calls && calls <= 4000);
    datamunge_optim_DiscreteDistributionResult_free(&r);
  }

  /* Seeded: the same seed gives the same result. */
  {
    datamunge_optim_DiscreteDistributionResult a = {NULL, 0, 0.0, 0}, b = {NULL, 0, 0.0, 0};
    datamunge_optim_LinkageSearchOptions q = o;
    q.evaluations = 200;
    q.seed = 9;
    CHECK_OK(datamunge_optim_linkage_search(trap4, &calls, 8, &q, &a));
    CHECK_OK(datamunge_optim_linkage_search(trap4, &calls, 8, &q, &b));
    CHECK(a.value == b.value && a.evaluations == b.evaluations && memcmp(a.point, b.point, 8 * sizeof(size_t)) == 0);
    datamunge_optim_DiscreteDistributionResult_free(&a);
    datamunge_optim_DiscreteDistributionResult_free(&b);
  }

  /* Invalid objective or controls. */
  CHECK_STATUS(datamunge_optim_linkage_search(NULL, &calls, 4, &o, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Invalid linkage search objective or controls");
  CHECK_STATUS(datamunge_optim_linkage_search(alternating, &calls, 0, &o, &r), DATAMUNGE_INVALID_ARGUMENT);
  {
    datamunge_optim_LinkageSearchOptions bad = o;
    bad.population = 1;
    CHECK_STATUS(datamunge_optim_linkage_search(alternating, &calls, 4, &bad, &r), DATAMUNGE_INVALID_ARGUMENT);
    bad = o;
    bad.evaluations = 0;
    CHECK_STATUS(datamunge_optim_linkage_search(alternating, &calls, 4, &bad, &r), DATAMUNGE_INVALID_ARGUMENT);
  }

  /* A non-finite loss. */
  CHECK_STATUS(datamunge_optim_linkage_search(nan_loss, NULL, 4, &o, &r), DATAMUNGE_DOMAIN_ERROR);
  CHECK_STR(datamunge_last_error(), "Linkage search objective must be finite");

  /* Callback failures propagate unchanged. */
  calls = 0;
  CHECK_STATUS(datamunge_optim_linkage_search(failing, &calls, 4, &o, &r), DATAMUNGE_IO_ERROR);
  CHECK_STR(datamunge_last_error(), "callback failed");
  CHECK(calls == 5);

  return check_finish();
}
