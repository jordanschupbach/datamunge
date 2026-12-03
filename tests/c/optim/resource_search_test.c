/** @file resource_search_test.c
 *  @brief C tests for datamunge/optim/resource_search.h. */
#include <datamunge/optim/resource_search.h>

#include "../check.h"

typedef struct counter {
  size_t starts, advances, fail_at;
} counter;

static datamunge_status start(void* user, size_t trial, uint64_t seed) {
  (void)trial;
  (void)seed;
  ++((counter*)user)->starts;
  return DATAMUNGE_OK;
}

/** @brief Loss = trial id (lower ids are better); fails on the fail_at-th call when set. */
static datamunge_status advance(void* user, size_t trial, size_t previous, size_t target, double* loss) {
  counter* c = (counter*)user;
  (void)previous;
  (void)target;
  if (c->fail_at && ++c->advances == c->fail_at) return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "user failure");
  *loss = (double)trial;
  return DATAMUNGE_OK;
}

static datamunge_status nan_advance(void* user, size_t trial, size_t previous, size_t target, double* loss) {
  (void)user, (void)trial, (void)previous, (void)target;
  *loss = NAN;
  return DATAMUNGE_OK;
}

static datamunge_status bad_duration(void* user, size_t trial, size_t extra, double* elapsed) {
  (void)user, (void)trial, (void)extra;
  *elapsed = 0.0;
  return DATAMUNGE_OK;
}

static datamunge_optim_ResourceSearchOptions defaults(void) {
  datamunge_optim_ResourceSearchOptions o = {DATAMUNGE_OPTIM_RESOURCE_SEARCH_SUCCESSIVE_HALVING, 100, 16, 1, 16, 2, 2, 42, 0};
  return o;
}

int main(void) {
  counter c = {0, 0, 0};
  datamunge_optim_ResourceSearchOptions o = defaults();
  datamunge_optim_ResourceSearchResult r;
  /* Successive halving: 16 trials at rung 1 (16), then 8 (+1 each), 4 (+2), 2 (+4), 1 (+8) = 72 units. */
  CHECK_OK(datamunge_optim_resource_search(start, advance, NULL, &c, &o, &r));
  CHECK(r.starts == 16 && c.starts == 16);
  CHECK(r.consumed == 16 + 8 + 8 + 8 + 8);
  CHECK(r.evaluations == 16 + 8 + 4 + 2 + 1);
  CHECK(r.has_best && r.best.trial == 0 && r.best.resource == 16 && r.best.completion == -1.0);
  CHECK(r.trace == NULL && r.trace_size == 0);
  datamunge_optim_ResourceSearchResult_free(&r);

  o.trace_limit = 5;
  o.method = DATAMUNGE_OPTIM_RESOURCE_SEARCH_HYPERBAND;
  CHECK_OK(datamunge_optim_resource_search(start, advance, NULL, &c, &o, &r));
  CHECK(r.trace_size == 5 && r.consumed <= 100 && r.starts <= 16);
  for (size_t i = 0; i < r.trace_size; ++i) CHECK(r.trace[i].trial < r.starts);
  datamunge_optim_ResourceSearchResult_free(&r);

  o.method = DATAMUNGE_OPTIM_RESOURCE_SEARCH_ASHA;
  CHECK_OK(datamunge_optim_resource_search(start, advance, NULL, &c, &o, &r));
  CHECK(r.has_best && r.consumed <= 100 && r.trace_size == 5);
  CHECK(r.trace[0].completion == 1.0); /* default duration = incremental resource */
  datamunge_optim_ResourceSearchResult_free(&r);
  datamunge_optim_ResourceSearchResult_free(NULL);

  CHECK_STATUS(datamunge_optim_resource_search(start, advance, bad_duration, &c, &o, &r), DATAMUNGE_DOMAIN_ERROR);
  CHECK_STR(datamunge_last_error(), "Invalid virtual ASHA duration");
  CHECK_STATUS(datamunge_optim_resource_search(start, nan_advance, NULL, &c, &o, &r), DATAMUNGE_DOMAIN_ERROR);
  CHECK_STR(datamunge_last_error(), "Nonfinite resource search loss");
  counter failing = {0, 0, 3};
  CHECK_STATUS(datamunge_optim_resource_search(start, advance, NULL, &failing, &o, &r), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "user failure");
  CHECK(r.trace == NULL && r.evaluations == 0);

  CHECK_STATUS(datamunge_optim_resource_search(NULL, advance, NULL, &c, &o, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Invalid resource search callbacks or controls");
  o.reduction = 1;
  CHECK_STATUS(datamunge_optim_resource_search(start, advance, NULL, &c, &o, &r), DATAMUNGE_INVALID_ARGUMENT);
  o = defaults();
  o.method = 7;
  CHECK_STATUS(datamunge_optim_resource_search(start, advance, NULL, &c, &o, &r), DATAMUNGE_INVALID_ARGUMENT);
  return check_finish();
}
