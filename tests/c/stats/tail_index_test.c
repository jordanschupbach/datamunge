/* C tests for datamunge/stats/tail_index.h. */
#include <datamunge/stats/tail_index.h>

#include <datamunge/base/alloc.h>

#include "../check.h"

int main(void) {
  const double x[] = {64, 1, 8, 2, 128, 4, 32, 16}; /* order does not matter */
  datamunge_stats_TailIndexEstimate e;
  CHECK_OK(datamunge_stats_tail_index(x, 8, 3, DATAMUNGE_STATS_TAIL_INDEX_HILL, 0.95, &e));
  CHECK(e.k == 3 && e.threshold == 16);
  CHECK_NEAR(e.estimate, 2 * log(2.0), 1e-15);
  CHECK_NEAR(e.standard_error, e.estimate / sqrt(3.0), 1e-15);
  CHECK_NEAR(e.upper - e.estimate, 1.959963984540054 * e.standard_error, 1e-9);
  CHECK_NEAR(e.estimate - e.lower, e.upper - e.estimate, 1e-15);

  /* Pickands on a geometric sample with k = 2: log((128-32)/(32-2))/log 2. */
  CHECK_OK(datamunge_stats_tail_index(x, 8, 2, DATAMUNGE_STATS_TAIL_INDEX_PICKANDS, 0.95, &e));
  CHECK_NEAR(e.estimate, log(96.0 / 30.0) / log(2.0), 1e-14);
  CHECK_OK(datamunge_stats_tail_index(x, 8, 4, DATAMUNGE_STATS_TAIL_INDEX_MOMENT, 0.9, &e));
  CHECK(isfinite(e.estimate) && e.threshold == 8);

  datamunge_stats_TailIndexEstimate* path = NULL;
  size_t count = 0;
  CHECK_OK(datamunge_stats_tail_index_path(x, 8, DATAMUNGE_STATS_TAIL_INDEX_HILL, 1, 5, 0.95, &path, &count));
  CHECK(count == 5 && path[0].k == 1 && path[4].k == 5);
  CHECK_NEAR(path[2].estimate, 2 * log(2.0), 1e-15);
  datamunge_free(path);
  /* k_max is clipped to n - 1 = 7, and the threshold x[0] = 1 > 0 keeps all k. */
  CHECK_OK(datamunge_stats_tail_index_path(x, 8, DATAMUNGE_STATS_TAIL_INDEX_HILL, 1, 100, 0.95, &path, &count));
  CHECK(count == 7);
  datamunge_free(path);
  /* A nonpositive threshold stops the path. */
  const double z[] = {-1, 0, 1, 2, 3};
  CHECK_OK(datamunge_stats_tail_index_path(z, 5, DATAMUNGE_STATS_TAIL_INDEX_HILL, 1, 4, 0.95, &path, &count));
  CHECK(count == 2);
  datamunge_free(path);
  CHECK_OK(datamunge_stats_tail_index_path(z, 1, DATAMUNGE_STATS_TAIL_INDEX_HILL, 1, 4, 0.95, &path, &count));
  CHECK(count == 0 && path == NULL);

  double q = 0;
  CHECK_OK(datamunge_stats_weissman_quantile(x, 8, 3, 0.01, &q));
  CHECK_NEAR(q, 16 * pow(4.0 / (9 * 0.01), 2 * log(2.0)), 1e-9);
  CHECK(q > 128);

  /* Errors. */
  CHECK_STATUS(datamunge_stats_weissman_quantile(x, 8, 3, 1.0, &q), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "weissman_quantile: p must be in (0, 1)");
  CHECK_STATUS(datamunge_stats_tail_index(x, 8, 3, DATAMUNGE_STATS_TAIL_INDEX_PICKANDS, 0.95, &e),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "tail_index: k out of range for this method and sample size");
  CHECK_STATUS(datamunge_stats_tail_index(z, 5, 4, DATAMUNGE_STATS_TAIL_INDEX_HILL, 0.95, &e),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "tail_index: Hill and moment estimators need a positive threshold X_{n-k}");
  const double bad[] = {1, NAN, 3};
  CHECK_STATUS(datamunge_stats_tail_index(bad, 3, 1, DATAMUNGE_STATS_TAIL_INDEX_HILL, 0.95, &e),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "tail_index: data must be finite");
  CHECK_STATUS(datamunge_stats_tail_index(x, 8, 1, DATAMUNGE_STATS_TAIL_INDEX_HILL, 1.0, &e),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "tail_index: confidence must be in (0, 1)");
  CHECK_STATUS(datamunge_stats_tail_index_path(x, 8, DATAMUNGE_STATS_TAIL_INDEX_MOMENT, 1, 4, 0.95, &path, &count),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "tail_index_path: need lowest admissible k <= k_min <= k_max");
  return check_finish();
}
