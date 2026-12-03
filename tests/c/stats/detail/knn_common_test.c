/* C tests for stats/detail/knn_common (scaling, leave-one-out multipliers and neighbour order). */
#include <datamunge/stats/detail/knn_common.h>

#include "../../check.h"

#include <math.h>
#include <stdint.h>

int main(void) {
  /* Four rows, two columns; the second column is constant. */
  const double       data[8] = {0.0, 5.0, 1.0, 5.0, 2.0, 5.0, 3.0, 5.0};
  datamunge_cmat_f64 X       = datamunge_cmat_f64_of(data, 4, 2);
  double             mean[2], scale[2], ss[2], mult[2], loo[2], dist[4];
  size_t             idx[4], count = 99;
  const double       q[2] = {1.0, 5.0};

  datamunge_stats_detail_knn_scaling(X, 1, mean, scale, ss);
  CHECK(mean[0] == 1.5 && mean[1] == 5.0);
  CHECK(ss[0] == 5.0 && ss[1] == 0.0);
  CHECK_NEAR(scale[0], sqrt(1.25), 1e-15);
  CHECK(scale[1] == 1.0);
  datamunge_stats_detail_knn_scaling(X, 0, mean, scale, ss);
  CHECK(mean[0] == 0.0 && scale[0] == 1.0 && ss[0] == 0.0);

  datamunge_stats_detail_knn_scaling(X, 1, mean, scale, ss);
  datamunge_stats_detail_knn_multipliers(scale, 2, mult);
  CHECK_NEAR(mult[0], 1.0 / sqrt(1.25), 1e-15);
  /* Without row 3 the first column is {0, 1, 2}: population sd sqrt(2/3). */
  datamunge_stats_detail_knn_loo_multipliers(mean, scale, ss, X, 3, 1, loo);
  CHECK_NEAR(loo[0], 1.0 / sqrt(2.0 / 3.0), 1e-12);
  CHECK(loo[1] == 1.0);
  datamunge_stats_detail_knn_loo_multipliers(mean, scale, ss, X, 3, 0, loo);
  CHECK(loo[0] == 1.0 && loo[1] == 1.0);

  /* Rows 0 and 2 tie at distance 1 from the query: row order breaks the tie. */
  mult[0] = mult[1] = 1.0;
  CHECK_OK(datamunge_stats_detail_knn_nearest(X, q, DATAMUNGE_STATS_DISTANCE_METRIC_EUCLIDEAN, 3, mult, SIZE_MAX, dist,
                                              idx, &count));
  CHECK(count == 3 && idx[0] == 1 && idx[1] == 0 && idx[2] == 2);
  CHECK(dist[0] == 0.0 && dist[1] == 1.0 && dist[2] == 1.0);
  CHECK_OK(datamunge_stats_detail_knn_nearest(X, q, DATAMUNGE_STATS_DISTANCE_METRIC_MANHATTAN, 10, mult, 1, dist, idx,
                                              &count));
  CHECK(count == 3 && idx[0] == 0 && idx[1] == 2 && idx[2] == 3 && dist[2] == 2.0);

  CHECK(datamunge_stats_detail_knn_weight(0.5, 0) == 1.0);
  CHECK_NEAR(datamunge_stats_detail_knn_weight(0.5, 1), 2.0, 1e-10);
  return check_finish();
}
