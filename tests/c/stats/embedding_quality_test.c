/** @file embedding_quality_test.c
 *  @brief The C trustworthiness, continuity, co-ranking matrix and neighbourhood curves. */
#include <datamunge/stats/embedding_quality.h>

#include "../check.h"

int main(void) {
  /* Six points on a line; an identical embedding keeps every neighbourhood. */
  const double line[] = {0, 1, 2, 3, 4, 5};
  const double perm[] = {0, 5, 1, 4, 2, 3};
  datamunge_cmat_f64 x = {line, 6, 1, 1, 1}, same = {line, 6, 1, 1, 1}, y = {perm, 6, 1, 1, 1};
  double t = 0, c = 0;
  CHECK_OK(datamunge_stats_trustworthiness(x, same, 2, &t));
  CHECK_OK(datamunge_stats_continuity(x, same, 2, &c));
  CHECK(t == 1 && c == 1);
  CHECK_OK(datamunge_stats_trustworthiness(x, y, 2, &t));
  CHECK(t < 1 && t >= 0);

  double q[25];
  CHECK_OK(datamunge_stats_co_ranking_matrix(x, same, q));
  double diag = 0, total = 0;
  for (int a = 0; a < 5; ++a)
    for (int b = 0; b < 5; ++b) {
      total += q[a * 5 + b];
      if (a == b) diag += q[a * 5 + b];
    }
  CHECK(total == 30 && diag == 30); /* n (n - 1) pairs, all on the diagonal */

  double tr[2], co[2], qnx[2];
  CHECK_OK(datamunge_stats_neighbourhood_quality(x, y, 2, tr, co, qnx));
  CHECK_NEAR(tr[1], t, 1e-15);
  CHECK(qnx[0] >= 0 && qnx[0] <= 1);

  CHECK_STATUS(datamunge_stats_trustworthiness(x, same, 3, &t), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "trustworthiness: k must satisfy 1 <= k < n/2");
  datamunge_cmat_f64 short_y = {perm, 5, 1, 1, 1};
  CHECK_STATUS(datamunge_stats_co_ranking_matrix(x, short_y, q), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_stats_neighbourhood_quality(x, y, 0, tr, co, qnx), DATAMUNGE_INVALID_ARGUMENT);
  return check_finish();
}
