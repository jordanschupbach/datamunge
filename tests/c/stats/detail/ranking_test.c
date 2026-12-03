/* C tests for datamunge/stats/detail/ranking.h. */
#include <datamunge/stats/detail/ranking.h>

#include "../../check.h"

int main(void) {
  const double x[] = {3.0, 1.0, 4.0, 1.0, 5.0, 9.0, 2.0, 6.0, 5.0, 3.0, 5.0};
  double r[11];
  CHECK_OK(datamunge_stats_rank_with_ties(x, 11, r));
  const double expect[] = {4.5, 1.5, 6.0, 1.5, 8.0, 11.0, 3.0, 10.0, 8.0, 4.5, 8.0};
  for (int i = 0; i < 11; ++i) CHECK(r[i] == expect[i]);
  double s = -1;
  CHECK_OK(datamunge_stats_tie_correction_sum(x, 11, &s));
  CHECK(s == 6.0 + 6.0 + 24.0); /* pairs of 1 and 3 (t=2: 6 each), triple of 5 (t=3: 24) */
  CHECK_OK(datamunge_stats_rank_with_ties(x, 0, r));
  CHECK_OK(datamunge_stats_tie_correction_sum(x, 0, &s));
  CHECK(s == 0.0);
  const double distinct[] = {0.5, -2.0, 7.0};
  CHECK_OK(datamunge_stats_rank_with_ties(distinct, 3, r));
  CHECK(r[0] == 2.0 && r[1] == 1.0 && r[2] == 3.0);
  CHECK_OK(datamunge_stats_tie_correction_sum(distinct, 3, &s));
  CHECK(s == 0.0);
  const double same[] = {1.0, 1.0, 1.0, 1.0};
  CHECK_OK(datamunge_stats_rank_with_ties(same, 4, r));
  CHECK(r[0] == 2.5 && r[3] == 2.5);
  CHECK_OK(datamunge_stats_tie_correction_sum(same, 4, &s));
  CHECK(s == 60.0);
  return check_finish();
}
