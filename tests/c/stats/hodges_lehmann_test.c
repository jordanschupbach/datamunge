/* C tests for datamunge/stats/hodges_lehmann.h. */
#include <datamunge/stats/hodges_lehmann.h>

#include "../check.h"

#include <math.h>

int main(void) {
  datamunge_stats_HodgesLehmannOptions o = {.95, DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED,
                                            DATAMUNGE_STATS_HODGES_LEHMANN_AUTOMATIC};
  datamunge_stats_HodgesLehmannResult r;
  /* Symmetric sample around 3: estimate 3. */
  const double x[] = {1, 2, 2.5, 3, 3.5, 4, 5};
  CHECK_OK(datamunge_stats_hodges_lehmann_location(x, 7, &o, &r));
  CHECK(r.exact && r.pair_count == 28);
  CHECK(r.estimate == 3.0);
  CHECK(r.conf_int_lower < 3.0 && r.conf_int_upper > 3.0);
  CHECK(r.lower_rank + r.upper_rank == 29);
  CHECK(r.achieved_conf_level >= .95 && r.achieved_conf_level < 1);
  /* n = 7, two-sided 95%: R's wilcox.test uses the 3rd smallest Walsh average. */
  CHECK(r.lower_rank == 3);
  /* One-sided bounds. */
  o.alternative = DATAMUNGE_STATS_ALTERNATIVE_LESS;
  CHECK_OK(datamunge_stats_hodges_lehmann_location(x, 7, &o, &r));
  CHECK(r.lower_rank == 0 && isinf(r.conf_int_lower) && r.conf_int_lower < 0);
  o.alternative = DATAMUNGE_STATS_ALTERNATIVE_GREATER;
  CHECK_OK(datamunge_stats_hodges_lehmann_location(x, 7, &o, &r));
  CHECK(r.upper_rank == 0 && isinf(r.conf_int_upper));
  /* Shift: y = x - 2 gives shift 2. */
  o.alternative = DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED;
  const double y[] = {-1.1, 0.05, 0.6, 1.2, 1.45, 2.1, 3.05};
  CHECK_OK(datamunge_stats_hodges_lehmann_shift(x, 7, y, 7, &o, &r));
  CHECK(r.exact && r.pair_count == 49);
  CHECK(r.estimate > 1.5 && r.estimate < 2.5);
  /* Normal approximation for ties. */
  const double t[] = {1, 1, 2, 3, 5, 8};
  CHECK_OK(datamunge_stats_hodges_lehmann_location(t, 6, &o, &r));
  CHECK(!r.exact);
  /* Errors. */
  CHECK_STATUS(datamunge_stats_hodges_lehmann_location(x, 1, &o, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "hodges_lehmann_location: need at least two values");
  const double bad[] = {1, NAN};
  CHECK_STATUS(datamunge_stats_hodges_lehmann_shift(x, 7, bad, 2, &o, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "hodges_lehmann: y must be finite");
  CHECK_STATUS(datamunge_stats_hodges_lehmann_shift(x, 0, y, 7, &o, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "hodges_lehmann_shift: both samples must be nonempty");
  o.conf_level = 1;
  CHECK_STATUS(datamunge_stats_hodges_lehmann_location(x, 7, &o, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "hodges_lehmann: conf_level must be in (0, 1)");
  o.conf_level = .9;
  o.alternative = (datamunge_stats_Alternative)7;
  CHECK_STATUS(datamunge_stats_hodges_lehmann_location(x, 7, &o, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "hodges_lehmann: invalid alternative");
  return check_finish();
}
