/** @file staggered_did_test.c
 *  @brief C tests for Callaway-Sant'Anna staggered difference-in-differences. */
#include <datamunge/causal/staggered_did.h>
#include <math.h>
#include "../check.h"

int main(void) {
  /* 6 units x 4 periods (1..4): units 0-1 never treated, 2-3 cohort 3, 4-5 cohort 4. Effect 2 when treated. */
  enum { U = 6, T = 4, N = U * T };
  double unit[N], period[N], cohort[N], y[N];
  const double g[U] = {0, 0, 3, 3, 4, 4};
  for (int i = 0; i < U; ++i)
    for (int t = 0; t < T; ++t) {
      const int r = i * T + t;
      unit[r] = 10 + i;
      period[r] = t + 1;
      cohort[r] = g[i];
      y[r] = 0.5 * i + 1.0 * (t + 1) + (g[i] > 0 && t + 1 >= g[i] ? 2.0 : 0.0) + 0.01 * ((i * 7 + t * 3) % 5);
    }
  datamunge_causal_StaggeredDid r;
  CHECK_OK(datamunge_causal_staggered_did(unit, period, cohort, y, N, NULL, &r));
  CHECK(r.units == 6);
  CHECK(r.group_time_count == 6); /* cohort 3: t=2,3,4; cohort 4: t=2,3,4 */
  CHECK(r.group_time[0].group == 3 && r.group_time[0].time == 2 && r.group_time[0].base == 1);
  CHECK(r.group_time[0].treated == 2 && r.group_time[0].controls == 2);
  CHECK(fabs(r.group_time[1].att - 2.0) < 0.1);
  CHECK(r.event_study_count == 4); /* e = -2, -1, 0, 1 */
  CHECK(r.event_study[0].key == -2 && r.event_study[3].key == 1);
  CHECK(r.by_group_count == 2 && r.by_group[0].key == 3);
  CHECK(fabs(r.simple.att - 2.0) < 0.1);
  CHECK(fabs(r.group_overall.att - 2.0) < 0.1);
  CHECK(r.dynamic_overall.standard_error > 0);
  CHECK(r.simple.lower < r.simple.att && r.simple.att < r.simple.upper);
  datamunge_causal_StaggeredDid_free(&r);
  CHECK(r.group_time == NULL && r.group_time_count == 0);
  datamunge_causal_StaggeredDid_free(NULL);

  datamunge_causal_StaggeredDidOptions o = datamunge_causal_StaggeredDidOptions_default();
  CHECK(o.confidence == 0.95 && o.anticipation == 0);
  o.base_period = DATAMUNGE_CAUSAL_DID_BASE_UNIVERSAL;
  o.control_group = DATAMUNGE_CAUSAL_DID_NOT_YET_TREATED;
  CHECK_OK(datamunge_causal_staggered_did(unit, period, cohort, y, N, &o, &r));
  int zero_base = 0;
  for (size_t k = 0; k < r.group_time_count; ++k)
    if (r.group_time[k].time == r.group_time[k].base) {
      ++zero_base;
      CHECK(r.group_time[k].att == 0 && isnan(r.group_time[k].standard_error));
    }
  CHECK(zero_base == 2);
  datamunge_causal_StaggeredDid_free(&r);

  CHECK_STATUS(datamunge_causal_staggered_did(unit, period, cohort, y, N - 1, NULL, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "staggered_did: the panel must be balanced (every unit in every period once)");
  CHECK_STATUS(datamunge_causal_staggered_did(unit, period, cohort, y, 0, NULL, &r), DATAMUNGE_INVALID_ARGUMENT);
  o.confidence = 1;
  CHECK_STATUS(datamunge_causal_staggered_did(unit, period, cohort, y, N, &o, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "staggered_did: confidence must lie in (0, 1)");
  cohort[1] = 4;
  CHECK_STATUS(datamunge_causal_staggered_did(unit, period, cohort, y, N, NULL, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "staggered_did: cohort must be constant within a unit");
  cohort[1] = 0;
  period[1] = 1;
  period[5] = 2; /* unit 10 has period 1 twice; still 4 distinct periods */
  CHECK_STATUS(datamunge_causal_staggered_did(unit, period, cohort, y, N, NULL, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "staggered_did: duplicate unit-period observation");
  return check_finish();
}
