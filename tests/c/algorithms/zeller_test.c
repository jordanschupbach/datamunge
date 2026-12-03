/** @file zeller_test.c
 *  @brief The C calendar API: month lengths, Zeller codes, terms, features and cycle counts. */
#include <datamunge/algorithms/zeller.h>
#include <math.h>
#include <stdint.h>

#include "../check.h"

int main(void) {
  int v = 0;
  CHECK_OK(datamunge_algorithms_gregorian_month_days(1900, 2, &v));
  CHECK(v == 28);
  CHECK_OK(datamunge_algorithms_gregorian_month_days(2000, 2, &v));
  CHECK(v == 29);
  CHECK_OK(datamunge_algorithms_gregorian_month_days(0, 2, &v));
  CHECK(v == 29);
  CHECK_STATUS(datamunge_algorithms_gregorian_month_days(2000, 13, &v), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "gregorian_month_days: month outside [1,12]");

  CHECK_OK(datamunge_algorithms_zeller_gregorian(2000, 1, 1, &v));
  CHECK(v == 0); /* Saturday */
  CHECK_OK(datamunge_algorithms_zeller_gregorian(1970, 1, 1, &v));
  CHECK(v == 5); /* Thursday */
  CHECK_STATUS(datamunge_algorithms_zeller_gregorian(2001, 2, 29, &v), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "zeller_gregorian: invalid day of month");
  CHECK_STATUS(datamunge_algorithms_zeller_gregorian(2001, 0, 0, &v), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "zeller_gregorian: invalid day of month");

  CHECK_STR(datamunge_algorithms_zeller_day_name(-1), "Friday");
  CHECK_STR(datamunge_algorithms_zeller_day_name(7), "Saturday");
  CHECK_STR(datamunge_algorithms_zeller_term_name(7), "weekday code");
  CHECK(datamunge_algorithms_zeller_term_name(8) == NULL);

  int64_t t[8];
  CHECK_OK(datamunge_algorithms_zeller_terms(1949, 1, 1, t));
  CHECK(t[0] == 1 && t[1] == 36 && t[2] == 1948 && t[3] == 487 && t[4] == -19 && t[5] == 4);
  CHECK(t[6] == 2457 && t[7] == 0);

  const double years[] = {2024, 1900, 2.5};
  const double months[] = {2, 2, 1};
  double days[3], wk[3], we[3], st[3];
  CHECK_OK(datamunge_algorithms_gregorian_month_features(years, NULL, months, NULL, 2, days, wk, we, st));
  CHECK(days[0] == 29 && we[0] == 8 && wk[0] == 21 && st[0] == 5);
  CHECK(days[1] == 28 && we[1] == 8 && wk[1] == 20);
  CHECK_STATUS(datamunge_algorithms_gregorian_month_features(years, NULL, months, NULL, 3, days, wk, we, st),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "gregorian_month_features: expected integer year/month in int range");
  const uint8_t valid[] = {1, 0};
  CHECK_STATUS(datamunge_algorithms_gregorian_month_features(years, NULL, months, valid, 2, days, wk, we, st),
               DATAMUNGE_INVALID_ARGUMENT);

  double counts[7], p[7];
  CHECK_OK(datamunge_algorithms_zeller_cycle_counts(13, 2000, counts, p));
  CHECK(counts[6] == 688 && counts[0] == 684);
  double total = 0;
  for (int i = 0; i < 7; ++i) total += counts[i];
  CHECK(total == 4800);
  CHECK_NEAR(p[6], 688.0 / 4800.0, 0);
  CHECK_OK(datamunge_algorithms_zeller_cycle_counts(31, 1, counts, p));
  total = 0;
  for (int i = 0; i < 7; ++i) total += counts[i];
  CHECK(total == 2800);
  CHECK_STATUS(datamunge_algorithms_zeller_cycle_counts(32, 2000, counts, p), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_algorithms_zeller_cycle_counts(1, 2147483647, counts, p), DATAMUNGE_INVALID_ARGUMENT);
  return check_finish();
}
