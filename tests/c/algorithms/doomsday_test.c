/** @file doomsday_test.c
 *  @brief C tests of the Doomsday rule API (datamunge/algorithms/doomsday.h).
 */
#include <datamunge/algorithms/doomsday.h>
#include <datamunge/algorithms/zeller.h>

#include "../check.h"

int main(void) {
  datamunge_algorithms_DoomsdayYear y = datamunge_algorithms_doomsday_year_trace(2025);
  CHECK(y.century == 20 && y.century_anchor == 2 && y.year_in_century == 25 && y.doomsday == 5 && !y.leap);
  CHECK(y.dozens == 2 && y.dozen_remainder == 1 && y.dozen_quarters == 0 && y.leap_quarters == 6);
  y = datamunge_algorithms_doomsday_year_trace(-1);
  CHECK(y.century == -1 && y.century_mod4 == 3 && y.year_in_century == 99);
  CHECK(datamunge_algorithms_doomsday_is_leap(2000) && !datamunge_algorithms_doomsday_is_leap(1900));
  CHECK(datamunge_algorithms_doomsday_is_leap(0) && datamunge_algorithms_doomsday_is_leap(-4));
  CHECK(datamunge_algorithms_doomsday_of_year(2000) == 2); /* Tuesday */

  int w = -1;
  CHECK_OK(datamunge_algorithms_doomsday_weekday(1969, 7, 20, &w));
  CHECK(w == 0); /* Sunday */
  CHECK_OK(datamunge_algorithms_doomsday_weekday(2024, 2, 29, &w));
  CHECK(w == 4); /* Thursday */
  CHECK_STR(datamunge_algorithms_doomsday_day_name(w), "Thursday");
  CHECK_STR(datamunge_algorithms_doomsday_day_name(-1), "Saturday");

  /* Agrees with Zeller (Saturday = 0) on a range of dates. */
  int agree = 1;
  for (int year = -500; year <= 2500; year += 7)
    for (int month = 1; month <= 12; ++month) {
      int z = 0;
      CHECK_OK(datamunge_algorithms_doomsday_weekday(year, month, 13, &w));
      CHECK_OK(datamunge_algorithms_zeller_gregorian(year, month, 13, &z));
      if ((z + 6) % 7 != w) agree = 0;
    }
  CHECK(agree);

  datamunge_algorithms_DoomsdayTrace t;
  CHECK_OK(datamunge_algorithms_doomsday_date_trace(2024, 1, 1, &t));
  CHECK(t.reference_day == 4 && t.offset == -3 && t.weekday == 1);

  CHECK_STATUS(datamunge_algorithms_doomsday_weekday(2023, 2, 29, &w), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "doomsday_weekday: invalid day of month");
  CHECK_STATUS(datamunge_algorithms_doomsday_date_trace(2023, 13, 1, &t), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "gregorian_month_days: month outside [1,12]");

  datamunge_algorithms_DoomsdayAnchor a[12];
  datamunge_algorithms_doomsday_month_anchors(2024, a);
  int same = 1;
  for (int i = 0; i < 12; ++i)
    if (a[i].month != i + 1 || a[i].weekday != datamunge_algorithms_doomsday_of_year(2024)) same = 0;
  CHECK(same);
  CHECK(a[0].day == 4 && a[1].day == 29 && a[1].day_of_year == 60 && a[11].day_of_year == 347);
  return check_finish();
}
