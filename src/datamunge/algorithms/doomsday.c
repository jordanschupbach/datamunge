/** @file doomsday.c
 *  @brief Exact floor-based Doomsday arithmetic and Gregorian-validated month references.
 */
#include <datamunge/algorithms/doomsday.h>
#include <datamunge/algorithms/zeller.h>
#include <stdint.h>

/** @brief Remainder of @p value modulo a small positive @p modulus, in [0, modulus-1]. */
static int residue(int64_t value, int modulus) { return (int)((value % modulus + modulus) % modulus); }

/** @brief Floor division of @p value by a positive @p divisor. */
static int64_t floor_div(int64_t value, int divisor) { return value / divisor - (value % divisor < 0 ? 1 : 0); }

/** @brief Anchor day of a valid month (leap-adjusted January/February). */
static int reference(int month, bool leap) {
  static const int days[12] = {3, 28, 14, 4, 9, 6, 11, 8, 5, 10, 7, 12};
  return days[month - 1] + (leap && month <= 2 ? 1 : 0);
}

bool datamunge_algorithms_doomsday_is_leap(int year) { return (year % 4 == 0 && year % 100 != 0) || year % 400 == 0; }

datamunge_algorithms_DoomsdayYear datamunge_algorithms_doomsday_year_trace(int year) {
  datamunge_algorithms_DoomsdayYear t = {0};
  t.year = year;
  t.leap = datamunge_algorithms_doomsday_is_leap(year);
  const int64_t century = floor_div(year, 100);
  t.century = (int)century;
  t.century_mod4 = residue(century, 4);
  t.century_anchor = (5 * t.century_mod4 + 2) % 7;
  t.year_in_century = (int)((int64_t)year - 100 * century);
  t.leap_quarters = t.year_in_century / 4;
  t.dozens = t.year_in_century / 12;
  t.dozen_remainder = t.year_in_century % 12;
  t.dozen_quarters = t.dozen_remainder / 4;
  t.doomsday = (t.century_anchor + t.year_in_century + t.leap_quarters) % 7;
  return t;
}

int datamunge_algorithms_doomsday_of_year(int year) { return datamunge_algorithms_doomsday_year_trace(year).doomsday; }

datamunge_status datamunge_algorithms_doomsday_date_trace(int year, int month, int day,
                                                         datamunge_algorithms_DoomsdayTrace* out) {
  int last = 0;
  DATAMUNGE_TRY(datamunge_algorithms_gregorian_month_days(year, month, &last));
  if (day < 1 || day > last) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "doomsday_weekday: invalid day of month");
  datamunge_algorithms_DoomsdayTrace t = {0};
  t.year = datamunge_algorithms_doomsday_year_trace(year);
  t.month = month;
  t.day = day;
  t.reference_day = reference(month, t.year.leap);
  t.offset = day - t.reference_day;
  t.weekday = residue((int64_t)t.year.doomsday + t.offset, 7);
  *out = t;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_doomsday_weekday(int year, int month, int day, int* out) {
  datamunge_algorithms_DoomsdayTrace t;
  DATAMUNGE_TRY(datamunge_algorithms_doomsday_date_trace(year, month, day, &t));
  *out = t.weekday;
  return DATAMUNGE_OK;
}

const char* datamunge_algorithms_doomsday_day_name(int w) {
  static const char* const names[7] = {"Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"};
  return names[residue(w, 7)];
}

void datamunge_algorithms_doomsday_month_anchors(int year, datamunge_algorithms_DoomsdayAnchor out[12]) {
  const datamunge_algorithms_DoomsdayYear y = datamunge_algorithms_doomsday_year_trace(year);
  int preceding = 0;
  for (int month = 1; month <= 12; ++month) {
    const int day = reference(month, y.leap);
    int weekday = 0, days = 0;
    (void)datamunge_algorithms_doomsday_weekday(year, month, day, &weekday);
    out[month - 1].month = month;
    out[month - 1].day = day;
    out[month - 1].day_of_year = preceding + day;
    out[month - 1].weekday = weekday;
    (void)datamunge_algorithms_gregorian_month_days(year, month, &days);
    preceding += days;
  }
}
