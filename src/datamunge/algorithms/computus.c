/** @file computus.c
 *  @brief Anonymous Gregorian computus and range summary. */
#include <datamunge/algorithms/computus.h>

#include <string.h>

static datamunge_status validate(int year) {
  if (year < 1) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Gregorian computus requires a positive year");
  return DATAMUNGE_OK;
}

static datamunge_algorithms_ComputusGregorianTrace evaluate(int year) {
  datamunge_algorithms_ComputusGregorianTrace t;
  memset(&t, 0, sizeof t);
  t.year = year;
  t.a = year % 19;
  t.b = year / 100;
  t.c = year % 100;
  t.d = t.b / 4;
  t.e = t.b % 4;
  t.f = (t.b + 8) / 25;
  t.g = (t.b - t.f + 1) / 3;
  t.h = (19 * t.a + t.b - t.d - t.g + 15) % 30;
  t.i = t.c / 4;
  t.k = t.c % 4;
  t.l = (32 + 2 * t.e + 2 * t.i - t.h - t.k) % 7;
  t.m = (t.a + 11 * t.h + 22 * t.l) / 451;
  t.encoding = t.h + t.l - 7 * t.m + 114;
  t.date.month = t.encoding / 31;
  t.date.day = t.encoding % 31 + 1;
  t.uncorrected_march_day = 22 + t.h + t.l;
  t.march_day = t.uncorrected_march_day - 7 * t.m;
  return t;
}

datamunge_status datamunge_algorithms_computus_gregorian(int year, datamunge_algorithms_EasterDate* out) {
  DATAMUNGE_TRY(validate(year));
  *out = evaluate(year).date;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_computus_gregorian_trace(int year, datamunge_algorithms_ComputusGregorianTrace* out) {
  DATAMUNGE_TRY(validate(year));
  *out = evaluate(year);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_computus_gregorian_summary(int first_year, int last_year, size_t max_years,
                                                                 datamunge_algorithms_EasterRangeSummary* out) {
  DATAMUNGE_TRY(validate(first_year));
  DATAMUNGE_TRY(validate(last_year));
  if (last_year < first_year || !max_years)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Gregorian computus requires ordered years and a positive cap");
  const uint64_t count = (uint64_t)last_year - (uint64_t)first_year + 1;
  if (count > (uint64_t)max_years) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Gregorian computus complete year limit");
  datamunge_algorithms_EasterRangeSummary r;
  memset(&r, 0, sizeof r);
  r.first_year = first_year;
  r.last_year = last_year;
  r.year_count = count;
  int earliest = 57, latest = 21;
  for (int year = first_year;; ++year) {
    const datamunge_algorithms_ComputusGregorianTrace t = evaluate(year);
    ++r.date_counts[t.march_day - 22];
    if (t.m) ++r.corrected_years;
    if (t.march_day < earliest) {
      earliest = t.march_day;
      r.earliest_year = year;
      r.earliest = t.date;
    }
    if (t.march_day > latest) {
      latest = t.march_day;
      r.latest_year = year;
      r.latest = t.date;
    }
    if (year == last_year) break;
  }
  r.spread_days = latest - earliest;
  *out = r;
  return DATAMUNGE_OK;
}
