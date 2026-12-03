/** @file zeller.c
 *  @brief Floor-based Gregorian arithmetic behind datamunge/algorithms/zeller.h. */
#include <datamunge/algorithms/zeller.h>
#include <limits.h>
#include <math.h>

/** @brief Divides by a positive integer, rounding down. */
static int64_t floor_div(int64_t a, int64_t b) { return a / b - (a % b < 0 ? 1 : 0); }

/** @brief Month length without status (month already valid). */
static int month_days(int year, int month) {
  static const int lengths[] = {31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
  const int leap = year % 4 == 0 && (year % 100 != 0 || year % 400 == 0);
  return lengths[month - 1] + (month == 2 && leap ? 1 : 0);
}

datamunge_status datamunge_algorithms_gregorian_month_days(int year, int month, int* out) {
  if (month < 1 || month > 12)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "gregorian_month_days: month outside [1,12]");
  *out = month_days(year, month);
  return DATAMUNGE_OK;
}

/** @brief Validates a date (day < 1 first, then the month, then the day's upper bound). */
static datamunge_status validate_date(int year, int month, int day) {
  int days = 0;
  if (day >= 1) DATAMUNGE_TRY(datamunge_algorithms_gregorian_month_days(year, month, &days));
  if (day < 1 || day > days) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "zeller_gregorian: invalid day of month");
  return DATAMUNGE_OK;
}

/** @brief The six signed summands; returns their sum. */
static int64_t congruence_terms(int year, int month, int day, int64_t t[6]) {
  int64_t y = year;
  if (month < 3) {
    month += 12;
    --y;
  }
  t[0] = day;
  t[1] = 13 * (month + 1) / 5;
  t[2] = y;
  t[3] = floor_div(y, 4);
  t[4] = -floor_div(y, 100);
  t[5] = floor_div(y, 400);
  int64_t sum = 0;
  for (int i = 0; i < 6; ++i) sum += t[i];
  return sum;
}

/** @brief Zeller code of a valid date. */
static int zeller_code(int year, int month, int day) {
  int64_t t[6];
  const int64_t sum = congruence_terms(year, month, day, t);
  return (int)((sum % 7 + 7) % 7);
}

datamunge_status datamunge_algorithms_zeller_gregorian(int year, int month, int day, int* out) {
  DATAMUNGE_TRY(validate_date(year, month, day));
  *out = zeller_code(year, month, day);
  return DATAMUNGE_OK;
}

const char* datamunge_algorithms_zeller_day_name(int h) {
  static const char* names[] = {"Saturday", "Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday"};
  return names[(h % 7 + 7) % 7];
}

const char* datamunge_algorithms_zeller_term_name(size_t index) {
  static const char* names[] = {"day",           "month term",         "shifted year", "leap quarters",
                                "century correction", "four centuries", "sum",          "weekday code"};
  return index < DATAMUNGE_ALGORITHMS_ZELLER_TERM_COUNT ? names[index] : NULL;
}

datamunge_status datamunge_algorithms_zeller_terms(int year, int month, int day, int64_t out[8]) {
  DATAMUNGE_TRY(validate_date(year, month, day));
  const int64_t sum = congruence_terms(year, month, day, out);
  out[6] = sum;
  out[7] = (sum % 7 + 7) % 7;
  return DATAMUNGE_OK;
}

/** @brief Checks and converts a numeric cell to int. */
static datamunge_status calendar_integer(double value, int* out) {
  if (!isfinite(value) || value != floor(value) || value < INT_MIN || value > INT_MAX)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "gregorian_month_features: expected integer year/month in int range");
  *out = (int)value;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_gregorian_month_features(const double* years, const uint8_t* year_valid,
                                                               const double* months, const uint8_t* month_valid,
                                                               size_t n, double* calendar_days, double* weekdays,
                                                               double* weekend_days, double* start_weekday_code) {
  for (size_t r = 0; r < n; ++r) {
    int year = 0, month = 0;
    if (year_valid && !year_valid[r])
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "NullableColumn::at cannot access null value");
    DATAMUNGE_TRY(calendar_integer(years[r], &year));
    if (month_valid && !month_valid[r])
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "NullableColumn::at cannot access null value");
    DATAMUNGE_TRY(calendar_integer(months[r], &month));
    int days = 0, first = 0;
    DATAMUNGE_TRY(datamunge_algorithms_gregorian_month_days(year, month, &days));
    DATAMUNGE_TRY(datamunge_algorithms_zeller_gregorian(year, month, 1, &first));
    int weekend = 2 * (days / 7);
    for (int i = 0; i < days % 7; ++i) weekend += (first + i) % 7 <= 1;
    calendar_days[r] = days;
    weekdays[r] = days - weekend;
    weekend_days[r] = weekend;
    start_weekday_code[r] = first;
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_zeller_cycle_counts(int day, int start_year, double counts[7],
                                                          double proportions[7]) {
  if (day < 1 || day > 31 || start_year > INT_MAX - 399)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "zeller_cycle_counts: invalid day or overflowing year range");
  int c[7] = {0, 0, 0, 0, 0, 0, 0};
  for (int offset = 0; offset < 400; ++offset)
    for (int month = 1; month <= 12; ++month)
      if (day <= month_days(start_year + offset, month)) ++c[zeller_code(start_year + offset, month, day)];
  double total = 0.0;
  for (int h = 0; h < 7; ++h) total = total + c[h];
  for (int h = 0; h < 7; ++h) {
    counts[h] = c[h];
    proportions[h] = c[h] / total;
  }
  return DATAMUNGE_OK;
}
