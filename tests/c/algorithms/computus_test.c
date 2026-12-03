/* C tests for datamunge/algorithms/computus.h. */
#include "../check.h"

#include <datamunge/algorithms/computus.h>

int main(void) {
  datamunge_algorithms_EasterDate d;
  CHECK_OK(datamunge_algorithms_computus_gregorian(2024, &d));
  CHECK(d.month == 3 && d.day == 31);
  CHECK_OK(datamunge_algorithms_computus_gregorian(2025, &d));
  CHECK(d.month == 4 && d.day == 20);
  CHECK_OK(datamunge_algorithms_computus_gregorian(1818, &d));
  CHECK(d.month == 3 && d.day == 22);
  CHECK_OK(datamunge_algorithms_computus_gregorian(1943, &d));
  CHECK(d.month == 4 && d.day == 25);
  CHECK_STATUS(datamunge_algorithms_computus_gregorian(0, &d), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Gregorian computus requires a positive year");

  datamunge_algorithms_ComputusGregorianTrace t;
  CHECK_OK(datamunge_algorithms_computus_gregorian_trace(2024, &t));
  CHECK(t.a == 10 && t.b == 20 && t.c == 24 && t.march_day == 31 && t.date.day == 31);

  datamunge_algorithms_EasterRangeSummary s;
  CHECK_OK(datamunge_algorithms_computus_gregorian_summary(1800, 2000, 1000, &s));
  CHECK(s.year_count == 201 && s.earliest.month == 3 && s.earliest.day == 22 && s.earliest_year == 1818);
  CHECK(s.latest.month == 4 && s.latest.day == 25 && s.latest_year == 1886 && s.spread_days == 34);
  uint64_t total = 0;
  for (int i = 0; i < 35; ++i) total += s.date_counts[i];
  CHECK(total == 201);
  CHECK_STATUS(datamunge_algorithms_computus_gregorian_summary(1800, 2000, 100, &s), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Gregorian computus complete year limit");
  CHECK_STATUS(datamunge_algorithms_computus_gregorian_summary(2000, 1800, 1000, &s), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Gregorian computus requires ordered years and a positive cap");
  return check_finish();
}
