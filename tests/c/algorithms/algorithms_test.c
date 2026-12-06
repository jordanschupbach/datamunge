#include <datamunge/algorithms/algorithms.h>

#include "../check.h"

int main(void) {
  CHECK(datamunge_algorithms_binary_gcd(84, 30) == 6);
  datamunge_algorithms_EasterDate date = {0};
  CHECK_OK(datamunge_algorithms_computus_gregorian(2026, &date));
  CHECK(date.month == 4 && date.day == 5);
  datamunge_algorithms_ZArrayStats stats = {0};
  CHECK_OK(datamunge_algorithms_z_array_stats(datamunge_text_of("ababa"), &stats));
  datamunge_algorithms_ZArrayStats_free(&stats);
  return check_finish();
}
