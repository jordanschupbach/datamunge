/** @file base_order_statistic_test.c
 *  @brief Checks ranks and both partitions of the floating-point selection helper.
 */
#include "../../../src/datamunge/base/order_statistic.h"
#include "../check.h"

#include <math.h>

/** @brief Checks one rank and the invariants needed by the adjacent statistic. */
static void check_rank(const double* original, size_t count, size_t rank, double expected) {
  double values[193];
  for (size_t i = 0; i < count; ++i) values[i] = original[i];
  const double chosen = datamunge_select_kth_f64(values, count, rank);
  CHECK(chosen == expected);
  CHECK(values[rank] == expected);
  for (size_t i = 0; i < rank; ++i) CHECK(values[i] <= chosen);
  for (size_t i = rank + 1; i < count; ++i) CHECK(values[i] >= chosen);
}

int main(void) {
  double permutation[193];
  for (size_t i = 0; i < 193; ++i) permutation[i] = (double)((91 * i + 17) % 193);
  check_rank(permutation, 193, 0, 0);
  check_rank(permutation, 193, 71, 71);
  check_rank(permutation, 193, 192, 192);
  for (size_t i = 0; i < 193; ++i) permutation[i] = (double)(192 - i);
  check_rank(permutation, 193, 37, 37);
  /* Place each successive maximum at the pivot position to exhaust the work limit. */
  permutation[0] = 0;
  for (size_t n = 2; n <= 193; ++n) {
    const size_t centre = n / 2;
    for (size_t i = n - 1; i > centre; --i) permutation[i] = permutation[i - 1];
    permutation[centre] = (double)(n - 1);
  }
  check_rank(permutation, 193, 0, 0);
  check_rank(permutation, 193, 71, 71);
  const double ties[] = {INFINITY, 8, 7, 7, -INFINITY, 8, 7, 9};
  check_rank(ties, 8, 0, -INFINITY);
  check_rank(ties, 8, 2, 7);
  check_rank(ties, 8, 6, 9);
  return check_finish();
}
