/** @file cocktail_shaker_sort_test.c
 *  @brief Check stable identities, inclusive windows, and traced work. */
#include <datamunge/algorithms/cocktail_shaker_sort.h>

#include "../check.h"

static datamunge_status observe(void* userdata, datamunge_algorithms_CocktailSortPass pass, const int* values,
                                const size_t* indices, size_t count) {
  size_t* scans = userdata;
  CHECK(count == 3);
  CHECK(pass.forward == (*scans % 2 == 0));
  if (*scans == 0) {
    CHECK(pass.lo == 0 && pass.hi == 2 && pass.next_lo == 0 && pass.next_hi == 1);
    CHECK(pass.swaps == 1 && indices[2] == 1);
  } else {
    CHECK(pass.stopped == (*scans == 2) && pass.next_lo == 1 && pass.next_hi == 1);
    CHECK(indices[1] == 0 && indices[2] == 1);
    CHECK(values[0] == 1 && values[1] == 2 && values[2] == 2);
  }
  ++*scans;
  return DATAMUNGE_OK;
}

int main(void) {
  int values[] = {2, 2, 1};
  size_t indices[3], comparisons, swaps, scans = 0;
  CHECK_OK(datamunge_algorithms_cocktail_shaker_sort_trace(values, 3, 3, indices, observe, &scans,
                                                          &comparisons, &swaps));
  CHECK(scans == 3 && comparisons == 3 && swaps == 2);
  CHECK(indices[0] == 2 && indices[1] == 0 && indices[2] == 1);
  CHECK_STATUS(datamunge_algorithms_cocktail_shaker_sort_trace(NULL, 0, 0, NULL, NULL, NULL, NULL, NULL),
               DATAMUNGE_INVALID_ARGUMENT);
  int reversed[] = {3, 2, 1};
  CHECK_STATUS(datamunge_algorithms_cocktail_shaker_sort_trace(reversed, 3, 1, indices, NULL, NULL, NULL, NULL),
               DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "cocktail sort pass limit");
  datamunge_algorithms_cocktail_shaker_sort(reversed, 3);
  CHECK(reversed[0] == 1 && reversed[1] == 2 && reversed[2] == 3);
  return check_finish();
}
