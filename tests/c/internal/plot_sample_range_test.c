/** @file plot_sample_range_test.c
 *  @brief Checks the traversal order of the native plot extrema helper.
 */
#include "../../../src/datamunge/plot/detail/sample_range.h"
#include "../check.h"

#include <math.h>

int main(void) {
  double range[2];
  const double zeros[] = {-0.0, 0.0, -0.0, 0.0};
  datamunge_plot_sample_range(datamunge_cvec_f64_of(zeros, 4), range);
  CHECK(range[0] == 0 && signbit(range[0]));
  CHECK(range[1] == 0 && !signbit(range[1]));
  datamunge_plot_sample_range((datamunge_cvec_f64){zeros + 3, 4, -1}, range);
  CHECK(range[0] == 0 && !signbit(range[0]));
  CHECK(range[1] == 0 && signbit(range[1]));

  const double numbers[] = {3, 0, -2, 0, 1, 0, 4};
  datamunge_plot_sample_range((datamunge_cvec_f64){numbers, 4, 2}, range);
  CHECK(range[0] == -2 && range[1] == 4);
  datamunge_plot_sample_range(datamunge_cvec_f64_of(numbers, 7), range);
  CHECK(range[0] == -2 && range[1] == 4);
  datamunge_plot_sample_range(datamunge_cvec_f64_of(numbers, 1), range);
  CHECK(range[0] == 3 && range[1] == 3);
  return check_finish();
}
