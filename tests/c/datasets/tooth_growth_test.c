/** @file tooth_growth_test.c
 *  @brief Verify the borrowed ToothGrowth columns. */
#include <datamunge/datasets/tooth_growth.h>
#include "../check.h"

int main(void) {
  const datamunge_datasets_ToothGrowthData data = datamunge_datasets_tooth_growth_data();
  const double doses[] = {0.5, 1.0, 2.0};
  CHECK(data.rows == 60);
  double total = 0;
  for (size_t row = 0; row < data.rows; ++row) {
    CHECK_STR(data.supplement[row], row < 30 ? "VC" : "OJ");
    CHECK(data.dose[row] == doses[(row / 10) % 3]);
    total += data.length[row];
  }
  if (data.rows == 60) {
    CHECK(data.length[0] == 4.2);
    CHECK(data.length[59] == 23.0);
  }
  CHECK_NEAR(total, 1128.8, 1e-9);
  return check_finish();
}
