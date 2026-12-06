/** @file dual_test.c
 *  @brief First-order arithmetic through the standalone C API. */
#include <datamunge/autodiff/dual.h>

#include "../check.h"

int main(void) {
  const datamunge_autodiff_Dual x = {2.0, 1.0}, y = {4.0, -2.0};
  datamunge_autodiff_Dual product = datamunge_autodiff_Dual_mul(x, y);
  CHECK(product.value == 8.0 && product.derivative == 0.0);
  datamunge_autodiff_Dual ratio = datamunge_autodiff_Dual_div(x, y);
  CHECK(ratio.value == 0.5 && ratio.derivative == 0.5);
  datamunge_autodiff_Dual composed = datamunge_autodiff_Dual_log(datamunge_autodiff_Dual_pow(x, 3));
  CHECK_NEAR(composed.value, log(8.0), 1e-15);
  CHECK_NEAR(composed.derivative, 1.5, 1e-15);
  datamunge_autodiff_Dual corner = datamunge_autodiff_Dual_abs((datamunge_autodiff_Dual){-0.0, 3.0});
  CHECK(!signbit(corner.value) && corner.derivative == 3.0);
  return check_finish();
}
