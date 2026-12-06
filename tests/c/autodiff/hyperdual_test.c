/** @file hyperdual_test.c
 *  @brief Second-order arithmetic and mixed partial propagation through the C API. */
#include <datamunge/autodiff/hyperdual.h>

#include "../check.h"

int main(void) {
  const datamunge_autodiff_HyperDual x = {2.0, 1.0, 0.0, 0.0}, y = {3.0, 0.0, 1.0, 0.0};
  const datamunge_autodiff_HyperDual value =
      datamunge_autodiff_HyperDual_mul(datamunge_autodiff_HyperDual_mul(x, x), y);
  CHECK(value.value == 12.0 && value.eps1 == 12.0 && value.eps2 == 4.0 && value.eps1eps2 == 4.0);
  const datamunge_autodiff_HyperDual ratio = datamunge_autodiff_HyperDual_div(x, y);
  CHECK_NEAR(ratio.value, 2.0 / 3.0, 1e-15);
  CHECK_NEAR(ratio.eps1, 1.0 / 3.0, 1e-15);
  CHECK_NEAR(ratio.eps2, -2.0 / 9.0, 1e-15);
  CHECK_NEAR(ratio.eps1eps2, -1.0 / 9.0, 1e-15);
  const datamunge_autodiff_HyperDual cube = datamunge_autodiff_HyperDual_pow(
      (datamunge_autodiff_HyperDual){2.0, 1.0, 1.0, 0.0}, 3.0);
  CHECK(cube.value == 8.0 && cube.eps1 == 12.0 && cube.eps2 == 12.0 && cube.eps1eps2 == 12.0);
  return check_finish();
}
