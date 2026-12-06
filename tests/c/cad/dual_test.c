#include <datamunge/cad/dual.h>

#include "../check.h"

static void check_jacobian(void) {
  datamunge_cad_LocalVars  vars  = {0};
  const datamunge_cad_Dual fixed = datamunge_cad_dual_variable(&vars, 42.0, -1);
  CHECK(fixed.v == 42.0 && vars.count == 0);
  for (int i = 0; i < DATAMUNGE_CAD_DUAL_SLOTS; ++i)
    CHECK(fixed.d[i] == 0.0);

  const datamunge_cad_Dual x = datamunge_cad_dual_variable(&vars, 3.0, 7);
  const datamunge_cad_Dual y = datamunge_cad_dual_variable(&vars, 4.0, 22);
  CHECK(vars.count == 2 && vars.column[0] == 7 && vars.column[1] == 22);
  for (int i = 0; i < DATAMUNGE_CAD_DUAL_SLOTS; ++i) {
    CHECK(x.d[i] == (i == 0));
    CHECK(y.d[i] == (i == 1));
  }

  const datamunge_cad_Dual sum = datamunge_cad_dual_add(x, y);
  CHECK(sum.v == 7.0 && sum.d[0] == 1.0 && sum.d[1] == 1.0);
  const datamunge_cad_Dual difference = datamunge_cad_dual_subtract(x, y);
  CHECK(difference.v == -1.0 && difference.d[0] == 1.0 && difference.d[1] == -1.0);
  const datamunge_cad_Dual product = datamunge_cad_dual_multiply(x, y);
  CHECK(product.v == 12.0 && product.d[0] == 4.0 && product.d[1] == 3.0);
  const datamunge_cad_Dual ratio = datamunge_cad_dual_divide(x, y);
  CHECK(ratio.v == 0.75 && ratio.d[0] == 0.25 && ratio.d[1] == -0.1875);
  const datamunge_cad_Dual length = datamunge_cad_dual_sqrt(
      datamunge_cad_dual_add(datamunge_cad_dual_multiply(x, x), datamunge_cad_dual_multiply(y, y)));
  CHECK(length.v == 5.0);
  CHECK_NEAR(length.d[0], 0.6, 1e-15);
  CHECK_NEAR(length.d[1], 0.8, 1e-15);
  const datamunge_cad_Dual angle = datamunge_cad_dual_atan2(y, x);
  CHECK(angle.v == atan2(4.0, 3.0));
  CHECK_NEAR(angle.d[0], -4.0 / 25.0, 1e-15);
  CHECK_NEAR(angle.d[1], 3.0 / 25.0, 1e-15);

  datamunge_cad_Dual alias = x;
  alias.v                  = datamunge_cad_dual_multiply_into(alias.v, alias.d, y.v, y.d, alias.d);
  CHECK(alias.v == product.v);
  for (int i = 0; i < DATAMUNGE_CAD_DUAL_SLOTS; ++i)
    CHECK(alias.d[i] == product.d[i]);

  for (int i = 2; i < DATAMUNGE_CAD_DUAL_SLOTS; ++i) {
    const datamunge_cad_Dual parameter = datamunge_cad_dual_variable(&vars, 0.1 * i, 1000 + i);
    CHECK(parameter.d[i] == 1.0 && vars.column[i] == 1000 + i);
  }
  const datamunge_cad_Dual excess = datamunge_cad_dual_variable(&vars, 88.0, 765);
  CHECK(excess.v == 88.0 && vars.count == DATAMUNGE_CAD_DUAL_SLOTS);
  for (int i = 0; i < DATAMUNGE_CAD_DUAL_SLOTS; ++i)
    CHECK(excess.d[i] == 0.0);
}

static void check_singular_inputs(void) {
  datamunge_cad_LocalVars  vars = {0};
  const datamunge_cad_Dual zero = datamunge_cad_dual_variable(&vars, 0.0, 1);
  const datamunge_cad_Dual root = datamunge_cad_dual_sqrt(zero);
  CHECK(root.v == 0.0 && root.d[0] == 0.0);
  const datamunge_cad_Dual angle = datamunge_cad_dual_atan2(zero, zero);
  CHECK(angle.v == 0.0 && angle.d[0] == 0.0);
  const datamunge_cad_Dual softened =
      datamunge_cad_dual_smooth_abs(zero, DATAMUNGE_CAD_DUAL_SOFTENING);
  CHECK_NEAR(softened.v, 1e-12, 1e-28);
  CHECK(softened.d[0] == 0.0);
}

int main(void) {
  check_jacobian();
  check_singular_inputs();
  return check_finish();
}
