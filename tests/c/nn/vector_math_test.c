/** @file vector_math_test.c
 *  @brief Check the C vector math entry points used by the C and C++ tensor kernels. */
#include "../../../src/datamunge/nn/vector_math.h"
#include "../check.h"

int main(void) {
  const float floats[] = {16777216.f, 1.f, -16777216.f, 2.f};
  CHECK(datamunge_nn_sum_f32(floats, 4) == 3.0);
  CHECK(datamunge_nn_sum_f64((double[]){0, -1, 1, 2}, 4) == 2.0);
  CHECK(datamunge_nn_max_f32(floats, 4) == 16777216.f);
  CHECK(isnan(datamunge_nn_max_f64((double[]){4, NAN, 10}, 3)));
  float f[] = {0.f, logf(2.f)};
  datamunge_nn_exp_f32(f, f, 2);
  CHECK(f[0] == 1.f && f[1] == 2.f);
  double d[3];
  datamunge_nn_exp_f64((double[]){0, -INFINITY, INFINITY}, d, 3);
  CHECK(d[0] == 1.0 && d[1] == 0.0 && isinf(d[2]));
  datamunge_nn_tanh_f64((double[]){-INFINITY, 0, INFINITY}, d, 3);
  CHECK(d[0] == -1.0 && d[1] == 0.0 && d[2] == 1.0);
  datamunge_nn_tanh_f32((float[]){-INFINITY, INFINITY}, f, 2);
  CHECK(f[0] == -1.f && f[1] == 1.f);
  datamunge_nn_sigmoid_f64((double[]){-1000, 0, 1000}, d, 3);
  CHECK(d[0] == 0.0 && d[1] == 0.5 && d[2] == 1.0);
  datamunge_nn_sigmoid_f32((float[]){0.f, -INFINITY}, f, 2);
  CHECK(f[0] == .5f && f[1] == 0.f);
  return check_finish();
}
