/** @file image_ops_test.c
 *  @brief Native image sampling, deterministic adjoints, grids and stencil plans. */
#include <datamunge/nn/image_ops.h>
#include "../check.h"

int main(void) {
  datamunge_nn_SamplePlan* plan = NULL;
  const float input[] = {2, 8};
  float out[4], back[2];
  CHECK_OK(datamunge_nn_resize_plan(1, 1, 2, 1, 4, false, false, false, &plan));
  CHECK_OK(datamunge_nn_sample_forward(plan, DATAMUNGE_NN_FLOAT32, 1, input, 0, out));
  CHECK(memcmp(out, (float[]){2, 5, 8, 8}, sizeof out) == 0);
  CHECK_OK(datamunge_nn_sample_adjoint(plan, DATAMUNGE_NN_FLOAT32, 1, (float[]){1, 1, 1, 1}, back));
  CHECK(back[0] == 1.5f && back[1] == 2.5f);
  datamunge_nn_sample_plan_free(plan);

  CHECK_OK(datamunge_nn_crop_resize_plan(1, 1, 2, (float[]){-1, -1, -1, -1}, (int64_t[]){0}, 1, 1, 1,
                                        false, &plan));
  CHECK_OK(datamunge_nn_sample_forward(plan, DATAMUNGE_NN_FLOAT32, 1, input, 99, out));
  CHECK(out[0] == 99);
  CHECK_OK(datamunge_nn_sample_adjoint(plan, DATAMUNGE_NN_FLOAT32, 1, (float[]){2}, back));
  CHECK(back[0] == 0 && back[1] == 0);
  datamunge_nn_sample_plan_free(plan);

  CHECK_OK(datamunge_nn_crop_resize_plan(1, 1, 2, (float[]){0, NAN, 0, 1}, (int64_t[]){0}, 1, 1, 1,
                                        false, &plan));
  CHECK_OK(datamunge_nn_sample_forward(plan, DATAMUNGE_NN_FLOAT32, 1, input, -7, out));
  CHECK(out[0] == -7);
  datamunge_nn_sample_plan_free(plan);

  const datamunge_nn_PointSampler sampler = datamunge_nn_normalized_sampler(1, 2, true, false, false);
  const datamunge_nn_PointShape shape = {1, 1, 1, 0, 0, DATAMUNGE_NN_FLOAT32};
  const float grid[] = {0, 0}, gradient[] = {2};
  CHECK_OK(datamunge_nn_points_sample(&sampler, shape, input, grid, out));
  CHECK(out[0] == 5);
  CHECK_OK(datamunge_nn_points_adjoint(&sampler, shape, gradient, grid, back));
  CHECK(back[0] == 1 && back[1] == 1);
  CHECK_OK(datamunge_nn_points_grid_gradient(&sampler, shape, input, grid, gradient, back));
  CHECK(back[0] == 6 && back[1] == 0);

  double affine[6];
  CHECK_OK(datamunge_nn_affine_grid_base(1, 2, false, DATAMUNGE_NN_FLOAT64, affine));
  CHECK(memcmp(affine, (double[]){-.5, 0, 1, .5, 0, 1}, sizeof affine) == 0);
  int64_t expanded[6], perm[6], reshaped[4];
  CHECK_OK(datamunge_nn_space_depth_plan((int64_t[]){1, 2, 6, 2}, 2, false, true, expanded, perm, reshaped));
  CHECK(memcmp(reshaped, (int64_t[]){1, 1, 3, 8}, sizeof reshaped) == 0 && perm[3] == 5);
  CHECK_STATUS(datamunge_nn_space_depth_plan((int64_t[]){1, 2, 6, 2}, 2, true, false, expanded, perm, reshaped),
               DATAMUNGE_INVALID_ARGUMENT);

  datamunge_nn_DeformablePlan stencil;
  CHECK_OK(datamunge_nn_deformable_plan(3, 4, 2, 2, 1, 1, 1, 1, &stencil));
  CHECK(stencil.height == 4 && stencil.width == 5 && stencil.taps == 4);
  float x[80], y[80];
  CHECK_OK(datamunge_nn_deformable_base(&stencil, DATAMUNGE_NN_FLOAT32, x, y));
  CHECK(memcmp(x, (float[]){-1, 0, -1, 0}, 4 * sizeof(float)) == 0);
  CHECK(memcmp(y, (float[]){-1, -1, 0, 0}, 4 * sizeof(float)) == 0);
  return check_finish();
}
