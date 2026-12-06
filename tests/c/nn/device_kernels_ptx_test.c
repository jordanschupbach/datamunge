#include "../../../src/datamunge/nn/device_kernels_ptx.h"

#include "../check.h"

int main(void) {
  const char* ptx = datamunge_nn_inference_ptx;
  CHECK(strlen(ptx) == sizeof(datamunge_nn_inference_ptx) - 1);
  CHECK(strncmp(ptx, ".version ", sizeof(".version ") - 1) == 0);
  const char* entries[] = {
      ".entry add_f32(", ".entry relu_f32(", ".entry im2col_f32(", ".entry batch_norm_f32(",
      ".entry global_average_f32(", ".entry copy_block_f32(", ".entry pad_constant_f32(", ".entry max_pool_f32(",
      ".entry add_f64(", ".entry relu_f64(", ".entry im2col_f64(", ".entry batch_norm_f64(",
      ".entry global_average_f64(", ".entry copy_block_f64(", ".entry pad_constant_f64(", ".entry max_pool_f64("};
  for (size_t i = 0; i < sizeof(entries) / sizeof(*entries); ++i) CHECK_CONTAINS(ptx, entries[i]);
  return check_finish();
}
