#include "../../../src/datamunge/compute/cuda_blas_ptx.h"

#include "../check.h"

int main(void) {
  const char* ptx = datamunge_compute_blas_ptx;
  const size_t length = sizeof(datamunge_compute_blas_ptx) - 1;
  CHECK(memchr(ptx, '\0', length) == NULL);
  CHECK(ptx[length] == '\0');
  if (ptx[length] != '\0') return check_finish();
  CHECK(strncmp(ptx, ".version ", sizeof(".version ") - 1) == 0);
  const char* entries[] = {
      ".entry gemm_f32_128x256(", ".entry gemm_f32_128x128(", ".entry gemm_f32_128x64(",
      ".entry gemm_f32_64x64(", ".entry gemm_f32_128x32(", ".entry gemm_f64_64x32(",
      ".entry reduce_f32(", ".entry reduce_f64("};
  for (size_t i = 0; i < sizeof(entries) / sizeof(*entries); ++i) CHECK_CONTAINS(ptx, entries[i]);
  return check_finish();
}
