#include <datamunge/compute/context.h>
#include <stdlib.h>

#include "../check.h"

/** @brief Copy one 32-bit device value and add a by-value kernel argument. */
static const char copy_ptx[] =
    ".version 6.0\n.target sm_50\n.address_size 64\n"
    ".visible .entry bias_add(.param .u64 a,.param .u64 b,.param .u32 bias) {\n"
    ".reg .b64 x,y; .reg .b32 v,w;\n"
    "ld.param.u64 x,[a]; ld.param.u64 y,[b]; ld.param.u32 w,[bias];\n"
    "ld.global.u32 v,[x]; add.u32 v,v,w; st.global.u32 [y],v; ret; }\n"
    "ignored bytes after the C view";

/** @brief Exercise device memory, a length-delimited program, and validation diagnostics. */
static void execute_program(datamunge_compute_Context* context) {
  datamunge_compute_Buffer buffers[2] = {{0}};
  datamunge_compute_Program* program = NULL;
  const size_t bytes = sizeof(uint32_t);
  const uint32_t initial = 7, bias = 12, groups[] = {1, 1, 1};
  uint32_t result = 0;
  const datamunge_compute_KernelSource source = {
      .entry = "bias_addmore", .entry_size = 8,
      .ptx = copy_ptx, .ptx_size = sizeof(copy_ptx) - sizeof("ignored bytes after the C view"),
      .buffers = 2, .parameter_bytes = sizeof(bias), .local_size = {1, 1, 1}};
  CHECK_OK(datamunge_compute_allocate(context, bytes, &buffers[0]));
  CHECK_OK(datamunge_compute_allocate(context, bytes, &buffers[1]));
  if (!buffers[0].allocation || !buffers[1].allocation) goto cleanup;
  CHECK_OK(datamunge_compute_upload(context, buffers[0], &initial, bytes));
  CHECK_OK(datamunge_compute_fill(context, buffers[1], 0));
  CHECK_OK(datamunge_compute_program(context, &source, &program));
  CHECK_OK(datamunge_compute_dispatch(context, program, buffers, 2, &bias, sizeof(bias), groups));
  CHECK_OK(datamunge_compute_download(context, &result, buffers[1], bytes));
  CHECK(result == 19);
  CHECK_OK(datamunge_compute_copy(context, buffers[0], buffers[1], bytes));
  CHECK_OK(datamunge_compute_download(context, &result, buffers[0], bytes));
  CHECK(result == 19);
  CHECK_STATUS(datamunge_compute_dispatch(context, program, buffers, 1, &bias, sizeof(bias), groups),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "invalid native program/arguments");
  CHECK_OK(datamunge_compute_synchronize(context));

  datamunge_compute_KernelSource bad = source;
  datamunge_compute_Program* rejected = NULL;
  char malformed[] = "PTX\0text";
  bad.ptx = malformed;
  bad.ptx_size = sizeof(malformed) - 1;
  CHECK_STATUS(datamunge_compute_program(context, &bad, &rejected), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "CUDA program requires nonempty PTX text");
  CHECK(rejected == NULL);
cleanup:
  datamunge_compute_Program_release(program);
  datamunge_compute_Buffer_release(&buffers[1]);
  datamunge_compute_Buffer_release(&buffers[0]);
}

/** @brief Verify packed multiplication and the special case of a zero inner dimension. */
static void execute_gemm(datamunge_compute_Context* context) {
  const float a[] = {1, 2, 3, 4, 5, 6}, b[] = {7, 8, 9, 10, 11, 12};
  const float expected[] = {58, 64, 139, 154};
  datamunge_compute_Buffer left = {0}, right = {0}, dst = {0};
  datamunge_compute_MatrixProduct product = {2, 2, 3, DATAMUNGE_COMPUTE_FLOAT32, 0, 0};
  float actual[4] = {0};
  CHECK_OK(datamunge_compute_allocate(context, sizeof(a), &left));
  CHECK_OK(datamunge_compute_allocate(context, sizeof(b), &right));
  CHECK_OK(datamunge_compute_allocate(context, sizeof(actual), &dst));
  if (!left.allocation || !right.allocation || !dst.allocation) goto cleanup;
  CHECK_OK(datamunge_compute_upload(context, left, a, sizeof(a)));
  CHECK_OK(datamunge_compute_upload(context, right, b, sizeof(b)));
  CHECK_OK(datamunge_compute_matmul(context, dst, left, right, &product));
  CHECK_OK(datamunge_compute_download(context, actual, dst, sizeof(actual)));
  CHECK(memcmp(actual, expected, sizeof(actual)) == 0);
  product.inner = 0;
  CHECK_OK(datamunge_compute_matmul(context, dst, left, right, &product));
  CHECK_OK(datamunge_compute_download(context, actual, dst, sizeof(actual)));
  for (size_t i = 0; i < sizeof(actual) / sizeof(actual[0]); ++i) CHECK(actual[i] == 0);
cleanup:
  datamunge_compute_Buffer_release(&dst);
  datamunge_compute_Buffer_release(&right);
  datamunge_compute_Buffer_release(&left);
}

/** @brief Exercise cache collisions and reuse after crossing the shape-cache limit. */
static void execute_gemm_cache(datamunge_compute_Context* context) {
  float values[270];
  for (size_t i = 0; i < sizeof(values) / sizeof(values[0]); ++i) values[i] = 1.0f;
  datamunge_compute_Buffer input = {0}, dst = {0};
  CHECK_OK(datamunge_compute_allocate(context, sizeof(values), &input));
  CHECK_OK(datamunge_compute_allocate(context, sizeof(float), &dst));
  if (!input.allocation || !dst.allocation) goto cleanup;
  CHECK_OK(datamunge_compute_upload(context, input, values, sizeof(values)));
  for (size_t i = 1; i <= 271; ++i) {
    const size_t k = i > 270 ? 1 : i;
    const datamunge_compute_MatrixProduct product = {1, 1, k, DATAMUNGE_COMPUTE_FLOAT32, 0, 0};
    float actual = 0;
    CHECK_OK(datamunge_compute_matmul(context, dst, input, input, &product));
    CHECK_OK(datamunge_compute_download(context, &actual, dst, sizeof(actual)));
    CHECK(actual == (float)k);
  }
cleanup:
  datamunge_compute_Buffer_release(&dst);
  datamunge_compute_Buffer_release(&input);
}

int main(void) {
  uint32_t count = 0;
  const datamunge_status detected = datamunge_compute_device_count(DATAMUNGE_COMPUTE_CUDA, &count);
  if (detected != DATAMUNGE_OK || !count) {
    fprintf(stderr, "CUDA unavailable: %s\n", detected == DATAMUNGE_OK ? "no visible devices" : datamunge_last_error());
    return getenv("DATAMUNGE_REQUIRE_CUDA") ? 1 : 77;
  }
  datamunge_compute_Context* context = NULL;
  const datamunge_compute_Device device = {DATAMUNGE_COMPUTE_CUDA, 0};
  CHECK_OK(datamunge_compute_Context_create(device, 3, &context));
  if (!context) return check_finish();
  CHECK(datamunge_compute_Context_device(context).backend == DATAMUNGE_COMPUTE_CUDA);
  CHECK(datamunge_compute_Context_workers(context) == 1);
  CHECK(datamunge_compute_Context_supports_matmul(context));
  execute_program(context);
  execute_gemm(context);
  execute_gemm_cache(context);
  CHECK(datamunge_compute_Context_live_bytes(context) == 0);
  datamunge_compute_Context_release(context);
  return check_finish();
}
