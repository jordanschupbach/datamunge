#include <datamunge/compute/context.h>
#include <stdlib.h>

#include "../../fixtures/compute/axpy_spirv.h"
#include "../check.h"

/** @brief Check that staging preserves all bytes outside writes, including the final word. */
static void transfers(datamunge_compute_Context* context) {
  datamunge_compute_Buffer buffer = {0}, target = {0}, slice = {0};
  const uint8_t initial[] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14};
  const uint8_t patch[] = {90, 91, 92};
  const uint8_t expected[] = {0, 1, 2, 3, 4, 90, 91, 92, 8, 9, 10, 11, 62, 62, 62};
  uint8_t actual[sizeof(initial)] = {0};
  CHECK_OK(datamunge_compute_allocate(context, sizeof(initial), &buffer));
  CHECK_OK(datamunge_compute_allocate(context, sizeof(initial), &target));
  if (!buffer.allocation || !target.allocation) goto cleanup;
  CHECK_OK(datamunge_compute_upload(context, buffer, initial, sizeof(initial)));
  CHECK_OK(datamunge_compute_Buffer_slice(buffer, 5, sizeof(patch), &slice));
  CHECK_OK(datamunge_compute_upload(context, slice, patch, sizeof(patch)));
  CHECK_STATUS(datamunge_compute_copy(context, target, slice, sizeof(patch)), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Vulkan buffer copy offsets/length must be multiples of four bytes");
  CHECK_OK(datamunge_compute_download(context, actual, slice, sizeof(patch)));
  CHECK(memcmp(actual, patch, sizeof(patch)) == 0);
  CHECK_OK(datamunge_compute_Buffer_slice(buffer, 12, 3, &slice));
  CHECK_OK(datamunge_compute_fill(context, slice, 62));
  CHECK_OK(datamunge_compute_download(context, actual, buffer, sizeof(actual)));
  CHECK(memcmp(actual, expected, sizeof(actual)) == 0);
  CHECK_OK(datamunge_compute_copy(context, target, buffer, 12));
  CHECK_OK(datamunge_compute_download(context, actual, target, 12));
  CHECK(memcmp(actual, expected, 12) == 0);
  CHECK_OK(datamunge_compute_Buffer_slice(buffer, 4, 8, &slice));
  CHECK_STATUS(datamunge_compute_copy(context, slice, buffer, 8), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "overlapping GPU copies require a temporary buffer");
cleanup:
  datamunge_compute_Buffer_release(&target);
  datamunge_compute_Buffer_release(&buffer);
}

/** @brief Exercise the native shader and a length-delimited entry through the C core. */
static void execute_program(datamunge_compute_Context* context) {
  datamunge_compute_Program* program = NULL;
  datamunge_compute_Buffer buffers[2] = {{0}};
  const float x[] = {1, 2, 3}, y[] = {4, 5, 6}, expected[] = {6, 9, 12};
  float actual[3] = {0};
  const struct { float a; uint32_t count; } args = {2, 3};
  const uint32_t groups[] = {1, 1, 1};
  datamunge_compute_KernelSource source = {
      .entry = "main-extra", .entry_size = 4, .spirv = compute_fixture_axpy_spirv,
      .spirv_words = sizeof(compute_fixture_axpy_spirv) / sizeof(compute_fixture_axpy_spirv[0]),
      .buffers = 2, .parameter_bytes = sizeof(args), .local_size = {64, 1, 1}};
  CHECK_OK(datamunge_compute_allocate(context, sizeof(x), &buffers[0]));
  CHECK_OK(datamunge_compute_allocate(context, sizeof(y), &buffers[1]));
  if (!buffers[0].allocation || !buffers[1].allocation) goto cleanup;
  CHECK_OK(datamunge_compute_upload(context, buffers[0], x, sizeof(x)));
  CHECK_OK(datamunge_compute_upload(context, buffers[1], y, sizeof(y)));
  CHECK_OK(datamunge_compute_program(context, &source, &program));
  CHECK_OK(datamunge_compute_dispatch(context, program, buffers, 2, &args, sizeof(args), groups));
  CHECK_OK(datamunge_compute_download(context, actual, buffers[1], sizeof(actual)));
  CHECK(memcmp(actual, expected, sizeof(actual)) == 0);
  const uint32_t empty[] = {0, 1, 1};
  CHECK_STATUS(datamunge_compute_dispatch(context, program, buffers, 2, &args, sizeof(args), empty),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "kernel group dimensions must be positive");
  datamunge_compute_Program* rejected = NULL;
  source.spirv_words = 4;
  CHECK_STATUS(datamunge_compute_program(context, &source, &rejected), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Vulkan program requires SPIR-V words");
  CHECK(rejected == NULL);
cleanup:
  datamunge_compute_Program_release(program);
  datamunge_compute_Buffer_release(&buffers[1]);
  datamunge_compute_Buffer_release(&buffers[0]);
}

int main(void) {
  uint32_t count = 0;
  const datamunge_status detected = datamunge_compute_device_count(DATAMUNGE_COMPUTE_VULKAN, &count);
  if (detected != DATAMUNGE_OK || !count) {
    fprintf(stderr, "Vulkan unavailable: %s\n", detected == DATAMUNGE_OK ? "no visible devices" : datamunge_last_error());
    return getenv("DATAMUNGE_REQUIRE_VULKAN") ? 1 : 77;
  }
  datamunge_compute_Context* context = NULL;
  const datamunge_compute_Device device = {DATAMUNGE_COMPUTE_VULKAN, 0};
  CHECK_OK(datamunge_compute_Context_create(device, 3, &context));
  if (!context) return check_finish();
  CHECK(datamunge_compute_Context_device(context).backend == DATAMUNGE_COMPUTE_VULKAN);
  CHECK(datamunge_compute_Context_workers(context) == 1);
  CHECK(!datamunge_compute_Context_supports_matmul(context));
  transfers(context);
  execute_program(context);
  CHECK_OK(datamunge_compute_synchronize(context));
  CHECK(datamunge_compute_Context_live_bytes(context) == 0);
  datamunge_compute_Context_release(context);
  return check_finish();
}
