/* C tests for compute/context.h: CPU contexts, buffers, and parallel_for (sums, failure
 * propagation, reentry). */
#include <datamunge/compute/context.h>

#include <stdatomic.h>

#include "../check.h"

typedef struct Sum {
  datamunge_compute_Context* context;
  atomic_long total;
} Sum;

static datamunge_status add_index(void* user, size_t index) {
  atomic_fetch_add(&((Sum*)user)->total, (long)index);
  return DATAMUNGE_OK;
}

static datamunge_status fail_at_37(void* user, size_t index) {
  (void)user;
  if (index == 37) return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "index %zu failed", index);
  return DATAMUNGE_OK;
}

static datamunge_status reenter(void* user, size_t index) {
  (void)index;
  return datamunge_compute_parallel_for(((Sum*)user)->context, 1, add_index, user);
}

int main(void) {
  const char* name = NULL;
  CHECK_OK(datamunge_compute_backend_name(DATAMUNGE_COMPUTE_VULKAN, &name));
  CHECK_STR(name, "vulkan");
  CHECK_STATUS(datamunge_compute_backend_name((datamunge_compute_Backend)7, &name), DATAMUNGE_INVALID_ARGUMENT);
  uint32_t devices = 0;
  CHECK_OK(datamunge_compute_device_count(DATAMUNGE_COMPUTE_CPU, &devices));
  CHECK(devices == 1);

  datamunge_compute_Device cpu = {DATAMUNGE_COMPUTE_CPU, 0};
  datamunge_compute_Context* context = NULL;
  CHECK_STATUS(datamunge_compute_Context_create(cpu, 0, &context), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "compute workers must be positive");
  datamunge_compute_Device cpu1 = {DATAMUNGE_COMPUTE_CPU, 1};
  CHECK_STATUS(datamunge_compute_Context_create(cpu1, 1, &context), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_OK(datamunge_compute_Context_create(cpu, 4, &context));
  CHECK(datamunge_compute_Context_workers(context) == 4);
  CHECK(!datamunge_compute_Context_supports_matmul(context));

  /* parallel_for covers every index once */
  Sum sum;
  sum.context = context;
  atomic_init(&sum.total, 0);
  CHECK_OK(datamunge_compute_parallel_for(context, 10000, add_index, &sum));
  CHECK(atomic_load(&sum.total) == 49995000L);
  CHECK_STATUS(datamunge_compute_parallel_for(context, 1000, fail_at_37, NULL), DATAMUNGE_OUT_OF_RANGE);
  CHECK_STR(datamunge_last_error(), "index 37 failed");
  CHECK_STATUS(datamunge_compute_parallel_for(context, 4, reenter, &sum), DATAMUNGE_LOGIC_ERROR);
  CHECK_STR(datamunge_last_error(), "compute context callback reentry");
  CHECK_STATUS(datamunge_compute_parallel_for(context, 4, NULL, NULL), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_OK(datamunge_compute_synchronize(context));

  /* buffers: upload, slice, copy, download, bounds; allocations keep the context alive */
  datamunge_compute_Buffer a, b, view;
  CHECK_OK(datamunge_compute_allocate(context, 16, &a));
  CHECK_OK(datamunge_compute_allocate(context, 16, &b));
  CHECK(datamunge_compute_Context_live_bytes(context) == 32);
  const uint8_t bytes[16] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
  CHECK_OK(datamunge_compute_upload(context, a, bytes, 16));
  CHECK_OK(datamunge_compute_fill(context, b, 0));
  CHECK_OK(datamunge_compute_Buffer_slice(a, 4, 8, &view));
  CHECK_OK(datamunge_compute_copy(context, b, view, 8));
  uint8_t out[16];
  CHECK_OK(datamunge_compute_download(context, out, b, 16));
  CHECK(out[0] == 5 && out[7] == 12 && out[8] == 0);
  CHECK_STATUS(datamunge_compute_Buffer_slice(a, 10, 8, &view), DATAMUNGE_OUT_OF_RANGE);
  CHECK_STR(datamunge_last_error(), "compute buffer view bounds");
  CHECK_STATUS(datamunge_compute_copy(context, b, a, 17), DATAMUNGE_OUT_OF_RANGE);
  uint8_t* host = NULL;
  CHECK_OK(datamunge_compute_Buffer_host_data(a, &host));
  CHECK(host[15] == 16);
  datamunge_compute_Buffer undefined = {NULL, 0, 0};
  CHECK_STATUS(datamunge_compute_Buffer_host_data(undefined, &host), DATAMUNGE_LOGIC_ERROR);
  CHECK_STATUS(datamunge_compute_program(context, NULL, NULL), DATAMUNGE_LOGIC_ERROR);

  datamunge_compute_Buffer_retain(a);
  datamunge_compute_Buffer second = a;
  datamunge_compute_Context_release(context); /* the buffers still hold it */
  datamunge_compute_Buffer_release(&a);
  CHECK(second.allocation != NULL && a.allocation == NULL);
  CHECK_OK(datamunge_compute_Buffer_host_data(second, &host));
  CHECK(host[0] == 1);
  datamunge_compute_Buffer_release(&second);
  datamunge_compute_Buffer_release(&b);
  return check_finish();
}
