/** @file gemm.c
 * @brief Select the GEMM provider and partition row-major products into native tasks. */
#include "gemm.h"

#include <datamunge/base/alloc.h>
#include <string.h>

#include "blas_impl.h"

#if defined(DATAMUNGE_HAVE_CBLAS)
#if defined(__APPLE__)
#include <Accelerate/Accelerate.h>
#else
#include <cblas.h>
#endif
#endif
#if defined(DATAMUNGE_HAVE_OPENBLAS)
#include "../base/platform/thread.h"

/** @brief Use one OpenBLAS thread per call inside the outer executor. */
static void pin_provider(void) {
  openblas_set_num_threads(1);
}
/** @brief Configure the provider once for both scalar precisions. */
static void pin_provider_once(void) {
  static datamunge_once once = DATAMUNGE_ONCE_INIT;
  datamunge_call_once(&once, pin_provider);
}
#endif

/** @brief Split thresholds and alignment shared by the two precisions. */
enum {
  serial_pairs         = 1 << 19,
  min_rows             = 32,
  min_columns          = 32,
  min_depth            = 256,
  min_depth_chunks     = 4,
  max_depth_chunks     = 32,
  max_partial_elements = 1 << 18,
  partial_budget       = 1 << 22,
  depth_max_rows       = 8 * min_rows,
  shared_pack_elements = 1 << 14,
  row_align            = 12,
  col_align            = 32
};

static int64_t min_i(int64_t a, int64_t b) {
  return a < b ? a : b;
}
static int64_t max_i(int64_t a, int64_t b) {
  return a > b ? a : b;
}

/** @brief Divide a positive extent into positive blocks without adding to the extent. */
static int64_t ceil_div(int64_t extent, int64_t block) {
  return 1 + (extent - 1) / block;
}

/** @brief Round the per-worker extent up to a whole register tile. */
static int64_t block_size(int64_t extent, int64_t minimum, int64_t align, int64_t threads) {
  return ceil_div(max_i(minimum, ceil_div(extent, threads)), align) * align;
}

/** @brief Allocate a 64-byte-aligned panel and retain its original allocation. */
static datamunge_status
local_panel(datamunge_nn_BlasSlot slot, size_t bytes, void** out, void* userdata) {
  (void)slot;
  (void)userdata;
  if (bytes > SIZE_MAX - sizeof(void*) - 63)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "GEMM: workspace extent");
  void* raw = datamunge_alloc(bytes + sizeof(void*) + 63);
  if (!raw)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "GEMM: workspace");
  unsigned char* start = (unsigned char*)raw + sizeof(void*);
  unsigned char* panel = (unsigned char*)(((uintptr_t)start + 63) & ~(uintptr_t)63);
  memcpy(panel - sizeof raw, &raw, sizeof raw);
  *out = panel;
  return DATAMUNGE_OK;
}

/** @brief Return a panel to the allocator that supplied it. */
static void release_panel(void* storage, void* userdata) {
  (void)userdata;
  void* raw;
  memcpy(&raw, (unsigned char*)storage - sizeof raw, sizeof raw);
  datamunge_free(raw);
}

static const datamunge_nn_BlasMemory local_memory = {local_panel, NULL, release_panel};

#define GEMM_SCALAR float
#define GEMM_NAME(name) gemm_float_##name
#define GEMM_KERNEL(name) s##name
#define GEMM_API datamunge_nn_sgemm
#define GEMM_WORK datamunge_nn_sgemm_work
#include "gemm_impl.h"
#undef GEMM_SCALAR
#undef GEMM_NAME
#undef GEMM_KERNEL
#undef GEMM_API
#undef GEMM_WORK

#define GEMM_SCALAR double
#define GEMM_NAME(name) gemm_double_##name
#define GEMM_KERNEL(name) d##name
#define GEMM_API datamunge_nn_dgemm
#define GEMM_WORK datamunge_nn_dgemm_work
#include "gemm_impl.h"
