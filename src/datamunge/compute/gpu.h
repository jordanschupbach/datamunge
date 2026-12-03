/** @file gpu.h
 *  @brief Private GPU executor interface of compute/context.c (library-internal).
 *
 *  A GPU context drives its device through this table. Until the CUDA and Vulkan backends are
 *  ported (Phase 3), the C++ library builds the table over its C++ backends and creates GPU
 *  contexts with datamunge_compute_Context_create_gpu().
 */
#ifndef DATAMUNGE_COMPUTE_GPU_H
#define DATAMUNGE_COMPUTE_GPU_H

#include <datamunge/compute/context.h>

DATAMUNGE_C_BEGIN

/** @brief A native allocation range passed to the executor. */
typedef struct datamunge_compute_GpuArgument {
  void* allocation; /**< Native allocation (from allocate). */
  size_t offset;    /**< Offset in bytes. */
  size_t size;      /**< Accessible bytes. */
} datamunge_compute_GpuArgument;

/** @brief GPU executor operations; `device` is the executor's own state. */
typedef struct datamunge_compute_GpuOps {
  void (*release)(void* device);
  datamunge_status (*allocate)(void* device, size_t bytes, void** out);
  void (*release_allocation)(void* allocation);
  datamunge_status (*upload)(void* device, datamunge_compute_GpuArgument destination, const void* source,
                             size_t bytes);
  datamunge_status (*download)(void* device, void* destination, datamunge_compute_GpuArgument source, size_t bytes);
  datamunge_status (*copy)(void* device, datamunge_compute_GpuArgument destination,
                           datamunge_compute_GpuArgument source, size_t bytes);
  datamunge_status (*fill)(void* device, datamunge_compute_GpuArgument buffer, uint8_t value);
  int (*supports_matmul)(void* device);
  datamunge_status (*matmul)(void* device, datamunge_compute_GpuArgument destination, datamunge_compute_GpuArgument a,
                             datamunge_compute_GpuArgument b, const datamunge_compute_MatrixProduct* product);
  datamunge_status (*program)(void* device, const datamunge_compute_KernelSource* source, void** out);
  void (*release_program)(void* program);
  datamunge_status (*dispatch)(void* device, void* program, const datamunge_compute_GpuArgument* arguments,
                               size_t count, const void* parameters, size_t parameter_bytes, const uint32_t groups[3]);
  datamunge_status (*synchronize)(void* device);
} datamunge_compute_GpuOps;

/** @brief A GPU context over @p ops / @p native, which it takes over (released with the context,
 *  also on failure). */
DATAMUNGE_C_API datamunge_status datamunge_compute_Context_create_gpu(datamunge_compute_Device device,
                                                                     const datamunge_compute_GpuOps* ops, void* native,
                                                                     datamunge_compute_Context** out);
DATAMUNGE_C_END

#endif /* DATAMUNGE_COMPUTE_GPU_H */
