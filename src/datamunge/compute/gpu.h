/** @file gpu.h
 *  @brief Private GPU executor interface of compute/context.c (library-internal).
 *
 *  Both native GPU backends supply this table to a C compute context.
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
  /** @brief Release the executor after all its retained resources. */
  void (*release)(void* device);
  /** @brief Allocate device storage and hand an owning handle to the context. */
  datamunge_status (*allocate)(void* device, size_t bytes, void** out);
  /** @brief Release an allocation through its original executor. */
  void (*release_allocation)(void* allocation);
  /** @brief Copy host bytes to an owned device view. */
  datamunge_status (*upload)(void* device, datamunge_compute_GpuArgument destination, const void* source,
                             size_t bytes);
  /** @brief Copy an owned device view to host memory. */
  datamunge_status (*download)(void* device, void* destination, datamunge_compute_GpuArgument source, size_t bytes);
  /** @brief Copy a range between device views. */
  datamunge_status (*copy)(void* device, datamunge_compute_GpuArgument destination,
                           datamunge_compute_GpuArgument source, size_t bytes);
  /** @brief Fill a device view with a byte. */
  datamunge_status (*fill)(void* device, datamunge_compute_GpuArgument buffer, uint8_t value);
  /** @brief Report whether this executor supports native packed products. */
  int (*supports_matmul)(void* device);
  /** @brief Run a validated packed matrix product. */
  datamunge_status (*matmul)(void* device, datamunge_compute_GpuArgument destination, datamunge_compute_GpuArgument a,
                             datamunge_compute_GpuArgument b, const datamunge_compute_MatrixProduct* product);
  /** @brief Compile a native kernel and hand out an owning program handle. */
  datamunge_status (*program)(void* device, const datamunge_compute_KernelSource* source, void** out);
  /** @brief Release a program through its original executor. */
  void (*release_program)(void* program);
  /** @brief Run a validated set of device work groups and synchronously return. */
  datamunge_status (*dispatch)(void* device, void* program, const datamunge_compute_GpuArgument* arguments,
                               size_t count, const void* parameters, size_t parameter_bytes, const uint32_t groups[3]);
  /** @brief Wait for outstanding device work. */
  datamunge_status (*synchronize)(void* device);
} datamunge_compute_GpuOps;

/** @brief A GPU context over @p ops / @p native, which it takes over (released with the context,
 *  also on failure). */
DATAMUNGE_C_API datamunge_status datamunge_compute_Context_create_gpu(datamunge_compute_Device device,
                                                                     const datamunge_compute_GpuOps* ops, void* native,
                                                                     datamunge_compute_Context** out);

/** @brief Enumerate visible CUDA devices, retaining backend diagnostics for the C++ wrapper. */
datamunge_status datamunge_compute_cuda_device_count(uint32_t* out);

/** @brief Test initialization and copy the CUDA device name into the supplied 256-byte buffer. */
datamunge_status datamunge_compute_cuda_probe(uint32_t index, char name[256]);

/** @brief Create a C context using the native CUDA executor. */
datamunge_status datamunge_compute_cuda_context_create(uint32_t index, datamunge_compute_Context** out);

/** @brief Enumerate visible Vulkan devices through the loader. */
datamunge_status datamunge_compute_vulkan_device_count(uint32_t* out);

/** @brief Test initialization and copy the Vulkan device name into the supplied 256-byte buffer. */
datamunge_status datamunge_compute_vulkan_probe(uint32_t index, char name[256]);

/** @brief Create a C context using the native Vulkan executor. */
datamunge_status datamunge_compute_vulkan_context_create(uint32_t index, datamunge_compute_Context** out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_COMPUTE_GPU_H */
