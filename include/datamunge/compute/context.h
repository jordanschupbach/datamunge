/** @file context.h
 *  @brief Compute contexts: a device, a persistent CPU worker pool, byte buffers and native
 *         GPU programs.
 *
 *  Contexts, allocations and programs are reference counted. A buffer is a view
 *  `{allocation, offset, size}`: datamunge_compute_allocate() returns one owning reference,
 *  slices borrow it, and datamunge_compute_Buffer_retain() / _release() manage further owners.
 *  An allocation or program keeps its context alive. Errors carry the C++ messages ("compute
 *  workers must be positive", "compute copy bounds", ...).
 *
 *  GPU backends (CUDA, Vulkan) are still C++ and are reached through the C++ API; from C,
 *  creating a GPU context gives DATAMUNGE_UNSUPPORTED. C++: datamunge/compute/context.hpp.
 */
#ifndef DATAMUNGE_COMPUTE_CONTEXT_H
#define DATAMUNGE_COMPUTE_CONTEXT_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Execution backend. */
typedef enum datamunge_compute_Backend {
  DATAMUNGE_COMPUTE_CPU = 0,   /**< Host memory and CPU workers. */
  DATAMUNGE_COMPUTE_CUDA = 1,  /**< NVIDIA device memory and CUDA execution. */
  DATAMUNGE_COMPUTE_VULKAN = 2 /**< Vulkan storage buffers and compute execution. */
} datamunge_compute_Backend;

/** @brief A backend and zero-based device index. */
typedef struct datamunge_compute_Device {
  datamunge_compute_Backend backend; /**< Backend. */
  uint32_t index;                    /**< Device index. */
} datamunge_compute_Device;

/** @brief Precision of a native matrix product. */
typedef enum datamunge_compute_MatrixType {
  DATAMUNGE_COMPUTE_FLOAT32 = 0, /**< binary32 (TF32 disabled). */
  DATAMUNGE_COMPUTE_FLOAT64 = 1  /**< binary64. */
} datamunge_compute_MatrixType;

/** @brief Shape of C = op(A) op(B) for datamunge_compute_matmul(). */
typedef struct datamunge_compute_MatrixProduct {
  size_t rows;                        /**< Product rows (m). */
  size_t columns;                     /**< Product columns (n). */
  size_t inner;                       /**< Inner dimension (k). */
  datamunge_compute_MatrixType type;   /**< Precision. */
  int transpose_a;                    /**< Nonzero when stored A is [k,m]. */
  int transpose_b;                    /**< Nonzero when stored B is [n,k]. */
} datamunge_compute_MatrixProduct;

/** @brief A native kernel and its launch layout. */
typedef struct datamunge_compute_KernelSource {
  const char* entry;          /**< Entry-point name (entry_size bytes). */
  size_t entry_size;          /**< Its length. */
  const uint32_t* spirv;      /**< Vulkan SPIR-V words (may be NULL). */
  size_t spirv_words;         /**< Their number. */
  const char* ptx;            /**< CUDA PTX text (may be NULL). */
  size_t ptx_size;            /**< Its length. */
  uint32_t buffers;           /**< Ordered buffer bindings. */
  uint32_t parameter_bytes;   /**< Push-constant / parameter block bytes. */
  uint32_t local_size[3];     /**< Work-group (block) dimensions. */
} datamunge_compute_KernelSource;

/** @brief A context (opaque, reference counted). */
typedef struct datamunge_compute_Context datamunge_compute_Context;
/** @brief A device allocation (opaque, reference counted). */
typedef struct datamunge_compute_Allocation datamunge_compute_Allocation;
/** @brief A compiled native program (opaque, reference counted). */
typedef struct datamunge_compute_Program datamunge_compute_Program;

/** @brief A byte range of an allocation (allocation NULL: undefined). */
typedef struct datamunge_compute_Buffer {
  datamunge_compute_Allocation* allocation; /**< Owner (not retained by the view itself). */
  size_t offset;                            /**< First byte. */
  size_t size;                              /**< Bytes. */
} datamunge_compute_Buffer;

/** @brief Body of datamunge_compute_parallel_for(); a failure cancels the remaining indices. */
typedef datamunge_status (*datamunge_compute_IndexFn)(void* user, size_t index);

/** @brief "cpu", "cuda" or "vulkan" ("unknown compute backend" otherwise). */
DATAMUNGE_C_API datamunge_status datamunge_compute_backend_name(datamunge_compute_Backend backend, const char** out);
/** @brief Count the devices visible to the selected backend.
 *  @param backend CPU, or CUDA and Vulkan in builds with the respective backend enabled.
 *  @param out Receives the count on success. CPU has one device.
 *  @return DATAMUNGE_OK, DATAMUNGE_UNSUPPORTED when unavailable, DATAMUNGE_INVALID_ARGUMENT
 *          for an unknown backend, or DATAMUNGE_RUNTIME_ERROR on a driver failure.
 *  @par Example
 *  @code{.c}
 *  uint32_t devices = 0;
 *  datamunge_compute_device_count(DATAMUNGE_COMPUTE_CUDA, &devices);
 *  @endcode
 *  @see datamunge_compute_Context_create() */
DATAMUNGE_C_API datamunge_status datamunge_compute_device_count(datamunge_compute_Backend backend, uint32_t* out);

/** @brief Create an owning context on the selected CPU or enabled GPU.
 *  @param device Backend and ordinal.
 *  @param workers Positive lane count for CPU, including the caller. GPU contexts use one lane.
 *  @param out Receives a context released through datamunge_compute_Context_release().
 *  @return DATAMUNGE_OK or an argument, availability, driver or allocation error.
 *  @par Example
 *  @code{.c}
 *  datamunge_compute_Context* context = NULL;
 *  datamunge_compute_Context_create((datamunge_compute_Device){DATAMUNGE_COMPUTE_CPU, 0}, 1, &context);
 *  datamunge_compute_Context_release(context);
 *  @endcode
 *  @see datamunge_compute_device_count() */
DATAMUNGE_C_API datamunge_status datamunge_compute_Context_create(datamunge_compute_Device device, size_t workers,
                                                                 datamunge_compute_Context** out);
/** @brief Adds a reference. */
DATAMUNGE_C_API void datamunge_compute_Context_retain(datamunge_compute_Context* context);
/** @brief Drops a reference (NULL is ignored); the last one joins the workers. */
DATAMUNGE_C_API void datamunge_compute_Context_release(datamunge_compute_Context* context);
/** @brief The context's device. */
DATAMUNGE_C_API datamunge_compute_Device datamunge_compute_Context_device(const datamunge_compute_Context* context);
/** @brief Execution lanes (1 for GPU contexts). */
DATAMUNGE_C_API size_t datamunge_compute_Context_workers(const datamunge_compute_Context* context);
/** @brief Logical bytes of live allocations. */
DATAMUNGE_C_API size_t datamunge_compute_Context_live_bytes(const datamunge_compute_Context* context);
/** @brief Whether datamunge_compute_matmul() is available. */
DATAMUNGE_C_API int datamunge_compute_Context_supports_matmul(const datamunge_compute_Context* context);

/** @brief Allocates @p bytes (uninitialized); @p out owns one reference. */
DATAMUNGE_C_API datamunge_status datamunge_compute_allocate(datamunge_compute_Context* context, size_t bytes,
                                                           datamunge_compute_Buffer* out);
/** @brief Adds a reference to @p buffer's allocation. */
DATAMUNGE_C_API void datamunge_compute_Buffer_retain(datamunge_compute_Buffer buffer);
/** @brief Drops one reference and clears @p buffer (an undefined buffer is ignored). */
DATAMUNGE_C_API void datamunge_compute_Buffer_release(datamunge_compute_Buffer* buffer);
/** @brief The owning context's device ("undefined compute buffer": DATAMUNGE_LOGIC_ERROR). */
DATAMUNGE_C_API datamunge_status datamunge_compute_Buffer_device(datamunge_compute_Buffer buffer,
                                                                datamunge_compute_Device* out);
/** @brief The sub-range [offset, offset + size) as a borrowing view ("compute buffer view
 *  bounds": DATAMUNGE_OUT_OF_RANGE). */
DATAMUNGE_C_API datamunge_status datamunge_compute_Buffer_slice(datamunge_compute_Buffer buffer, size_t offset,
                                                               size_t size, datamunge_compute_Buffer* out);
/** @brief Host pointer of a CPU buffer ("GPU buffer has no host pointer": DATAMUNGE_LOGIC_ERROR). */
DATAMUNGE_C_API datamunge_status datamunge_compute_Buffer_host_data(datamunge_compute_Buffer buffer, uint8_t** out);

/** @brief Copies @p bytes from @p source to @p destination (same context). */
DATAMUNGE_C_API datamunge_status datamunge_compute_copy(datamunge_compute_Context* context,
                                                       datamunge_compute_Buffer destination,
                                                       datamunge_compute_Buffer source, size_t bytes);
/** @brief Sets every byte of @p buffer to @p value. */
DATAMUNGE_C_API datamunge_status datamunge_compute_fill(datamunge_compute_Context* context,
                                                       datamunge_compute_Buffer buffer, uint8_t value);
/** @brief Copies @p bytes from host memory into @p destination. */
DATAMUNGE_C_API datamunge_status datamunge_compute_upload(datamunge_compute_Context* context,
                                                         datamunge_compute_Buffer destination, const void* source,
                                                         size_t bytes);
/** @brief Copies @p bytes of @p source into host memory. */
DATAMUNGE_C_API datamunge_status datamunge_compute_download(datamunge_compute_Context* context, void* destination,
                                                           datamunge_compute_Buffer source, size_t bytes);
/** @brief Native C = op(A) op(B) (row-major, no aliasing between output and inputs). */
DATAMUNGE_C_API datamunge_status datamunge_compute_matmul(datamunge_compute_Context* context,
                                                         datamunge_compute_Buffer destination,
                                                         datamunge_compute_Buffer a, datamunge_compute_Buffer b,
                                                         const datamunge_compute_MatrixProduct* product);
/** @brief Compiles @p source into a program (GPU contexts only). */
DATAMUNGE_C_API datamunge_status datamunge_compute_program(datamunge_compute_Context* context,
                                                          const datamunge_compute_KernelSource* source,
                                                          datamunge_compute_Program** out);
/** @brief Adds a reference. */
DATAMUNGE_C_API void datamunge_compute_Program_retain(datamunge_compute_Program* program);
/** @brief Drops a reference (NULL is ignored). */
DATAMUNGE_C_API void datamunge_compute_Program_release(datamunge_compute_Program* program);
/** @brief Launches @p program over @p groups work groups with the given buffers and parameters. */
DATAMUNGE_C_API datamunge_status datamunge_compute_dispatch(datamunge_compute_Context* context,
                                                           const datamunge_compute_Program* program,
                                                           const datamunge_compute_Buffer* buffers, size_t count,
                                                           const void* parameters, size_t parameter_bytes,
                                                           const uint32_t groups[3]);
/** @brief Runs @p function(@p user, i) for i in [0, count) on the workers (CPU contexts).
 *  Indices are claimed in chunks of 16; the first failure stops further claims and is returned
 *  once every lane has left. Calling back into the same context gives DATAMUNGE_LOGIC_ERROR
 *  ("compute context callback reentry"). */
DATAMUNGE_C_API datamunge_status datamunge_compute_parallel_for(datamunge_compute_Context* context, size_t count,
                                                               datamunge_compute_IndexFn function, void* user);
/** @brief Waits for submitted GPU work. */
DATAMUNGE_C_API datamunge_status datamunge_compute_synchronize(datamunge_compute_Context* context);

DATAMUNGE_C_END

#endif /* DATAMUNGE_COMPUTE_CONTEXT_H */
