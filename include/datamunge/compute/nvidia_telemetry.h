/** @file nvidia_telemetry.h
 *  @brief Optional NVIDIA Management Library discovery and readings. C++: nvidia_telemetry.hpp. */
#ifndef DATAMUNGE_COMPUTE_NVIDIA_TELEMETRY_H
#define DATAMUNGE_COMPUTE_NVIDIA_TELEMETRY_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <datamunge/base/status.h>

DATAMUNGE_C_BEGIN

/** @brief Availability flags for numeric fields of an NVML device snapshot. */
typedef enum datamunge_compute_NvidiaMetric {
  DATAMUNGE_NVIDIA_COMPUTE_CAPABILITY = 1u << 0, /**< CUDA compute capability major and minor. */
  DATAMUNGE_NVIDIA_CORES = 1u << 1,              /**< Number of CUDA cores. */
  DATAMUNGE_NVIDIA_MEMORY = 1u << 2,             /**< Both total and used framebuffer bytes. */
  DATAMUNGE_NVIDIA_GRAPHICS_CLOCK = 1u << 3,     /**< Graphics clock in MHz. */
  DATAMUNGE_NVIDIA_MEMORY_CLOCK = 1u << 4,       /**< Memory clock in MHz. */
  DATAMUNGE_NVIDIA_TEMPERATURE = 1u << 5,        /**< GPU temperature in degrees Celsius. */
  DATAMUNGE_NVIDIA_POWER = 1u << 6,              /**< Power in watts. */
  DATAMUNGE_NVIDIA_UTILIZATION = 1u << 7          /**< Both GPU and memory utilization percentages. */
} datamunge_compute_NvidiaMetric;

/** @brief One device as enumerated by NVML, including ordinals with unavailable handles.
 *  Consult available before using numeric measurements. An empty name indicates an unavailable name.
 *  @see datamunge_compute_nvidia_telemetry() */
typedef struct datamunge_compute_NvidiaDeviceTelemetry {
  unsigned index;                      /**< NVML ordinal, independent of CUDA ordinal. */
  char name[256];                      /**< NUL-terminated device name when available. */
  unsigned available;                  /**< Bitwise OR of available datamunge_compute_NvidiaMetric values. */
  int compute_major;                   /**< CUDA compute capability major version. */
  int compute_minor;                   /**< CUDA compute capability minor version. */
  unsigned cores;                      /**< Number of CUDA cores. */
  uint64_t memory_total_bytes;         /**< Total framebuffer bytes. */
  uint64_t memory_used_bytes;          /**< Used framebuffer bytes. */
  unsigned graphics_clock_mhz;         /**< Graphics clock in MHz. */
  unsigned memory_clock_mhz;           /**< Memory clock in MHz. */
  unsigned temperature_celsius;       /**< GPU temperature in degrees Celsius. */
  double power_watts;                  /**< GPU and associated circuitry power in watts. */
  unsigned gpu_utilization_percent;    /**< Recent time spent executing kernels, in percent. */
  unsigned memory_utilization_percent; /**< Recent time spent accessing memory, in percent. */
} datamunge_compute_NvidiaDeviceTelemetry;

/** @brief Owned driver and device snapshot. Initialize an unused snapshot to zero.
 *  @see datamunge_compute_NvidiaTelemetry_dispose() */
typedef struct datamunge_compute_NvidiaTelemetry {
  char driver_version[256];  /**< NUL-terminated NVIDIA driver version when available. */
  char nvml_version[256];    /**< NUL-terminated NVML version when available. */
  bool has_cuda_version;    /**< Whether NVML reported the supported CUDA version. */
  int cuda_major;           /**< Driver-supported CUDA major version when available. */
  int cuda_minor;           /**< Driver-supported CUDA minor version when available. */
  datamunge_compute_NvidiaDeviceTelemetry* devices; /**< Owned rows, in NVML ordinal order. */
  size_t device_count;       /**< Number of rows, possibly zero. */
  char diagnostic[128];     /**< NUL-terminated library, initialization or enumeration diagnostic, or empty. */
} datamunge_compute_NvidiaTelemetry;

/** @brief Sample the installed NVML independently of CUDA compute support.
 *  Optional queries leave their fields absent. NVML loading, initialization and enumeration failures
 *  produce a diagnostic in the snapshot. Driver query intervals vary by measurement.
 *  @param out Destination for a new snapshot. Dispose of any previous contents before reuse.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for a missing destination,
 *          DATAMUNGE_LENGTH_ERROR for an oversized device array, or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code{.c}
 *  datamunge_compute_NvidiaTelemetry snapshot = {0};
 *  datamunge_compute_nvidia_telemetry(&snapshot);
 *  datamunge_compute_NvidiaTelemetry_dispose(&snapshot);
 *  @endcode
 *  @par References
 *  - NVIDIA NVML, https://docs.nvidia.com/deploy/nvml-api/latest/api/group__nvmlDeviceQueries.html
 *  @see datamunge_compute_NvidiaTelemetry_dispose() */
DATAMUNGE_C_API datamunge_status datamunge_compute_nvidia_telemetry(datamunge_compute_NvidiaTelemetry* out);

/** @brief Release a snapshot's device rows and clear its fields.
 *  @param snapshot An initialized snapshot, or NULL. The cleared object can be reused.
 *  @par Example
 *  @code{.c}
 *  datamunge_compute_NvidiaTelemetry_dispose(&snapshot);
 *  @endcode
 *  @see datamunge_compute_nvidia_telemetry() */
DATAMUNGE_C_API void datamunge_compute_NvidiaTelemetry_dispose(datamunge_compute_NvidiaTelemetry* snapshot);

DATAMUNGE_C_END
#endif
