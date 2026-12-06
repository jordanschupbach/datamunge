/** @file nvidia_telemetry.c
 *  @brief Optional NVML loading, discovery, and telemetry without a CUDA SDK. */
#include <datamunge/base/alloc.h>
#include <datamunge/base/text.h>
#include <datamunge/compute/nvidia_telemetry.h>

#if defined(__linux__)
#include "../base/platform/dl.h"

/** @brief Opaque NVML device handle. */
typedef struct nvmlDevice_st* DeviceHandle;

/** @brief NVML ABI layout returned by nvmlDeviceGetMemoryInfo. */
typedef struct Memory {
  unsigned long long total; /**< Total framebuffer bytes. */
  unsigned long long free;  /**< Unused framebuffer bytes. */
  unsigned long long used;  /**< Used framebuffer bytes. */
} Memory;

/** @brief NVML ABI layout returned by nvmlDeviceGetUtilizationRates. */
typedef struct Utilization {
  unsigned gpu;    /**< Percent of sample interval running kernels. */
  unsigned memory; /**< Percent of sample interval accessing memory. */
} Utilization;

/** @brief Status-returning NVML function with no arguments. */
typedef int (*SessionFn)(void);
/** @brief NVML device lookup by ordinal. */
typedef int (*GetDeviceFn)(unsigned, DeviceHandle*);
/** @brief NVML unsigned system measurement. */
typedef int (*UnsignedFn)(unsigned*);
/** @brief NVML signed system measurement. */
typedef int (*IntFn)(int*);
/** @brief NVML version string. */
typedef int (*StringFn)(char*, unsigned);
/** @brief NVML device name. */
typedef int (*DeviceStringFn)(DeviceHandle, char*, unsigned);
/** @brief NVML CUDA capability pair. */
typedef int (*CapabilityFn)(DeviceHandle, int*, int*);
/** @brief NVML unsigned device measurement. */
typedef int (*DeviceUnsignedFn)(DeviceHandle, unsigned*);
/** @brief NVML unsigned device measurement with a selector. */
typedef int (*SelectedUnsignedFn)(DeviceHandle, unsigned, unsigned*);
/** @brief NVML framebuffer memory measurement. */
typedef int (*MemoryFn)(DeviceHandle, Memory*);
/** @brief NVML utilization measurement. */
typedef int (*UtilizationFn)(DeviceHandle, Utilization*);

/** @brief Optional metric entry points resolved once for all device ordinals. */
typedef struct DeviceQueries {
  DeviceStringFn name;            /**< Query device name into a caller buffer. */
  CapabilityFn capability;       /**< Query device compute capability. */
  DeviceUnsignedFn cores;        /**< Query CUDA core count. */
  MemoryFn memory;               /**< Query framebuffer memory totals. */
  SelectedUnsignedFn clock;      /**< Query selected clock. */
  SelectedUnsignedFn temperature; /**< Query selected thermal sensor. */
  DeviceUnsignedFn power;        /**< Query device power in milliwatts. */
  UtilizationFn utilization;     /**< Query GPU and memory utilization. */
} DeviceQueries;

/** @brief Read an optional NVML system string into a zeroed, terminated buffer. */
static void read_string(StringFn query, char* value, unsigned capacity) {
  if (!query || query(value, capacity) != 0) value[0] = '\0';
  value[capacity - 1] = '\0';
}

/** @brief Fill one device row, marking only successful queries as available. */
static void read_device(const DeviceQueries* query, DeviceHandle device, datamunge_compute_NvidiaDeviceTelemetry* out) {
  if (!query->name || query->name(device, out->name, sizeof(out->name)) != 0) out->name[0] = '\0';
  out->name[sizeof(out->name) - 1] = '\0';
  int major = 0, minor = 0;
  if (query->capability && query->capability(device, &major, &minor) == 0) {
    out->available |= DATAMUNGE_NVIDIA_COMPUTE_CAPABILITY;
    out->compute_major = major;
    out->compute_minor = minor;
  }
  unsigned value = 0;
  if (query->cores && query->cores(device, &value) == 0) {
    out->available |= DATAMUNGE_NVIDIA_CORES;
    out->cores = value;
  }
  Memory memory = {0};
  if (query->memory && query->memory(device, &memory) == 0) {
    out->available |= DATAMUNGE_NVIDIA_MEMORY;
    out->memory_total_bytes = memory.total;
    out->memory_used_bytes = memory.used;
  }
  value = 0;
  if (query->clock && query->clock(device, 0, &value) == 0) {
    out->available |= DATAMUNGE_NVIDIA_GRAPHICS_CLOCK;
    out->graphics_clock_mhz = value;
  }
  value = 0;
  if (query->clock && query->clock(device, 2, &value) == 0) {
    out->available |= DATAMUNGE_NVIDIA_MEMORY_CLOCK;
    out->memory_clock_mhz = value;
  }
  value = 0;
  if (query->temperature && query->temperature(device, 0, &value) == 0) {
    out->available |= DATAMUNGE_NVIDIA_TEMPERATURE;
    out->temperature_celsius = value;
  }
  value = 0;
  if (query->power && query->power(device, &value) == 0) {
    out->available |= DATAMUNGE_NVIDIA_POWER;
    out->power_watts = value / 1000.;
  }
  Utilization utilization = {0};
  if (query->utilization && query->utilization(device, &utilization) == 0) {
    out->available |= DATAMUNGE_NVIDIA_UTILIZATION;
    out->gpu_utilization_percent = utilization.gpu;
    out->memory_utilization_percent = utilization.memory;
  }
}

/** @brief Allocate zeroed output rows, checking for array-size overflow. */
static datamunge_status allocate_devices(size_t count, datamunge_compute_NvidiaTelemetry* out) {
  if (!count) return DATAMUNGE_OK;
  if (count > SIZE_MAX / sizeof(*out->devices))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "NVML device array is too large");
  out->devices = datamunge_calloc(count, sizeof(*out->devices));
  if (!out->devices) return datamunge_error(DATAMUNGE_NO_MEMORY, "allocating NVML device snapshot");
  out->device_count = count;
  return DATAMUNGE_OK;
}

/** @brief Read system details and enumerate devices while NVML is initialized. */
static datamunge_status capture(void* library, GetDeviceFn get_device, datamunge_compute_NvidiaTelemetry* out) {
  const UnsignedFn get_count = (UnsignedFn)datamunge_dl_symbol(library, "nvmlDeviceGetCount_v2");
  unsigned count = 0;
  if (!get_count || get_count(&count) != 0) {
    strcpy(out->diagnostic, "NVML could not enumerate devices");
    return DATAMUNGE_OK;
  }

  read_string((StringFn)datamunge_dl_symbol(library, "nvmlSystemGetDriverVersion"),
              out->driver_version, sizeof(out->driver_version));
  read_string((StringFn)datamunge_dl_symbol(library, "nvmlSystemGetNVMLVersion"),
              out->nvml_version, sizeof(out->nvml_version));
  const IntFn cuda_version = (IntFn)datamunge_dl_symbol(library, "nvmlSystemGetCudaDriverVersion");
  int version = 0;
  if (cuda_version && cuda_version(&version) == 0) {
    out->has_cuda_version = true;
    out->cuda_major = version / 1000;
    out->cuda_minor = (version % 1000) / 10;
  }

  DATAMUNGE_TRY(allocate_devices(count, out));
  if (!count) return DATAMUNGE_OK;
  const DeviceQueries query = {
      (DeviceStringFn)datamunge_dl_symbol(library, "nvmlDeviceGetName"),
      (CapabilityFn)datamunge_dl_symbol(library, "nvmlDeviceGetCudaComputeCapability"),
      (DeviceUnsignedFn)datamunge_dl_symbol(library, "nvmlDeviceGetNumGpuCores"),
      (MemoryFn)datamunge_dl_symbol(library, "nvmlDeviceGetMemoryInfo"),
      (SelectedUnsignedFn)datamunge_dl_symbol(library, "nvmlDeviceGetClockInfo"),
      (SelectedUnsignedFn)datamunge_dl_symbol(library, "nvmlDeviceGetTemperature"),
      (DeviceUnsignedFn)datamunge_dl_symbol(library, "nvmlDeviceGetPowerUsage"),
      (UtilizationFn)datamunge_dl_symbol(library, "nvmlDeviceGetUtilizationRates")};
  for (unsigned i = 0; i < count; ++i) {
    DeviceHandle device = NULL;
    out->devices[i].index = i;
    if (get_device(i, &device) == 0) read_device(&query, device, &out->devices[i]);
  }
  return DATAMUNGE_OK;
}

/** @brief Retain an NVML initialization reference for the duration of the snapshot. */
static datamunge_status with_nvml(void* library, datamunge_compute_NvidiaTelemetry* out) {
  const SessionFn init = (SessionFn)datamunge_dl_symbol(library, "nvmlInit_v2");
  const SessionFn shutdown = (SessionFn)datamunge_dl_symbol(library, "nvmlShutdown");
  const GetDeviceFn get_device = (GetDeviceFn)datamunge_dl_symbol(library, "nvmlDeviceGetHandleByIndex_v2");
  if (!init || !shutdown || !get_device) {
    strcpy(out->diagnostic, "NVML library lacks required functions");
    return DATAMUNGE_OK;
  }
  const int init_status = init();
  if (init_status != 0) {
    datamunge_text_snprintf(out->diagnostic, sizeof(out->diagnostic),
                            "NVML initialization failed (status %d)", init_status);
    return DATAMUNGE_OK;
  }
  const datamunge_status status = capture(library, get_device, out);
  (void)shutdown();
  return status;
}
#endif

datamunge_status datamunge_compute_nvidia_telemetry(datamunge_compute_NvidiaTelemetry* out) {
  if (!out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing NVML snapshot destination");
  *out = (datamunge_compute_NvidiaTelemetry){0};
#if defined(__linux__)
  void* library = datamunge_dl_try_open("libnvidia-ml.so.1");
  if (!library) library = datamunge_dl_try_open("/run/opengl-driver/lib/libnvidia-ml.so.1");
  if (!library) {
    strcpy(out->diagnostic, "NVML library unavailable");
    return DATAMUNGE_OK;
  }
  const datamunge_status status = with_nvml(library, out);
  datamunge_dl_close(library);
  if (status != DATAMUNGE_OK) datamunge_compute_NvidiaTelemetry_dispose(out);
  return status;
#else
  strcpy(out->diagnostic, "NVML telemetry currently requires a Linux driver loader");
  return DATAMUNGE_OK;
#endif
}

void datamunge_compute_NvidiaTelemetry_dispose(datamunge_compute_NvidiaTelemetry* snapshot) {
  if (!snapshot) return;
  datamunge_free(snapshot->devices);
  *snapshot = (datamunge_compute_NvidiaTelemetry){0};
}
