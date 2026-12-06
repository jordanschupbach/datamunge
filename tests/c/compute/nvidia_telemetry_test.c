#include <datamunge/compute/nvidia_telemetry.h>

#include "../check.h"

int main(void) {
  CHECK_STATUS(datamunge_compute_nvidia_telemetry(NULL), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "missing NVML snapshot destination");

  datamunge_compute_NvidiaTelemetry snapshot = {0};
  CHECK_OK(datamunge_compute_nvidia_telemetry(&snapshot));
  CHECK_STR(datamunge_last_error(), "missing NVML snapshot destination");
  CHECK(snapshot.driver_version[sizeof(snapshot.driver_version) - 1] == '\0');
  CHECK(snapshot.nvml_version[sizeof(snapshot.nvml_version) - 1] == '\0');
  CHECK(snapshot.diagnostic[sizeof(snapshot.diagnostic) - 1] == '\0');
  CHECK((snapshot.devices != NULL) == (snapshot.device_count != 0));
  if (snapshot.diagnostic[0]) {
    CHECK(snapshot.device_count == 0);
    CHECK(snapshot.driver_version[0] == '\0');
    CHECK(snapshot.nvml_version[0] == '\0');
    CHECK(!snapshot.has_cuda_version);
  }
  const unsigned flags =
      DATAMUNGE_NVIDIA_COMPUTE_CAPABILITY | DATAMUNGE_NVIDIA_CORES | DATAMUNGE_NVIDIA_MEMORY |
      DATAMUNGE_NVIDIA_GRAPHICS_CLOCK | DATAMUNGE_NVIDIA_MEMORY_CLOCK | DATAMUNGE_NVIDIA_TEMPERATURE |
      DATAMUNGE_NVIDIA_POWER | DATAMUNGE_NVIDIA_UTILIZATION;
  for (size_t i = 0; i < snapshot.device_count; ++i) {
    const datamunge_compute_NvidiaDeviceTelemetry* device = &snapshot.devices[i];
    CHECK(device->index == i);
    CHECK((device->available & ~flags) == 0);
    CHECK(device->name[sizeof(device->name) - 1] == '\0');
    if (device->available & DATAMUNGE_NVIDIA_POWER) CHECK(device->power_watts >= 0);
  }
  datamunge_compute_NvidiaTelemetry_dispose(&snapshot);
  CHECK(snapshot.devices == NULL);
  CHECK(snapshot.device_count == 0);
  CHECK(snapshot.diagnostic[0] == '\0');
  datamunge_compute_NvidiaTelemetry_dispose(&snapshot);
  datamunge_compute_NvidiaTelemetry_dispose(NULL);

  return check_finish();
}
