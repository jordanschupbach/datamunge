/// @file nvidia_telemetry.cpp
/// @brief C++ adapters for native NVML snapshots.

#include <datamunge/base/bridge.hpp>
#include <datamunge/compute/nvidia_telemetry.h>
#include <datamunge/compute/nvidia_telemetry.hpp>

namespace datamunge::compute {
/// @brief Conversions from the C snapshot to C++ value types.
namespace {

/// @brief Convert one native availability flag and reading to an optional value.
template<class Value>
std::optional<Value> optional_metric(unsigned available, datamunge_compute_NvidiaMetric flag, Value value) {
  return available & flag ? std::optional<Value>{std::move(value)} : std::nullopt;
}

/// @brief Convert an NVML device row into the owning C++ representation.
NvidiaDeviceTelemetry cpp_device(const datamunge_compute_NvidiaDeviceTelemetry& device) {
  const auto present = device.available;
  return {
      device.index,
      device.name,
      optional_metric(present, DATAMUNGE_NVIDIA_COMPUTE_CAPABILITY, std::pair{device.compute_major, device.compute_minor}),
      optional_metric(present, DATAMUNGE_NVIDIA_CORES, device.cores),
      optional_metric(present, DATAMUNGE_NVIDIA_MEMORY, device.memory_total_bytes),
      optional_metric(present, DATAMUNGE_NVIDIA_MEMORY, device.memory_used_bytes),
      optional_metric(present, DATAMUNGE_NVIDIA_GRAPHICS_CLOCK, device.graphics_clock_mhz),
      optional_metric(present, DATAMUNGE_NVIDIA_MEMORY_CLOCK, device.memory_clock_mhz),
      optional_metric(present, DATAMUNGE_NVIDIA_TEMPERATURE, device.temperature_celsius),
      optional_metric(present, DATAMUNGE_NVIDIA_POWER, device.power_watts),
      optional_metric(present, DATAMUNGE_NVIDIA_UTILIZATION, device.gpu_utilization_percent),
      optional_metric(present, DATAMUNGE_NVIDIA_UTILIZATION, device.memory_utilization_percent)};
}

} // namespace

NvidiaTelemetry nvidia_telemetry() {
  datamunge_compute_NvidiaTelemetry snapshot{};
  const base::Handle<datamunge_compute_NvidiaTelemetry, datamunge_compute_NvidiaTelemetry_dispose> owned(&snapshot);
  base::check(datamunge_compute_nvidia_telemetry(owned.get()));
  NvidiaTelemetry output;
  output.driver_version = snapshot.driver_version;
  output.nvml_version = snapshot.nvml_version;
  output.diagnostic = snapshot.diagnostic;
  if (snapshot.has_cuda_version) output.cuda_version = {snapshot.cuda_major, snapshot.cuda_minor};
  output.devices.reserve(snapshot.device_count);
  for (size_t i = 0; i < snapshot.device_count; ++i)
    output.devices.push_back(cpp_device(snapshot.devices[i]));
  return output;
}

} // namespace datamunge::compute
