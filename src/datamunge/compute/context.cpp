/// @file context.cpp
/// @brief compute::Context, Buffer and Program as wrappers over compute/context.h. The CUDA and
///        Vulkan executors are still C++ (gpu.hpp); they are handed to the C context through
///        the private table in gpu.h.
#include <datamunge/compute/context.hpp>

#include <datamunge/base/alloc.h>
#include <datamunge/base/bridge.hpp>

#include <cstring>
#include <exception>
#include <mutex>
#include <stdexcept>

#include "gpu.h"
#include "gpu.hpp"

namespace datamunge::compute {
namespace {

datamunge_compute_Device to_c(Device device) {
  return {static_cast<datamunge_compute_Backend>(device.backend), device.index};
}

Device from_c(datamunge_compute_Device device) {
  return {static_cast<Backend>(device.backend), device.index};
}

/// A borrowed C view of a buffer's (private) members.
datamunge_compute_Buffer view(datamunge_compute_Allocation* allocation, std::size_t offset, std::size_t size) {
  return {allocation, offset, size};
}

// ------------------------------------------------------------------ GPU executor trampolines

using DevicePtr     = std::shared_ptr<detail::GpuDevice>;
using AllocationPtr = std::shared_ptr<detail::GpuAllocation>;
using ProgramPtr    = std::shared_ptr<detail::GpuProgram>;

detail::GpuDevice& gpu(void* device) { return **static_cast<DevicePtr*>(device); }

detail::GpuArgument arg(datamunge_compute_GpuArgument a) {
  return {*static_cast<AllocationPtr*>(a.allocation), a.offset, a.size};
}

MatrixProduct product_of(const datamunge_compute_MatrixProduct& p) {
  MatrixProduct out;
  out.rows        = p.rows;
  out.columns     = p.columns;
  out.inner       = p.inner;
  out.type        = static_cast<MatrixType>(p.type);
  out.transpose_a = p.transpose_a != 0;
  out.transpose_b = p.transpose_b != 0;
  return out;
}

KernelSource source_of(const datamunge_compute_KernelSource& s) {
  KernelSource out;
  out.entry.assign(s.entry, s.entry_size);
  if (s.spirv) out.spirv.assign(s.spirv, s.spirv + s.spirv_words);
  if (s.ptx) out.ptx.assign(s.ptx, s.ptx_size);
  out.buffers         = s.buffers;
  out.parameter_bytes = s.parameter_bytes;
  out.local_size      = {s.local_size[0], s.local_size[1], s.local_size[2]};
  return out;
}

const datamunge_compute_GpuOps gpu_ops = {
    [](void* device) { delete static_cast<DevicePtr*>(device); },
    [](void* device, std::size_t bytes, void** out) {
      return base::guard([&] { *out = new AllocationPtr(gpu(device).allocate(bytes)); });
    },
    [](void* allocation) { delete static_cast<AllocationPtr*>(allocation); },
    [](void* device, datamunge_compute_GpuArgument destination, const void* source, std::size_t bytes) {
      return base::guard([&] { gpu(device).upload(arg(destination), source, bytes); });
    },
    [](void* device, void* destination, datamunge_compute_GpuArgument source, std::size_t bytes) {
      return base::guard([&] { gpu(device).download(destination, arg(source), bytes); });
    },
    [](void* device, datamunge_compute_GpuArgument destination, datamunge_compute_GpuArgument source,
       std::size_t bytes) { return base::guard([&] { gpu(device).copy(arg(destination), arg(source), bytes); }); },
    [](void* device, datamunge_compute_GpuArgument buffer, std::uint8_t value) {
      return base::guard([&] { gpu(device).fill(arg(buffer), value); });
    },
    [](void* device) -> int { return gpu(device).supports_matmul(); },
    [](void* device, datamunge_compute_GpuArgument destination, datamunge_compute_GpuArgument a,
       datamunge_compute_GpuArgument b, const datamunge_compute_MatrixProduct* product) {
      return base::guard([&] { gpu(device).matmul(arg(destination), arg(a), arg(b), product_of(*product)); });
    },
    [](void* device, const datamunge_compute_KernelSource* source, void** out) {
      return base::guard([&] { *out = new ProgramPtr(gpu(device).program(source_of(*source))); });
    },
    [](void* program) { delete static_cast<ProgramPtr*>(program); },
    [](void* device, void* program, const datamunge_compute_GpuArgument* arguments, std::size_t count,
       const void* parameters, std::size_t parameter_bytes, const std::uint32_t groups[3]) {
      return base::guard([&] {
        std::vector<detail::GpuArgument> args;
        args.reserve(count);
        for (std::size_t i = 0; i < count; ++i) args.push_back(arg(arguments[i]));
        gpu(device).dispatch(**static_cast<ProgramPtr*>(program), args, parameters, parameter_bytes,
                             {groups[0], groups[1], groups[2]});
      });
    },
    [](void* device) { return base::guard([&] { gpu(device).synchronize(); }); },
};

DevicePtr make_gpu(Device device) {
  switch (device.backend) {
    case Backend::CUDA:
      return detail::make_cuda(device.index);
    case Backend::Vulkan:
      return detail::make_vulkan(device.index);
    case Backend::CPU:
      break;
  }
  throw std::invalid_argument("CPU has no native GPU backend");
}

} // namespace

std::string backend_name(Backend backend) {
  const char* name = nullptr;
  base::check(datamunge_compute_backend_name(static_cast<datamunge_compute_Backend>(backend), &name));
  return name;
}

std::uint32_t device_count(Backend backend) {
  switch (backend) {
    case Backend::CUDA:
      return detail::cuda_device_count();
    case Backend::Vulkan:
      return detail::vulkan_device_count();
    case Backend::CPU:
      break;
  }
  std::uint32_t count = 0;
  base::check(datamunge_compute_device_count(static_cast<datamunge_compute_Backend>(backend), &count));
  return count;
}

DeviceInfo probe(Device device) {
  backend_name(device.backend);
  if (device.backend == Backend::CPU && device.index == 0)
    return {device, true, "CPU", {}};
  if (device.backend == Backend::CPU)
    return {device, false, {}, "CPU device index must be zero"};
  try {
    auto native = make_gpu(device);
    return {device, true, native->name(), {}};
  } catch (const std::exception& e) {
    return {device, false, {}, e.what()};
  }
}

Context::Context(Device device, std::size_t workers) {
  datamunge_compute_Context* context = nullptr;
  if (device.backend == Backend::CPU || !workers) {
    base::check(datamunge_compute_Context_create(to_c(device), workers, &context));
  } else {
    backend_name(device.backend);
    auto native = std::make_unique<DevicePtr>(make_gpu(device));
    // create_gpu takes over the executor, also when it fails.
    base::check(datamunge_compute_Context_create_gpu(to_c(device), &gpu_ops, native.release(), &context));
  }
  state_.reset(context, datamunge_compute_Context_release);
}

Device Context::device() const noexcept {
  return from_c(datamunge_compute_Context_device(state_.get()));
}

bool Context::shares_with(const Context& other) const noexcept {
  return state_ == other.state_;
}

std::size_t Context::workers() const noexcept {
  return datamunge_compute_Context_workers(state_.get());
}

std::size_t Context::live_bytes() const noexcept {
  return datamunge_compute_Context_live_bytes(state_.get());
}

bool Context::supports_matmul() const noexcept {
  return datamunge_compute_Context_supports_matmul(state_.get()) != 0;
}

Buffer Context::allocate(std::size_t bytes) const {
  datamunge_compute_Buffer c{};
  base::check(datamunge_compute_allocate(state_.get(), bytes, &c));
  Buffer buffer;
  buffer.allocation_.reset(c.allocation, [](datamunge_compute_Allocation* allocation) {
    datamunge_compute_Buffer owner{allocation, 0, 0};
    datamunge_compute_Buffer_release(&owner);
  });
  buffer.size_ = bytes;
  return buffer;
}

Device Buffer::device() const {
  datamunge_compute_Device device{};
  base::check(datamunge_compute_Buffer_device(view(allocation_.get(), offset_, size_), &device));
  return from_c(device);
}

Buffer Buffer::slice(std::size_t offset, std::size_t size) const {
  datamunge_compute_Buffer out{};
  base::check(datamunge_compute_Buffer_slice(view(allocation_.get(), offset_, size_), offset, size, &out));
  Buffer result = *this;
  result.offset_ = out.offset;
  result.size_   = out.size;
  return result;
}

std::uint8_t* Buffer::host_data() {
  std::uint8_t* data = nullptr;
  base::check(datamunge_compute_Buffer_host_data(view(allocation_.get(), offset_, size_), &data));
  return data;
}

const std::uint8_t* Buffer::host_data() const {
  std::uint8_t* data = nullptr;
  base::check(datamunge_compute_Buffer_host_data(view(allocation_.get(), offset_, size_), &data));
  return data;
}

#define DM_BUFFER(b) view((b).allocation_.get(), (b).offset_, (b).size_)

void Context::copy(Buffer& destination, const Buffer& source, std::size_t bytes) const {
  base::check(datamunge_compute_copy(state_.get(), DM_BUFFER(destination), DM_BUFFER(source), bytes));
}

void Context::fill(Buffer& buffer, std::uint8_t value) const {
  base::check(datamunge_compute_fill(state_.get(), DM_BUFFER(buffer), value));
}

void Context::upload(Buffer& destination, const void* source, std::size_t bytes) const {
  base::check(datamunge_compute_upload(state_.get(), DM_BUFFER(destination), source, bytes));
}

void Context::download(void* destination, const Buffer& source, std::size_t bytes) const {
  base::check(datamunge_compute_download(state_.get(), destination, DM_BUFFER(source), bytes));
}

void Context::matmul(Buffer& destination, const Buffer& a, const Buffer& b, const MatrixProduct& product) const {
  const datamunge_compute_MatrixProduct p{product.rows,
                                          product.columns,
                                          product.inner,
                                          static_cast<datamunge_compute_MatrixType>(product.type),
                                          product.transpose_a,
                                          product.transpose_b};
  base::check(datamunge_compute_matmul(state_.get(), DM_BUFFER(destination), DM_BUFFER(a), DM_BUFFER(b), &p));
}

Program Context::program(const KernelSource& source) const {
  const datamunge_compute_KernelSource s{source.entry.data(),
                                         source.entry.size(),
                                         source.spirv.data(),
                                         source.spirv.size(),
                                         source.ptx.data(),
                                         source.ptx.size(),
                                         source.buffers,
                                         source.parameter_bytes,
                                         {source.local_size[0], source.local_size[1], source.local_size[2]}};
  datamunge_compute_Program* program = nullptr;
  base::check(datamunge_compute_program(state_.get(), &s, &program));
  Program result;
  result.state_.reset(program, datamunge_compute_Program_release);
  return result;
}

void Context::dispatch(const Program& program, const std::vector<Buffer>& buffers, const void* parameters,
                       std::size_t parameter_bytes, std::array<std::uint32_t, 3> groups) const {
  std::vector<datamunge_compute_Buffer> views;
  views.reserve(buffers.size());
  for (const auto& b : buffers) views.push_back(DM_BUFFER(b));
  base::check(datamunge_compute_dispatch(state_.get(), program.state_.get(), views.data(), views.size(), parameters,
                                         parameter_bytes, groups.data()));
}

#undef DM_BUFFER

namespace {

/// One parallel_for call: the callback and the first exception any lane threw.
struct Job {
  const std::function<void(std::size_t)>* function;
  std::mutex                              mutex;
  std::exception_ptr                      error;
};

datamunge_status run_index(void* user, std::size_t index) {
  auto* job = static_cast<Job*>(user);
  try {
    (*job->function)(index);
    return DATAMUNGE_OK;
  } catch (...) {
    std::lock_guard<std::mutex> lock(job->mutex);
    if (!job->error) job->error = std::current_exception();
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "a callback threw a C++ exception");
  }
}

} // namespace

void Context::parallel_for(std::size_t count, const std::function<void(std::size_t)>& function) const {
  Job job{&function, {}, nullptr};
  const auto status =
      datamunge_compute_parallel_for(state_.get(), count, function ? run_index : nullptr, &job);
  if (job.error) std::rethrow_exception(job.error);
  base::check(status);
}

void Context::synchronize() const {
  base::check(datamunge_compute_synchronize(state_.get()));
}

} // namespace datamunge::compute
