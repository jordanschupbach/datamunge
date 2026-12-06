/// @file device_storage.cpp
/// @brief Retained C++ compute handles for native tensor storage operations.
#include "device_storage.hpp"

#include <datamunge/nn/device_storage.h>

#include "../compute/context_impl.hpp"

namespace datamunge::nn::detail {
namespace {

using compute::detail::ContextAccess;

/// @brief Serializes reads and first publication of each Storage's program owner.
std::mutex storage_program_lock;

} // namespace

StorageProgram& storage_program(Storage& storage) {
  {
    std::lock_guard guard(storage_program_lock);
    if (storage.program)
      return *storage.program;
  }
  // This cache never keeps a driver or context alive on its own.
  static thread_local std::weak_ptr<StorageProgram> cached;
  auto existing = cached.lock();
  if (!existing || !existing->context.shares_with(storage.context)) {
    existing = std::make_shared<StorageProgram>();
    existing->context = storage.context;
    datamunge_compute_Program* native;
    base::check(datamunge_nn_storage_program(ContextAccess::context(existing->context), &native));
    existing->program.reset(native);
  }
  std::lock_guard guard(storage_program_lock);
  if (!storage.program)
    storage.program = std::move(existing);
  cached = storage.program;
  return *storage.program;
}

void share_storage_program(Storage& destination, const Storage& source) {
  std::lock_guard guard(storage_program_lock);
  if (!destination.program)
    destination.program = source.program;
}

const compute::Context& default_tensor_context() {
  static const compute::Context context;
  return context;
}

Tensor pack_device(const Tensor& source) {
  Tensor out = empty(source.shape(), source.dtype(), source.context());
  auto& target = *out.impl()->storage;
  auto& input = *source.impl()->storage;
  share_storage_program(target, input);
  if (!target.nbytes)
    return out;

  const auto& shape = source.shape();
  auto& pipeline = storage_program(target);
  base::check(datamunge_nn_storage_pack(
      ContextAccess::context(target.context), pipeline.program.get(),
      ContextAccess::buffer(input.bytes), ContextAccess::buffer(target.bytes), target.nbytes,
      dtype_size(source.dtype()), shape.size(), shape.data(), source.strides().data(), source.offset()));
  share_storage_program(input, target);
  return out;
}

void fill_device(Tensor& destination, const void* pattern, std::size_t width) {
  auto& storage = *destination.impl()->storage;
  if (!storage.nbytes)
    return;
  auto& pipeline = storage_program(storage);
  base::check(datamunge_nn_storage_fill(
      ContextAccess::context(storage.context), pipeline.program.get(),
      ContextAccess::buffer(storage.bytes), storage.nbytes, pattern, width));
}

} // namespace datamunge::nn::detail
