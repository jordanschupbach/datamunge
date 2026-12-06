/// @file convert.cpp
/// @brief C++ ownership and allocation adapters for native tensor conversions.

#include "datamunge/nn/convert.hpp"

#include <datamunge/base/bridge.hpp>
#include <datamunge/nn/convert.h>

namespace datamunge::nn {

Tensor from_linalg(const linalg::Tensor& tensor) {
  Shape shape(tensor.shape().size());
  int dtype;
  base::check(datamunge_nn_from_linalg_shape(tensor.c_handle(), shape.data(), shape.size(), &dtype));
  Tensor out = empty(shape, static_cast<DType>(dtype));
  auto& destination = out.impl()->storage->bytes;
  base::check(datamunge_nn_from_linalg_copy(tensor.c_handle(), destination.host_data(), destination.size()));
  return out;
}

linalg::Tensor to_linalg(const Tensor& tensor) {
  if (tensor.device().backend != compute::Backend::CPU)
    throw std::logic_error("to_vector: transfer GPU tensors to an explicit CPU context first");
  const auto& source = tensor.impl()->storage->bytes;
  const auto& shape = tensor.shape();
  datamunge_linalg_Tensor* raw = nullptr;
  base::check(datamunge_nn_to_linalg(
      source.host_data(), {source.size(), tensor.strides().data(), tensor.offset()},
      static_cast<int>(tensor.dtype()), shape.data(), shape.size(), &raw));
  base::Handle<datamunge_linalg_Tensor, datamunge_linalg_Tensor_free> guard(raw);
  linalg::Tensor out(guard.get());
  (void)guard.release();
  return out;
}

} // namespace datamunge::nn
