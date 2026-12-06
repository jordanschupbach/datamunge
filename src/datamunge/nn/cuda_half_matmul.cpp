/// @file cuda_half_matmul.cpp
/// @brief Tensor adapter for the native CUDA binary16 matrix product.

#include <datamunge/base/bridge.hpp>
#include <datamunge/nn/cuda_half_matmul.hpp>
#include <stdexcept>

#include "../compute/context_impl.hpp"

namespace datamunge::nn {
/// @brief Host tensor checks and packed views used by the adapter.
namespace {

/// @brief True for a defined rank-two host Float32 tensor.
bool host_matrix(const Tensor& tensor) {
  return tensor.defined() && tensor.dim() == 2 && tensor.dtype() == DType::Float32 &&
         tensor.device().backend == compute::Backend::CPU;
}

/// @brief Borrow a packed C view for the lifetime of its contiguous tensor.
datamunge_cmat_f32 view(const Tensor& packed) {
  return datamunge_cmat_f32_of(
      packed.data_ptr<float>(), std::size_t(packed.size(0)), std::size_t(packed.size(1)));
}
} // namespace

CudaHalfMatmul::CudaHalfMatmul(const compute::Context& context) {
  datamunge_nn_CudaHalfMatmul* native = nullptr;
  base::check(datamunge_nn_CudaHalfMatmul_create(
      compute::detail::ContextAccess::context(context), &native));
  product_.reset(native, datamunge_nn_CudaHalfMatmul_free);
}

Tensor CudaHalfMatmul::operator()(const Tensor& a, const Tensor& b, bool transpose_a) const {
  if (!host_matrix(a) || !host_matrix(b))
    throw std::invalid_argument("CudaHalfMatmul: expected compatible CPU Float32 matrices");
  std::size_t rows = 0, cols = 0;
  base::check(datamunge_nn_cuda_half_matmul_shape(
      std::size_t(a.size(0)),
      std::size_t(a.size(1)),
      std::size_t(b.size(0)),
      std::size_t(b.size(1)),
      transpose_a,
      &rows,
      &cols));
  const Tensor left = a.contiguous(), right = b.contiguous();
  Tensor       result = empty({std::int64_t(rows), std::int64_t(cols)}, DType::Float32);
  base::check(datamunge_nn_CudaHalfMatmul_multiply(
      product_.get(),
      view(left),
      view(right),
      transpose_a,
      datamunge_mat_f32_of(result.data_ptr<float>(), rows, cols)));
  return result;
}

} // namespace datamunge::nn
