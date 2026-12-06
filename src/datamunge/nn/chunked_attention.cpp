/// @file chunked_attention.cpp
/// @brief Adapt CPU tensors to the C CUDA chunked attention executor.
#include <datamunge/nn/chunked_attention.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/nn/chunked_attention.h>

#include <limits>
#include <stdexcept>

#include "../compute/context_impl.hpp"

namespace datamunge::nn {
/// @brief Borrowed tensor views for the native chunked attention call.
namespace {

/// @brief Confirm the rank, host dtype and indexing limit before borrowing tensor storage.
bool valid(const Tensor& value) {
  return value.defined() && value.dim() == 2 && value.numel() > 0 &&
         value.numel() <= std::numeric_limits<std::uint32_t>::max() &&
         value.dtype() == DType::Float64 && value.device().backend == compute::Backend::CPU;
}

/// @brief Borrow the tensor with its original strides and logical origin.
datamunge_cmat_f64 input(const Tensor& value) {
  return {value.data_ptr<double>(), static_cast<std::size_t>(value.size(0)),
          static_cast<std::size_t>(value.size(1)), static_cast<std::ptrdiff_t>(value.strides()[0]),
          static_cast<std::ptrdiff_t>(value.strides()[1])};
}

/// @brief Borrow the allocated packed result storage.
datamunge_mat_f64 output(Tensor& value) {
  return datamunge_mat_f64_of(value.data_ptr<double>(), static_cast<std::size_t>(value.size(0)),
                              static_cast<std::size_t>(value.size(1)));
}

} // namespace

ChunkedAttentionResult cuda_chunked_attention(const compute::Context& context, const Tensor& q, const Tensor& k,
                                              const Tensor& v, const Tensor& upstream, std::uint32_t query_tile,
                                              std::uint32_t key_tile) {
  if (context.device().backend != compute::Backend::CUDA || !query_tile || !key_tile ||
      !valid(q) || !valid(k) || !valid(v) || !valid(upstream) ||
      q.size(1) != k.size(1) || k.size(0) != v.size(0) ||
      upstream.size(0) != q.size(0) || upstream.size(1) != v.size(1))
    throw std::invalid_argument("cuda_chunked_attention: expected CUDA and compatible nonempty CPU Float64 matrices");
  ChunkedAttentionResult result{empty(upstream.shape(), DType::Float64), empty(q.shape(), DType::Float64),
                                empty(k.shape(), DType::Float64), empty(v.shape(), DType::Float64)};
  base::check(datamunge_nn_cuda_chunked_attention(
      compute::detail::ContextAccess::context(context), input(q), input(k), input(v), input(upstream),
      query_tile, key_tile, {output(result.output), output(result.dq), output(result.dk), output(result.dv)}));
  return result;
}

} // namespace datamunge::nn
