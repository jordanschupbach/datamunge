#pragma once

/// @file detail.hpp
/// @brief C++ adapters for native layout, typed callbacks and tensor storage.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <datamunge/base/bridge.hpp>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "datamunge/nn/autograd.hpp"
#include "datamunge/nn/ops.hpp"
#include "datamunge/nn/parallel.hpp"
#include "datamunge/nn/tensor.hpp"
#include "detail_impl.h"
#include "shape_impl.h"

namespace datamunge::nn::detail {

/// @brief Carries an element type as a value for compile-time dispatch inside a generic callback.
/// @tparam T Concrete scalar storage type selected for a tensor dtype.
template<typename T>
struct Tag {
  /// @brief Scalar type carried by this tag.
  using type = T;
};

/// Calls f(Tag<T>{}) with T the C++ type of `dtype`.
template<typename F>
decltype(auto) dispatch(DType dtype, F&& f) {
  switch (dtype) {
    case DType::Bool:
      return f(Tag<bool>{});
    case DType::Int32:
      return f(Tag<std::int32_t>{});
    case DType::Int64:
      return f(Tag<std::int64_t>{});
    case DType::Float32:
      return f(Tag<float>{});
    case DType::Float64:
      return f(Tag<double>{});
  }
  throw std::logic_error("nn: unknown dtype");
}

/// Like dispatch, but only for float dtypes.
template<typename F>
decltype(auto) dispatch_float(DType dtype, const char* what, F&& f) {
  switch (dtype) {
    case DType::Float32:
      return f(Tag<float>{});
    case DType::Float64:
      return f(Tag<double>{});
    default:
      throw std::invalid_argument(
          std::string(what) + ": expected a float tensor, got " + dtype_name(dtype));
  }
}

/// @brief Converts a negative axis relative to rank and checks that the result is in [0, rank).
/// @param axis Axis, with negative values relative to rank.
/// @param rank Nonnegative number of dimensions.
/// @param what Operation name for diagnostics.
/// @return The corresponding nonnegative axis.
/// @throws std::invalid_argument For an out-of-range axis.
inline std::int64_t normalize_axis(std::int64_t axis, std::int64_t rank, const char* what) {
  std::size_t normalized = 0;
  const auto  status =
      datamunge_nn_shape_axis_inline(axis, static_cast<std::size_t>(rank), what, &normalized);
  if (status != DATAMUNGE_OK)
    base::check(status);
  return static_cast<std::int64_t>(normalized);
}

/// A tensor viewing `base`'s storage with a new shape/strides/offset.
inline Tensor make_view(const Tensor& base, Shape shape, Shape strides, std::int64_t offset) {
  auto impl     = std::make_shared<TensorImpl>();
  impl->storage = base.impl()->storage;
  impl->shape   = std::move(shape);
  impl->strides = std::move(strides);
  impl->offset  = offset;
  impl->dtype   = base.dtype();
  return Tensor(std::move(impl));
}

/// @brief Return the source strides expanded to a compatible broadcast shape.
/// @param t Source tensor.
/// @param out_shape Broadcast destination shape.
/// @return Strides in elements, with zero strides for inserted and stretched axes.
inline Shape broadcast_strides(const Tensor& t, const Shape& out_shape) {
  const auto& shape = t.shape();
  Shape       out(out_shape.size());
  if (!shape.empty())
    datamunge_nn_shape_broadcast_tail_strides_inline(
        {shape.data(), shape.size()}, t.strides().data(), out.data() + (out.size() - shape.size()));
  return out;
}

/// @brief Elementwise grain for native parallel submissions.
constexpr std::int64_t kParallelGrain = 32768;

/// out[i] = f(i) for i in [0, n), in parallel for large n.
///
/// The chunk callback crosses a std::function boundary, so inside it the
/// compiler only sees the functor through a reference and must assume the
/// loop's stores may alias its captured scalars (a leaky-ReLU slope, a bias
/// value...), which blocks vectorisation. Running a local copy of the functor
/// keeps those captures in registers; kernels therefore capture by value.
template<typename F>
void parallel_elements(std::int64_t n, F&& f) {
  parallel_for(0, n, kParallelGrain, [&](std::int64_t lo, std::int64_t hi) {
    auto body = f;
    for (std::int64_t i = lo; i < hi; ++i)
      body(i);
  });
}

/// @brief Borrows the storage base as T*, without applying the tensor's logical offset.
/// @tparam T Element type, which the caller must ensure matches the tensor dtype.
/// @pre The tensor is defined and has valid storage. No dtype or bounds check is performed.
/// @throws std::logic_error GPU storage cannot be accessed by a host numerical kernel.
template<typename T>
T* raw_data(const Tensor& t) {
  return reinterpret_cast<T*>(t.impl()->storage->bytes.host_data());
}

/// @brief Find the common row pitch for kernels that can read padded tensor rows.
/// @param t Tensor whose last axis contains consecutive elements.
/// @return The row pitch in elements, or -1 if a contiguous copy is needed.
inline std::int64_t uniform_row_stride(const Tensor& t) {
  const auto& shape = t.shape();
  return datamunge_nn_uniform_row_stride_inline(shape.data(), t.strides().data(), shape.size());
}

/// The same tensor without history, for use inside kernels.
inline Tensor nograd(const Tensor& t) {
  return t.defined() ? t.detach() : t;
}

/// Converts without recording (kernel use).
Tensor cast_raw(const Tensor& x, DType dtype);

/// @brief Reject GPU input before entering a CPU-only numerical path, including empty inputs.
/// @param tensor Defined input tensor.
/// @param operation Name included in the unsupported-backend diagnostic.
/// @throws std::logic_error The tensor is not backed by CPU memory.
inline void require_cpu(const Tensor& tensor, const char* operation) {
  if (tensor.device().backend != compute::Backend::CPU)
    throw std::logic_error(
        std::string(operation) + ": native numerical GPU kernel is not implemented");
}

/// @brief Prepare a CPU numerical input, casting with history only when dtype changes.
/// @throws std::logic_error GPU input needs a native numerical dispatch path.
inline Tensor as_dtype(const Tensor& x, DType dtype) {
  require_cpu(x, "as_dtype");
  return x.dtype() == dtype ? x : cast(x, dtype);
}

} // namespace datamunge::nn::detail
