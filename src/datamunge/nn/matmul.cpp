/// @file matmul.cpp
/// @brief CPU and optional CUDA matrix products with native reverse-mode derivatives.

#include <datamunge/base/bridge.hpp>

#include "../compute/context_impl.hpp"
#include "detail.hpp"
#include "gemm.hpp"
#include "matmul_impl.h"

namespace datamunge::nn {

using detail::as_dtype;

namespace {

using Grads = std::vector<Tensor>;
using compute::detail::ContextAccess;

/// @brief Borrow a packed compute buffer starting at its first logical element.
datamunge_compute_Buffer packed_buffer(const Tensor& tensor) {
  const auto& bytes = tensor.impl()->storage->bytes;
  const auto origin = static_cast<std::size_t>(tensor.offset()) * dtype_size(tensor.dtype());
  const auto buffer = ContextAccess::buffer(bytes);
  datamunge_compute_Buffer packed{};
  base::check(datamunge_compute_Buffer_slice(buffer, origin, bytes.size() - origin, &packed));
  return packed;
}

/// @brief Retain the shape-rich C++ diagnostics for invalid matrix products.
void check_matmul_shape(datamunge_status status, const Shape& a, const Shape& b, bool transposed) {
  if (status == DATAMUNGE_INVALID_ARGUMENT) {
    const std::string_view diagnostic = datamunge_last_error();
    if (diagnostic == "matmul: inner dimensions differ")
      throw std::invalid_argument("matmul: inner dimensions differ: " + shape_str(a) + " @ " + shape_str(b) +
                                  (transposed ? " (after transposes)" : ""));
    if (diagnostic == "cannot broadcast incompatible shapes")
      throw std::invalid_argument("cannot broadcast shapes " + shape_str(Shape(a.begin(), a.end() - 2)) +
                                  " and " + shape_str(Shape(b.begin(), b.end() - 2)));
  }
  if (status != DATAMUNGE_OK)
    base::check(status);
}

} // namespace

Tensor matmul(const Tensor& a, const Tensor& b, bool transpose_a, bool transpose_b) {
  if (a.dim() < 2 || b.dim() < 2)
    throw std::invalid_argument(
        "matmul: inputs need rank >= 2, got " + shape_str(a.shape()) + " and " +
        shape_str(b.shape()));
  DType dt = promote_types(a.dtype(), b.dtype());
  if (dt == DType::Bool)
    dt = DType::Int64;
  const bool native =
      a.device().backend != compute::Backend::CPU || b.device().backend != compute::Backend::CPU;
  if (native &&
      (a.device().backend != compute::Backend::CUDA || !a.context().shares_with(b.context()) ||
       a.dtype() != b.dtype() || (dt != DType::Float32 && dt != DType::Float64)))
    throw std::invalid_argument(
        "matmul: CUDA operands require one context and matching Float32/Float64 dtypes");
  if (native && !a.context().supports_matmul())
    throw std::logic_error("matmul: this device has no GEMM (Context::matmul)");
  Tensor ac = native ? a : as_dtype(a, dt), bc = native ? b : as_dtype(b, dt);

  Tensor out;
  {
    NoGradGuard guard;
    const Shape& sa = ac.shape();
    const Shape& sb = bc.shape();
    Shape shape(std::max(sa.size(), sb.size()));
    datamunge_nn_MatmulPlan plan;
    const auto status = datamunge_nn_matmul_plan(
        sa.data(), sa.size(), sb.data(), sb.size(), transpose_a, transpose_b, shape.data(), &plan);
    if (status != DATAMUNGE_OK)
      check_matmul_shape(status, sa, sb, transpose_a || transpose_b);
    out = native ? empty(shape, dt, ac.context()) : empty(shape, dt);
    if (native) {
      const Tensor pa = ac.contiguous(), pb = bc.contiguous();
      const auto product = datamunge_nn_matmul_device(
          &plan, static_cast<int>(dt), ContextAccess::context(ac.context()), packed_buffer(pa), packed_buffer(pb),
          ContextAccess::buffer(out.impl()->storage->bytes));
      if (product != DATAMUNGE_OK) base::check(product);
    } else if (plan.count && plan.output_elements) {
      const auto width = dtype_size(dt);
      const Tensor pa = ac.contiguous(), pb = bc.contiguous();
      const auto* left = pa.impl()->storage->bytes.host_data();
      const auto* right = pb.impl()->storage->bytes.host_data();
      const auto product = datamunge_nn_matmul_work(
          &plan, static_cast<int>(dt), left ? left + pa.offset() * width : nullptr,
          right ? right + pb.offset() * width : nullptr, out.impl()->storage->bytes.host_data(),
          detail::gemm_workspace());
      if (product != DATAMUNGE_OK) base::check(product);
    }
  }
  SavedTensor sa(ac), sb(bc);
  const bool  need_a = ac.requires_grad(), need_b = bc.requires_grad();
  record(
      "BatchMatMulV2",
      {ac, bc},
      {out},
      [sa, sb, transpose_a, transpose_b, need_a, need_b](const Grads& g, const Grads&) {
        const Tensor& A = sa.get();
        const Tensor& B = sb.get();
        Tensor        ga, gb;
        if (!transpose_a && !transpose_b) {
          if (need_a)
            ga = matmul(g[0], B, false, true);
          if (need_b)
            gb = matmul(A, g[0], true, false);
        } else if (transpose_a && !transpose_b) {
          if (need_a)
            ga = matmul(B, g[0], false, true);
          if (need_b)
            gb = matmul(A, g[0], false, false);
        } else if (!transpose_a && transpose_b) {
          if (need_a)
            ga = matmul(g[0], B, false, false);
          if (need_b)
            gb = matmul(g[0], A, true, false);
        } else {
          if (need_a)
            ga = matmul(B, g[0], true, true);
          if (need_b)
            gb = matmul(g[0], A, true, true);
        }
        return Grads{
            ga.defined() ? sum_to(ga, A.shape()) : ga, gb.defined() ? sum_to(gb, B.shape()) : gb};
      });
  return out;
}

Tensor bias_add(const Tensor& x, const Tensor& bias) {
  if (bias.dim() != 1 || x.dim() < 1 || bias.shape()[0] != x.shape().back())
    throw std::invalid_argument(
        "bias_add: bias " + shape_str(bias.shape()) + " must be 1-D and match the last axis of " +
        shape_str(x.shape()));
  return add(x, bias);
}

Tensor dot(const Tensor& a, const Tensor& b) {
  if (a.dim() != 1 || b.dim() != 1 || a.shape()[0] != b.shape()[0])
    throw std::invalid_argument(
        "dot: need two 1-D tensors of equal length, got " + shape_str(a.shape()) + " and " +
        shape_str(b.shape()));
  return sum(mul(a, b));
}

Tensor outer(const Tensor& a, const Tensor& b) {
  if (a.dim() != 1 || b.dim() != 1)
    throw std::invalid_argument("outer: need two 1-D tensors");
  return mul(reshape(a, {-1, 1}), reshape(b, {1, -1}));
}

} // namespace datamunge::nn
