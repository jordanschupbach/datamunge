/// @file reduce.cpp
/// @brief Tensor storage, operation, and autograd adapters for native reductions.

#include <datamunge/nn/reduce.h>

#include <array>
#include <cstdlib>
#include <datamunge/base/bridge.hpp>
#include <span>
#include <stdexcept>
#include <utility>

#include "detail.hpp"
#include "shape_impl.h"

namespace datamunge::nn {

using detail::as_dtype;
using detail::nograd;

/// @brief Helpers private to the tensor adapter.
namespace {

/// @brief Tensors passed to and from an autograd node.
using Grads = std::vector<Tensor>;

/// @brief Forward compositions pass tensors by borrowed reference.
using ReduceOperand = const Tensor&;
/// @brief Forward compositions produce their tensors directly.
using ReduceValue = Tensor;
/// @brief Reduction axes shared by tensor primitives.
using ReduceContext = const Axes;

/// @brief Convert the input to its floating tensor dtype.
Tensor reduce_float(ReduceContext*, ReduceOperand x) {
  return as_dtype(x, to_floating(x.dtype()));
}

/// @brief Execute a sum with axes that are already validated and sorted.
Tensor sum_normalized(const Tensor& x, std::span<const std::int64_t> axes, bool keepdims);

/// @brief Sum the selected axes without repeating the mean's axis validation.
Tensor reduce_mean_sum(ReduceContext* axes, ReduceOperand x, bool keepdims) {
  return sum_normalized(x, *axes, keepdims);
}

/// @brief Sum the selected axes with the existing recording and dispatch rules.
Tensor reduce_sum(ReduceContext* axes, ReduceOperand x, bool keepdims) {
  return sum(x, *axes, keepdims);
}

/// @brief Compute a mean with the same axis validation and graph as the public operation.
Tensor reduce_average(ReduceContext* axes, ReduceOperand x, bool keepdims) {
  return mean(x, *axes, keepdims);
}

/// @brief Divide by the reduced extent in the tensor dtype.
Tensor reduce_count_div(ReduceContext*, ReduceOperand x, std::int64_t count) {
  return div(x, scalar(static_cast<double>(count), x.dtype()));
}

/// @brief Preserve the recorded elementwise difference.
Tensor reduce_sub(ReduceContext*, ReduceOperand x, ReduceOperand y) {
  return sub(x, y);
}

/// @brief Preserve the recorded elementwise square.
Tensor reduce_square(ReduceContext*, ReduceOperand x) {
  return square(x);
}

/// @brief Preserve the recorded elementwise square root.
Tensor reduce_sqrt(ReduceContext*, ReduceOperand x) {
  return sqrt(x);
}

/// @brief Detach the source tensor before normalizing it.
Tensor reduce_detach(ReduceContext*, ReduceOperand x) {
  return nograd(x);
}

/// @brief Reduce to the maximum, retaining the selected axes for broadcasting.
Tensor reduce_max(ReduceContext* axes, ReduceOperand x) {
  return max(x, *axes, true);
}

/// @brief Compute the stabilization shift with the gradient recorder disabled.
Tensor reduce_finite_max(ReduceContext* axes, ReduceOperand x) {
  NoGradGuard guard;
  const auto  maximum = reduce_max(axes, nograd(x));
  return where(is_finite(maximum), maximum, 0.0);
}

/// @brief Preserve the recorded elementwise exponential.
Tensor reduce_exp(ReduceContext*, ReduceOperand x) {
  return exp(x);
}

/// @brief Preserve the recorded elementwise logarithm.
Tensor reduce_log(ReduceContext*, ReduceOperand x) {
  return log(x);
}

/// @brief Preserve the recorded elementwise sum.
Tensor reduce_add(ReduceContext*, ReduceOperand x, ReduceOperand y) {
  return add(x, y);
}

/// @brief Preserve the recorded elementwise product.
Tensor reduce_mul(ReduceContext*, ReduceOperand x, ReduceOperand y) {
  return mul(x, y);
}

/// @brief Preserve the recorded elementwise quotient.
Tensor reduce_div(ReduceContext*, ReduceOperand x, ReduceOperand y) {
  return div(x, y);
}

/// @brief Remove the axes kept for broadcasting.
Tensor reduce_squeeze(ReduceContext* axes, ReduceOperand x) {
  return squeeze(x, *axes);
}

#include "reduce_impl.h"

/// @brief Normalize and sort reduction axes with the native layout helper.
Axes reduction_axes(const Tensor& x, const Axes& requested, const char* operation) {
  const auto rank = x.shape().size();
  Axes       axes(requested.empty() ? rank : requested.size());
  const auto status = datamunge_nn_reduce_axes_inline(
      rank, requested.data(), requested.size(), operation, axes.data());
  if (status != DATAMUNGE_OK)
    base::check(status);
  return axes;
}

/// @brief Resolve one axis through the shared C shape operation.
std::int64_t reduction_axis(const Tensor& x, std::int64_t axis, const char* operation) {
  std::size_t normalized = 0;
  const auto  status =
      datamunge_nn_shape_axis_inline(axis, x.shape().size(), operation, &normalized);
  if (status != DATAMUNGE_OK)
    base::check(status);
  return static_cast<std::int64_t>(normalized);
}

/// @brief Obtain a native count for the requested axes, optionally rejecting empty dimensions.
std::int64_t
reduction_elements(const Tensor& x, const Axes& axes, const char* operation = nullptr) {
  const auto&  shape  = x.shape();
  std::int64_t count  = 0;
  const auto   status = datamunge_nn_reduce_elements_inline(
      shape.data(), shape.size(), axes.data(), axes.size(), operation, &count);
  if (status != DATAMUNGE_OK)
    base::check(status);
  return count;
}

/// @brief Tensor workspace for a native composed reduction or recorded backward formula.
struct ReductionWorkspace {
  std::array<Tensor, DATAMUNGE_NN_REDUCE_SLOTS>
               slots; ///< Borrowed input handles and owned results.
  const Axes&  axes;  ///< Axes used by reduction primitives.
  const Shape& keep;  ///< Source rank with reduced axes set to one.
  const Shape& shape; ///< Original input shape for broadcasting.

  /// @brief Dispatch a single primitive to retain its existing device and autograd behavior.
  Tensor evaluate(const datamunge_nn_ReduceStep& op) const {
    const auto& a = slots[op.a];
    const auto& b = slots[op.b];
    switch (op.op) {
      case DATAMUNGE_NN_REDUCE_OP_SUM:
        return sum(a, axes, op.keepdims);
      case DATAMUNGE_NN_REDUCE_OP_PRODUCT:
        return prod(a, axes, op.keepdims);
      case DATAMUNGE_NN_REDUCE_OP_MUL:
        return mul(a, b);
      case DATAMUNGE_NN_REDUCE_OP_DIV:
        return div(a, b);
      case DATAMUNGE_NN_REDUCE_OP_DETACH:
        return nograd(a);
      case DATAMUNGE_NN_REDUCE_OP_EQUAL:
        return equal(a, b);
      case DATAMUNGE_NN_REDUCE_OP_EQUAL_SCALAR:
        return equal(a, op.number);
      case DATAMUNGE_NN_REDUCE_OP_CAST_LIKE:
        return cast(a, b.dtype());
      case DATAMUNGE_NN_REDUCE_OP_CAST_INT64:
        return cast(a, DType::Int64);
      case DATAMUNGE_NN_REDUCE_OP_WHERE_ELSE:
        return where(a, b, op.number);
      case DATAMUNGE_NN_REDUCE_OP_WHERE_THEN:
        return where(a, op.number, b);
      case DATAMUNGE_NN_REDUCE_OP_WHERE:
        return where(a, b, slots[op.c]);
      case DATAMUNGE_NN_REDUCE_OP_RESHAPE:
        return reshape(a, keep);
      case DATAMUNGE_NN_REDUCE_OP_BROADCAST:
        return broadcast_to(a, shape);
      default:
        throw std::logic_error("reduction: unexpected backward tensor primitive");
    }
  }
};

/// @brief Evaluate a native backward formula and transfer its resulting tensor.
Tensor formula(
    datamunge_nn_ReduceFormula kind,
    const Tensor&              a,
    const Axes&                axes,
    const Tensor&              b     = {},
    const Tensor&              c     = {},
    const Shape&               keep  = {},
    const Shape&               shape = {}) {
  ReductionWorkspace               workspace{{a, b, c}, axes, keep, shape};
  const datamunge_nn_ReduceBackend backend = {
      .user = &workspace,
      .apply =
          [](void* user, std::size_t dest, datamunge_nn_ReduceStep op) {
            return base::guard([&] {
              auto& w = *static_cast<ReductionWorkspace*>(user);
              if (op.no_grad) {
                NoGradGuard guard;
                w.slots[dest] = w.evaluate(op);
              } else {
                w.slots[dest] = w.evaluate(op);
              }
            });
          },
      .discard =
          [](void* user, std::size_t slot) {
            static_cast<ReductionWorkspace*>(user)->slots[slot] = Tensor{};
          }};
  std::size_t result;
  base::check(datamunge_nn_reduce_formula(kind, &backend, false, 0, &result));
  return std::move(workspace.slots[result]);
}

/// x viewed as a packed [outer, inner] block: kept axes first, reduced axes last.
struct Packed {
  Tensor       data;           ///< Storage in the selected row or column layout.
  std::int64_t outer{1};       ///< Number of independent groups.
  std::int64_t inner{1};       ///< Number of values per group.
  Shape        out_shape;      ///< Result shape honoring keepdims.
  Shape        keep_shape;     ///< Shape with the reduced axes retained.
  bool         columns{false}; ///< Storage uses [inner, outer] order with reduced axes first.
};

/// @brief Adapt tensor storage to the layout returned by the C reduction planner.
Packed pack_for_reduce(
    const Tensor&                 x,
    std::span<const std::int64_t> axes,
    bool                          keepdims,
    bool                          allow_columns = false) {
  const auto& shape = x.shape();
  Shape       perm_shape(shape.size()), perm_strides(shape.size());
  Packed      p;
  p.keep_shape.resize(shape.size());
  datamunge_nn_ReducePlan plan{};
  const auto              status = datamunge_nn_reduce_plan(
      shape.data(),
      x.strides().data(),
      shape.size(),
      axes.data(),
      axes.size(),
      perm_shape.data(),
      perm_strides.data(),
      p.keep_shape.data(),
      &plan);
  if (status != DATAMUNGE_OK)
    base::check(status);
  p.outer = plan.rows;
  p.inner = plan.width;
  if (keepdims)
    p.out_shape = p.keep_shape;
  else
    p.out_shape.assign(perm_shape.begin(), perm_shape.begin() + plan.kept);
  NoGradGuard guard;
  if (plan.trailing && x.is_contiguous()) {
    // Packed suffixes already have the required layout.
    p.data = x;
    return p;
  }
  if (allow_columns && plan.leading && p.outer > 1 && x.is_contiguous()) {
    p.data    = x;
    p.columns = true;
    return p;
  }
  p.data =
      detail::make_view(x, std::move(perm_shape), std::move(perm_strides), x.offset()).contiguous();
  return p;
}

/// Borrow a packed CPU tensor at the logical offset, including packed slices.
const std::uint8_t* host_values(const Tensor& tensor) {
  const auto* storage = tensor.impl()->storage->bytes.host_data();
  return tensor.offset()
             ? storage + static_cast<std::size_t>(tensor.offset()) * dtype_size(tensor.dtype())
             : storage;
}

/// Allocate one output and dispatch the native row or column reduction.
Tensor reduce_rows(const Packed& p, DType dtype, datamunge_nn_ReduceOp operation) {
  Tensor     out    = empty(p.out_shape, dtype);
  const auto status = datamunge_nn_reduce_packed(
      host_values(p.data),
      out.impl()->storage->bytes.host_data(),
      static_cast<int>(p.data.dtype()),
      p.outer,
      p.inner,
      p.columns,
      operation);
  if (status != DATAMUNGE_OK)
    base::check(status);
  return out;
}

/// Broadcasts a reduced gradient back to the input shape.
Tensor expand_reduced(const Tensor& g, const Shape& keep_shape, const Shape& input_shape) {
  return broadcast_to(reshape(g, keep_shape), input_shape);
}

/// Compute the ordinary softmax VJP without creating intermediate tensor graph nodes.
Tensor softmax_vjp_rows(const Tensor& seed, const Tensor& probabilities) {
  const auto width = probabilities.shape().back(), rows = probabilities.numel() / width;
  Tensor     result = empty(probabilities.shape(), probabilities.dtype());
  const auto status = datamunge_nn_softmax_vjp_packed(
      host_values(seed),
      host_values(probabilities),
      result.impl()->storage->bytes.host_data(),
      static_cast<int>(probabilities.dtype()),
      rows,
      width);
  if (status != DATAMUNGE_OK)
    base::check(status);
  return result;
}

/// Normalize packed rows; the calling wrapper handles shape and autograd records.
Tensor normalized_rows(const Tensor& x, bool logarithmic) {
  const auto width = x.shape().back(), rows = x.numel() / width;
  Tensor     out    = empty(x.shape(), x.dtype());
  const auto status = datamunge_nn_softmax_packed(
      host_values(x),
      out.impl()->storage->bytes.host_data(),
      static_cast<int>(x.dtype()),
      rows,
      width,
      logarithmic);
  if (status != DATAMUNGE_OK)
    base::check(status);
  return out;
}

Tensor sum_normalized(const Tensor& x, std::span<const std::int64_t> axes, bool keepdims) {
  const DType dt   = x.dtype() == DType::Bool ? DType::Int64 : x.dtype();
  Tensor      xc   = as_dtype(x, dt);
  Packed      p    = pack_for_reduce(xc, axes, keepdims, true);
  Tensor      out  = reduce_rows(p, dt, DATAMUNGE_NN_SUM);
  const Shape keep = p.keep_shape, in_shape = x.shape();
  record("Sum", {xc}, {out}, [keep, in_shape](const Grads& g, const Grads&) {
    return Grads{expand_reduced(g[0], keep, in_shape)};
  });
  return out;
}

} // namespace

/// @brief Sum tensor elements along the requested axes.
Tensor sum(const Tensor& x, const Axes& axes, bool keepdims) {
  if (axes.size() == 1) {
    const auto axis = reduction_axis(x, axes.front(), "sum");
    return sum_normalized(x, std::span(&axis, 1), keepdims);
  }
  return sum_normalized(x, reduction_axes(x, axes, "sum"), keepdims);
}

namespace detail {

/// @brief Average over nonempty, already validated and sorted reduction axes.
Tensor mean_normalized(const Tensor& x, const Axes& axes, bool keepdims) {
  return reduce_mean(&axes, x, keepdims, reduction_elements(x, axes));
}

}  // namespace detail

/// @brief Average tensor elements along the requested axes.
Tensor mean(const Tensor& x, const Axes& axes_in, bool keepdims) {
  return detail::mean_normalized(x, reduction_axes(x, axes_in, "mean"), keepdims);
}

namespace {

/// @brief Adapt a native value reduction and record the corresponding extremum gradient.
template<bool IsMax>
Tensor extremum(const Tensor& x, const Axes& axes_in, bool keepdims, const char* name) {
  const auto axes = reduction_axes(x, axes_in, name);
  (void)reduction_elements(x, axes, name);
  Packed      p   = pack_for_reduce(x, axes, keepdims, true);
  Tensor      out = reduce_rows(p, x.dtype(), IsMax ? DATAMUNGE_NN_MAXIMUM : DATAMUNGE_NN_MINIMUM);
  SavedTensor sx(x);
  const Shape keep = p.keep_shape;
  record(
      name,
      {x},
      {out},
      [sx, keep, axes](const Grads& g, const Grads& o) {
        const auto& in = sx.get();
        return Grads{
            formula(DATAMUNGE_NN_REDUCE_EXTREMUM_VJP, in, axes, o[0], g[0], keep, in.shape())};
      },
      true);
  return out;
}

} // namespace

Tensor max(const Tensor& x, const Axes& axes, bool keepdims) {
  return extremum<true>(x, axes, keepdims, "Max");
}
/// @brief Reduce to the minimum over the requested axes.
Tensor min(const Tensor& x, const Axes& axes, bool keepdims) {
  return extremum<false>(x, axes, keepdims, "Min");
}

/// @brief Multiply elements over the requested axes.
Tensor prod(const Tensor& x, const Axes& axes_in, bool keepdims) {
  const auto  axes = reduction_axes(x, axes_in, "prod");
  const DType dt   = x.dtype() == DType::Bool ? DType::Int64 : x.dtype();
  Tensor      xc   = as_dtype(x, dt);
  Packed      p    = pack_for_reduce(xc, axes, keepdims, true);
  Tensor      out  = reduce_rows(p, dt, DATAMUNGE_NN_PRODUCT);
  SavedTensor sx(xc);
  const Shape keep = p.keep_shape;
  record(
      "Prod",
      {xc},
      {out},
      [sx, keep, axes](const Grads& g, const Grads& o) {
        const auto& in = sx.get();
        return Grads{
            formula(DATAMUNGE_NN_REDUCE_PRODUCT_VJP, in, axes, o[0], g[0], keep, in.shape())};
      },
      true);
  return out;
}

Tensor variance(const Tensor& x, const Axes& axes, bool keepdims) {
  return reduce_variance(&axes, x, keepdims, false);
}

/// @brief Compute the population standard deviation.
Tensor std_dev(const Tensor& x, const Axes& axes, bool keepdims) {
  return reduce_variance(&axes, x, keepdims, true);
}

Tensor logsumexp(const Tensor& x, const Axes& axes, bool keepdims) {
  const auto normalized = reduction_axes(x, axes, "logsumexp");
  return reduce_logsumexp(&normalized, x, keepdims);
}

namespace {

/// @brief Return the first index with the selected extremal value.
template<bool IsMax>
Tensor arg_extremum(const Tensor& x, std::int64_t axis_in, bool keepdims, const char* name) {
  const std::int64_t axis = reduction_axis(x, axis_in, name);
  const Axes         axes{axis};
  (void)reduction_elements(x, axes, name);
  NoGradGuard guard;
  Packed      p      = pack_for_reduce(x, axes, keepdims);
  Tensor      out    = empty(p.out_shape, DType::Int64);
  const auto  status = datamunge_nn_arg_reduce_packed(
      host_values(p.data),
      out.data_ptr<std::int64_t>(),
      static_cast<int>(x.dtype()),
      p.outer,
      p.inner,
      IsMax);
  if (status != DATAMUNGE_OK)
    base::check(status);
  return out;
}

/// @brief Adapt a native logical reduction without recording a gradient.
template<bool IsAll>
Tensor bool_reduce(const Tensor& x, const Axes& axes_in, bool keepdims) {
  const auto   axes = reduction_axes(x, axes_in, IsAll ? "all" : "any");
  NoGradGuard  guard;
  const Packed p = pack_for_reduce(x, axes, keepdims, true);
  return reduce_rows(p, DType::Bool, IsAll ? DATAMUNGE_NN_ALL : DATAMUNGE_NN_ANY);
}

} // namespace

Tensor argmax(const Tensor& x, std::int64_t axis, bool keepdims) {
  return arg_extremum<true>(x, axis, keepdims, "argmax");
}
/// @brief Return the first index of the minimum on the requested axis.
Tensor argmin(const Tensor& x, std::int64_t axis, bool keepdims) {
  return arg_extremum<false>(x, axis, keepdims, "argmin");
}
Tensor any(const Tensor& x, const Axes& axes, bool keepdims) {
  return bool_reduce<false>(x, axes, keepdims);
}
/// @brief Test whether every value in each group is nonzero.
Tensor all(const Tensor& x, const Axes& axes, bool keepdims) {
  return bool_reduce<true>(x, axes, keepdims);
}

Tensor count_nonzero(const Tensor& x, const Axes& axes, bool keepdims) {
  const auto   normalized = reduction_axes(x, axes, "sum");
  NoGradGuard  guard;
  const Packed p = pack_for_reduce(x, normalized, keepdims, true);
  return reduce_rows(p, DType::Int64, DATAMUNGE_NN_COUNT_NONZERO);
}

/// @brief Normalize exponentials and record their differentiable backward rule.
Tensor softmax(const Tensor& x, std::int64_t axis_in) {
  const std::int64_t axis = reduction_axis(x, axis_in, "softmax");
  Tensor             xf   = as_dtype(x, to_floating(x.dtype()));
  Tensor             out;
  {
    NoGradGuard guard;
    if (axis == xf.dim() - 1 && xf.is_contiguous() && xf.shape().back() > 0) {
      out = normalized_rows(xf, false);
    } else {
      const Axes axes{axis};
      out = reduce_normalize(&axes, xf, false);
    }
  }
  record(
      "Softmax",
      {xf},
      {out},
      [axis](const Grads& g, const Grads& o) {
        const Tensor& s = o[0];
        if (!is_grad_enabled() && axis == s.dim() - 1 && s.shape().back() > 0 &&
            s.is_contiguous() && g[0].is_contiguous() && g[0].dtype() == s.dtype())
          return Grads{softmax_vjp_rows(g[0], s)};
        const Axes axes{axis};
        return Grads{reduce_normalization_vjp(&axes, g[0], s, false)};
      },
      true);
  return out;
}

/// @brief Compute log probabilities and record their differentiable backward rule.
Tensor log_softmax(const Tensor& x, std::int64_t axis_in) {
  const std::int64_t axis = reduction_axis(x, axis_in, "log_softmax");
  Tensor             xf   = as_dtype(x, to_floating(x.dtype()));
  Tensor             out;
  {
    NoGradGuard guard;
    if (axis == xf.dim() - 1 && xf.is_contiguous() && xf.shape().back() > 0) {
      out = normalized_rows(xf, true);
    } else {
      const Axes axes{axis};
      out = reduce_normalize(&axes, xf, true);
    }
  }
  record(
      "LogSoftmax",
      {xf},
      {out},
      [axis](const Grads& g, const Grads& o) {
        const Axes axes{axis};
        return Grads{reduce_normalization_vjp(&axes, g[0], o[0], true)};
      },
      true);
  return out;
}

Tensor cumsum(const Tensor& x, std::int64_t axis_in, bool exclusive, bool reverse) {
  const std::int64_t axis = reduction_axis(x, axis_in, "cumsum");
  const DType        dt   = x.dtype() == DType::Bool ? DType::Int64 : x.dtype();
  Tensor             xc   = as_dtype(x, dt);
  Tensor             out;
  {
    NoGradGuard guard;
    const bool  packed_input = xc.is_contiguous();
    const bool  columns      = axis == 0 && x.dim() > 1 && packed_input;
    Axes        inverse;
    Tensor      packed = xc;
    if (!columns && (axis != x.dim() - 1 || !packed_input)) {
      Axes perm(x.shape().size());
      inverse.resize(perm.size());
      base::check(datamunge_nn_reduce_axis_last(
          perm.size(), std::size_t(axis), perm.data(), inverse.data()));
      packed = transpose(nograd(xc), perm).contiguous();
    }
    const auto width  = x.shape()[static_cast<std::size_t>(axis)];
    const auto rows   = width ? packed.numel() / width : 0;
    out               = empty(packed.shape(), dt);
    const auto status = datamunge_nn_cumsum_packed(
        host_values(packed),
        out.impl()->storage->bytes.host_data(),
        static_cast<int>(dt),
        rows,
        width,
        columns,
        exclusive,
        reverse);
    if (status != DATAMUNGE_OK)
      base::check(status);
    if (!inverse.empty())
      out = transpose(out, inverse).contiguous();
  }
  record("Cumsum", {xc}, {out}, [axis, exclusive, reverse](const Grads& g, const Grads&) {
    return Grads{cumsum(g[0], axis, exclusive, !reverse)};
  });
  return out;
}

Tensor norm(const Tensor& x, const Axes& axes, bool keepdims) {
  return reduce_norm(&axes, x, keepdims);
}

} // namespace datamunge::nn
