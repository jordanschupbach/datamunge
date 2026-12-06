/// @file pooling_variants.cpp
/// @brief Tensor adapters for native composed, adaptive and blur pooling.

#include "datamunge/nn/pooling_variants.hpp"

#include <array>
#include <datamunge/base/bridge.hpp>
#include <stdexcept>
#include <utility>
#include <vector>

#include "datamunge/nn/autograd.hpp"
#include "datamunge/nn/ops.hpp"
#include "pooling_variants_impl.h"

namespace datamunge::nn {

/// @brief Borrowed Tensor operations and graph workspace.
namespace {

/// @brief Signed Tensor shape and slice extent.
using I64 = std::int64_t;

/// @brief Borrow dimensions for a synchronous native planning call.
datamunge_nn_ShapeSpan native_shape(const Tensor& x) {
  const Shape& dims = x.shape();
  return {dims.data(), dims.size()};
}

/// @brief Convert the native plan to Tensor spatial padding pairs.
std::vector<std::pair<I64, I64>> tensor_padding(const datamunge_nn_PoolWindowPlan& plan) {
  return {{0, 0}, {plan.top, plan.bottom}, {plan.left, plan.right}, {0, 0}};
}

/// @brief Store padded input and its mask while collecting strided Tensor views.
struct LogTaps {
  const Tensor&        input;    ///< Padded values.
  const Tensor&        validity; ///< Padded indicator of real input positions.
  const Shape&         step;     ///< Slice strides, including the untouched axes.
  std::vector<Tensor>  values;   ///< Window taps in native order.
  std::vector<Tensor>& masks;    ///< Matching indicator taps.

  /// @brief Add the two views selected by a native tap visit.
  static datamunge_status append(void* user, I64 h0, I64 h1, I64 w0, I64 w1) {
    return base::guard([&] {
      auto&       ctx = *static_cast<LogTaps*>(user);
      const Shape begin{0, h0, w0, 0};
      ctx.values.push_back(strided_slice(
          ctx.input, begin, {ctx.input.size(0), h1, w1, ctx.input.size(3)}, ctx.step));
      ctx.masks.push_back(strided_slice(ctx.validity, begin, {1, h1, w1, 1}, ctx.step));
    });
  }
};

/// @brief Supply recorded Tensor values for the operations selected by C.
struct PoolWorkspace {
  std::array<Tensor, POOL_SLOTS> slots{};                  ///< Inputs, temporaries and result.
  I64                            window  = 1;              ///< Spatial window length.
  I64                            stride  = 1;              ///< Spatial stride.
  Padding                        padding = Padding::Valid; ///< Regular average-pool padding.
  datamunge_nn_PoolWindowPlan    plan{}; ///< Validated log-sum-exp output geometry.
  std::vector<Tensor> masks{};           ///< Log-sum-exp validity views until their stack is built.

  /// @brief Collect native window taps as views and stack the prepared values.
  Tensor log_taps(const Tensor& input, double padding_value) {
    const auto   pads = tensor_padding(plan);
    const Tensor padded = pad(input, pads, PadMode::Constant, padding_value);
    const Tensor valid = pad(ones({1, input.size(1), input.size(2), 1}, input.dtype()), pads);
    const Shape  step{1, stride, stride, 1};
    LogTaps      taps{padded, valid, step, {}, masks};
    base::check(datamunge_nn_pooling_log_taps(&plan, window, stride, LogTaps::append, &taps));
    return stack(taps.values, 4);
  }

  /// @brief Evaluate one recorded Tensor operation.
  Tensor evaluate(PoolPrimitive op, const Tensor& a, const Tensor& b, double scalar) {
    switch (op) {
      case POOL_ABS:
        return abs(a);
      case POOL_POSITIVE:
        return greater(a, 0.0);
      case POOL_SAFE_ZERO:
        return where(a, b, 0.0);
      case POOL_SAFE_ONE:
        return where(a, b, 1.0);
      case POOL_POW_SCALAR:
        return pow(a, scalar);
      case POOL_POW:
        return pow(a, b);
      case POOL_AVERAGE:
        return avg_pool2d(a, window, stride, padding);
      case POOL_SCALAR_VIEW:
        return reshape(a, {});
      case POOL_RECIPROCAL:
        return 1.0 / a;
      case POOL_CLAMP:
        return maximum(a, full_like(a, scalar));
      case POOL_MEAN_HW:
        return mean(a, {1, 2});
      case POOL_LOG_TAPS:
        return log_taps(a, scalar);
      case POOL_LOG_STACK: {
        Tensor stacked = stack(masks, 4);
        masks.clear();
        return stacked;
      }
      case POOL_LOG_MAX:
        return stop_gradient(max(a, {4}, true));
      case POOL_LOG_SUM:
        return sum(a, {4});
      case POOL_LOG_SHAPE:
        return reshape(a, {a.size(0), plan.out_height, plan.out_width, a.size(3)});
      case POOL_ADD:
        return add(a, b);
      case POOL_SUB:
        return sub(a, b);
      case POOL_DIV:
        return div(a, b);
      case POOL_SCALE:
        return mul(a, scalar);
      case POOL_DIV_SCALAR:
        return div(a, scalar);
      case POOL_EXP:
        return exp(a);
      case POOL_LOG:
        return log(a);
    }
    throw std::logic_error("pooling: unexpected Tensor primitive");
  }

  /// @brief Record a primitive and translate exceptions at the C boundary.
  static datamunge_status apply(
      void*         user,
      std::size_t   dest,
      PoolPrimitive op,
      std::size_t   a,
      std::size_t   b,
      double        scalar) {
    return base::guard([&] {
      auto& work       = *static_cast<PoolWorkspace*>(user);
      work.slots[dest] = work.evaluate(op, work.slots[a], work.slots[b], scalar);
    });
  }
};

/// @brief Tensor windows and output assembly for a native adaptive visit.
struct AdaptivePool {
  const Tensor&       input;      ///< Original NHWC Tensor.
  I64                 out_height; ///< Rows to concatenate.
  I64                 out_width;  ///< Cells per output row.
  bool                maximum;    ///< Select max instead of mean at each cell.
  std::vector<Tensor> rows;       ///< Completed Tensor rows.
  std::vector<Tensor> cells;      ///< Current row's window reductions.

  /// @brief Reduce a native window, finalizing each output row at its last cell.
  static datamunge_status append(void* user, I64 h0, I64 h1, I64 w0, I64 w1, bool last_column) {
    return base::guard([&] {
      auto& ctx = *static_cast<AdaptivePool*>(user);
      if (ctx.cells.capacity() == 0) {
        ctx.cells.reserve(static_cast<std::size_t>(ctx.out_width));
        ctx.rows.reserve(static_cast<std::size_t>(ctx.out_height));
      }
      const Tensor win = slice(
          ctx.input, {0, h0, w0, 0}, {ctx.input.size(0), h1 - h0, w1 - w0, ctx.input.size(3)});
      ctx.cells.push_back(ctx.maximum ? max(win, {1, 2}, true) : mean(win, {1, 2}, true));
      if (last_column) {
        ctx.rows.push_back(concat(ctx.cells, 2));
        ctx.cells.clear();
      }
    });
  }
};

/// @brief Visit native adaptive windows and assemble the pooled output.
Tensor adaptive_pool(const Tensor& input, I64 out_height, I64 out_width, bool maximum) {
  AdaptivePool work{input, out_height, out_width, maximum, {}, {}};
  base::check(datamunge_nn_adaptive_pool_visit(
      native_shape(input), out_height, out_width, maximum, AdaptivePool::append, &work));
  return concat(work.rows, 1);
}

} // namespace

Tensor power_mean_pool2d(const Tensor& x, double p, I64 window, I64 stride, Padding padding) {
  base::check(datamunge_nn_pooling_positive(p, "p", "power_mean_pool2d"));
  PoolWorkspace work{.slots = {x}, .window = window, .stride = stride, .padding = padding};
  base::check(datamunge_nn_pooling_power_formula(PoolWorkspace::apply, &work, p));
  return std::move(work.slots[POOL_RESULT]);
}

Tensor gem_pool2d(const Tensor& x, const Tensor& p, double eps) {
  base::check(datamunge_nn_pooling_nhwc(x.shape().size(), "gem_pool2d"));
  base::check(datamunge_nn_pooling_gem_scalar(p.numel()));
  PoolWorkspace work{.slots = {x, p}};
  base::check(datamunge_nn_pooling_gem_formula(PoolWorkspace::apply, &work, true, 0, eps));
  return std::move(work.slots[POOL_RESULT]);
}

Tensor gem_pool2d(const Tensor& x, double p, double eps) {
  base::check(datamunge_nn_pooling_positive(p, "p", "gem_pool2d"));
  base::check(datamunge_nn_pooling_nhwc(x.shape().size(), "gem_pool2d"));
  PoolWorkspace work{.slots = {x}};
  base::check(datamunge_nn_pooling_gem_formula(PoolWorkspace::apply, &work, false, p, eps));
  return std::move(work.slots[POOL_RESULT]);
}

Tensor logsumexp_pool2d(const Tensor& x, double beta, I64 window, I64 stride, Padding padding) {
  base::check(datamunge_nn_pooling_positive(beta, "beta", "logsumexp_pool2d"));
  static_assert(static_cast<int>(Padding::Same) == DATAMUNGE_NN_CONV_SAME);
  static_assert(static_cast<int>(Padding::Valid) == DATAMUNGE_NN_CONV_VALID);
  static_assert(static_cast<int>(Padding::Explicit) == DATAMUNGE_NN_CONV_EXPLICIT);
  PoolWorkspace work{.slots = {x}, .window = window, .stride = stride, .padding = padding};
  base::check(datamunge_nn_logsumexp_pool_plan(
      native_shape(x), window, stride, static_cast<datamunge_nn_ConvPadding>(padding), &work.plan));
  base::check(datamunge_nn_pooling_log_formula(PoolWorkspace::apply, &work, beta));
  return std::move(work.slots[POOL_RESULT]);
}

Tensor adaptive_avg_pool2d(const Tensor& x, I64 out_height, I64 out_width) {
  return adaptive_pool(x, out_height, out_width, false);
}

Tensor adaptive_max_pool2d(const Tensor& x, I64 out_height, I64 out_width) {
  return adaptive_pool(x, out_height, out_width, true);
}

Tensor blur_pool2d(const Tensor& x, I64 stride, I64 filter_size) {
  datamunge_nn_PoolWindowPlan plan{};
  bool                        reflect;
  base::check(datamunge_nn_blur_pool_plan(native_shape(x), stride, filter_size, &plan, &reflect));
  const I64 channels     = x.size(3);
  Tensor    coefficients = empty({filter_size, filter_size, channels, 1}, DType::Float64);
  base::check(
      datamunge_nn_blur_pool_weights(filter_size, channels, coefficients.data_ptr<double>()));
  const Tensor filter = cast(coefficients, x.dtype());
  const Tensor padded =
      pad(x, tensor_padding(plan), reflect ? PadMode::Reflect : PadMode::Symmetric);
  return depthwise_conv2d(padded, filter, conv_options(stride, Padding::Valid));
}

} // namespace datamunge::nn
