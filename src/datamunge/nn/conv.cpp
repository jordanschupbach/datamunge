// Convolution (im2col / vol2col + GEMM), pooling and batch normalization,
// in 2-D (NHWC) and 3-D (NDHWC).
//
// conv{2,3}d, conv{2,3}d_backprop_input and conv{2,3}d_backprop_filter are three
// primitives whose backward passes are written in terms of each other, so
// gradients of any order flow through convolutions.

#include "datamunge/nn/conv.hpp"

#include <datamunge/base/bridge.hpp>
#include <datamunge/nn/conv.h>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <new>
#include <type_traits>
#include <utility>
#include <vector>

#include "datamunge/nn/ops.hpp"
#include "conv_impl.h"
#include "detail.hpp"
#include "device_ops.hpp"
#include "gemm.hpp"

namespace datamunge::nn {

using detail::as_dtype;
using detail::dispatch_float;
using detail::nograd;

namespace {

using I64   = std::int64_t;
using Grads = std::vector<Tensor>;

/// @brief Attach C++ shape construction to the native geometry.
template<bool Volume>
struct ConvGeometry : datamunge_nn_ConvGeometry {
  /// @brief Materialize the channels-last output shape.
  [[nodiscard]] Shape out_shape() const {
    if constexpr (Volume)
      return {n, od, oh, ow, o};
    else
      return {n, oh, ow, o};
  }
};

/// @brief Native geometry for 2-D kernels.
using Geometry = ConvGeometry<false>;
/// @brief Native geometry for 3-D kernels.
using Geometry3 = ConvGeometry<true>;

/// @brief Map the C++ enum, whose numeric values match the C padding mode.
constexpr datamunge_nn_ConvPadding native_padding(Padding padding) {
  static_assert(static_cast<int>(Padding::Same) == DATAMUNGE_NN_CONV_SAME);
  static_assert(static_cast<int>(Padding::Valid) == DATAMUNGE_NN_CONV_VALID);
  static_assert(static_cast<int>(Padding::Explicit) == DATAMUNGE_NN_CONV_EXPLICIT);
  return static_cast<datamunge_nn_ConvPadding>(padding);
}

/// @brief Borrow the original arrays for a native geometry call.
template<class Options>
datamunge_nn_ConvOptions native_options(const Options& options) {
  return {options.strides.data(), options.dilations.data(), options.explicit_paddings.data(),
          options.groups, native_padding(options.padding)};
}

/// @brief Plan convolution using the original tensor and filter layouts.
template<class Options>
auto conv_geometry(const Shape& input, const Shape& filter, const Options& options, const char* operation) {
  ConvGeometry<std::is_same_v<Options, Conv3DOptions>> result{};
  const auto status = datamunge_nn_conv_geometry_inline(
      {input.data(), input.size()}, {filter.data(), filter.size()}, options.strides.size(),
      native_options(options), operation, &result);
  if (status != DATAMUNGE_OK)
    base::check(status);
  return result;
}

/// @brief Infer the output dimensions for the conventional transposed operation.
template<class Options>
Shape transposed_shape(const Shape& input, const Shape& filter, const Options& options) {
  Shape result(options.strides.size() + 2);
  const auto status = datamunge_nn_conv_transposed_shape(
      {input.data(), input.size()}, {filter.data(), filter.size()}, options.strides.size(),
      native_options(options), result.data());
  if (status != DATAMUNGE_OK)
    base::check(status);
  return result;
}

/// @brief Forward a pooling window and its strides to the shared planner.
template<std::size_t Axes>
auto pool_plan(const Shape& input, const std::array<I64, Axes>& window,
               const std::array<I64, Axes>& strides, Padding padding, const char* operation) {
  ConvGeometry<Axes == 3> result{};
  const auto status = datamunge_nn_pool_geometry_inline(
      {input.data(), input.size()}, window.data(), strides.data(), Axes,
      native_padding(padding), operation, &result);
  if (status != DATAMUNGE_OK)
    base::check(status);
  return result;
}

DType float_type(const Tensor& a, const Tensor& b) {
  const DType dt = promote_types(a.dtype(), b.dtype());
  return is_floating(dt) ? dt : DType::Float32;
}

/// @brief Detect the grouped case with one input channel per group.
bool is_depthwise(const Geometry& g) { return g.groups > 1 && g.cg == 1; }

/// @brief Borrow a reusable uninitialized workspace on the current worker.
template<typename T>
datamunge_status conv_borrow(
    datamunge_nn_ConvSlot slot, std::size_t bytes, void** out, void*) noexcept {
  struct Buffer {
    std::unique_ptr<unsigned char[]> data;
    std::size_t capacity = 0;
  };
  static thread_local std::array<Buffer, CONV_SLOT_COUNT> buffers;
  auto& buffer = buffers[slot];
  if (bytes > buffer.capacity) {
    auto* data = new (std::nothrow) unsigned char[bytes];
    if (!data)
      return datamunge_error(DATAMUNGE_NO_MEMORY, "convolution: cached CPU workspace");
    buffer.data.reset(data);
    buffer.capacity = bytes;
  }
  *out = buffer.data.get();
  return DATAMUNGE_OK;
}

/// @brief Give the native scheduler the existing Tensor workspace policy.
template<typename T>
void run_conv(const datamunge_nn_ConvCall& call) {
  const datamunge_nn_ConvResources resources{conv_borrow<T>, nullptr, detail::gemm_workspace()};
  const auto status = datamunge_nn_conv_cpu_work(&call, &resources);
  if (status != DATAMUNGE_OK)
    base::check(status);
}

/// @brief Set defaults shared by regular and fused Tensor entry points.
template<typename T, typename G>
datamunge_nn_ConvCall conv_call(const G& g, datamunge_nn_ConvMode mode) {
  datamunge_nn_ConvCall call{};
  call.plan = &g;
  call.mode = mode;
  call.axes = std::is_same_v<G, Geometry> ? 2 : 3;
  call.dtype = std::is_same_v<T, float> ? DATAMUNGE_NN_FLOAT32 : DATAMUNGE_NN_FLOAT64;
  return call;
}

/// @brief Run CPU convolution on already-cast and packed Tensor buffers.
template<typename T, typename G>
void conv_forward(const G& g, const T* x, const T* f, T* y) {
  auto call = conv_call<T>(g, CONV_FORWARD);
  call.input = x;
  call.filter = f;
  call.output = y;
  run_conv<T>(call);
}

/// @brief Run the native input adjoint.
template<typename T, typename G>
void conv_backward_input(const G& g, const T* f, const T* dy, T* dx) {
  auto call = conv_call<T>(g, CONV_INPUT);
  call.filter = f;
  call.gradient = dy;
  call.input_gradient = dx;
  run_conv<T>(call);
}

/// @brief Run the native filter adjoint.
template<typename T, typename G>
void conv_backward_filter(const G& g, const T* x, const T* dy, T* df) {
  auto call = conv_call<T>(g, CONV_FILTER);
  call.input = x;
  call.gradient = dy;
  call.filter_gradient = df;
  run_conv<T>(call);
}

/// @brief Run fused forward and write the Tensor's channel band directly.
template<typename T>
void conv_bias_relu_forward(const Geometry& g, const T* x, const T* f, const T* b, T* y, I64 pitch) {
  auto call = conv_call<T>(g, CONV_FUSED_FORWARD);
  call.input = x;
  call.filter = f;
  call.bias = b;
  call.output = y;
  call.output_pitch = pitch;
  run_conv<T>(call);
}

/// @brief Run the requested fused adjoints against the saved activation band.
template<typename T>
void conv_bias_relu_backward(
    const Geometry& g, const T* x, const T* y, I64 y_pitch, const T* grad, I64 grad_pitch,
    const T* f, T* dx, bool accumulate, T* df, T* db) {
  auto call = conv_call<T>(g, CONV_FUSED_BACKWARD);
  call.input = x;
  call.filter = f;
  call.activation = y;
  call.output_pitch = y_pitch;
  call.gradient = grad;
  call.gradient_pitch = grad_pitch;
  call.input_gradient = dx;
  call.accumulate_input = accumulate;
  call.filter_gradient = df;
  call.bias_gradient = db;
  run_conv<T>(call);
}

/// @brief Check that the gradient matches the planned spatial and channel extents.
template <typename G>
void check_grad_shape(const G& g, const Tensor& grad, const char* what) {
  const auto& shape = grad.shape();
  const auto status = datamunge_nn_conv_check_gradient(
      &g, std::is_same_v<G, Geometry> ? 2 : 3, {shape.data(), shape.size()}, what);
  if (status != DATAMUNGE_OK)
    base::check(status);
}

}  // namespace

Conv2DOptions conv_options(std::int64_t stride, Padding padding, std::int64_t dilation) {
  Conv2DOptions o;
  o.strides   = {stride, stride};
  o.dilations = {dilation, dilation};
  o.padding   = padding;
  return o;
}

std::int64_t conv_output_size(std::int64_t in, std::int64_t kernel, std::int64_t stride, std::int64_t dilation,
                              Padding padding, std::int64_t pad_before, std::int64_t pad_after) {
  datamunge_nn_ConvAxis axis{};
  const auto status = datamunge_nn_conv_axis_inline(
      in, kernel, stride, dilation, native_padding(padding), pad_before, pad_after, false, &axis);
  if (status != DATAMUNGE_OK)
    base::check(status);
  return axis.out;
}

// ---- convolution primitives ---------------------------------------------------------------

namespace {

// conv{2,3}d, their input gradients and their filter gradients share one
// implementation, picked by the options type.
struct ConvNames {
  const char *forward, *forward_op, *input, *input_op, *filter, *filter_op;
};
const ConvNames kNames2{"conv2d", "Conv2D", "conv2d_backprop_input", "Conv2DBackpropInput", "conv2d_backprop_filter",
                        "Conv2DBackpropFilter"};
const ConvNames kNames3{"conv3d", "Conv3D", "conv3d_backprop_input", "Conv3DBackpropInputV2", "conv3d_backprop_filter",
                        "Conv3DBackpropFilterV2"};
const ConvNames& names_for(const Conv2DOptions&) { return kNames2; }
const ConvNames& names_for(const Conv3DOptions&) { return kNames3; }
Tensor any_conv(const Tensor& x, const Tensor& f, const Conv2DOptions& o) { return conv2d(x, f, o); }
Tensor any_conv(const Tensor& x, const Tensor& f, const Conv3DOptions& o) { return conv3d(x, f, o); }
Tensor any_backprop_input(const Shape& s, const Tensor& f, const Tensor& g, const Conv2DOptions& o) {
  return conv2d_backprop_input(s, f, g, o);
}
Tensor any_backprop_input(const Shape& s, const Tensor& f, const Tensor& g, const Conv3DOptions& o) {
  return conv3d_backprop_input(s, f, g, o);
}
Tensor any_backprop_filter(const Tensor& x, const Shape& s, const Tensor& g, const Conv2DOptions& o) {
  return conv2d_backprop_filter(x, s, g, o);
}
Tensor any_backprop_filter(const Tensor& x, const Shape& s, const Tensor& g, const Conv3DOptions& o) {
  return conv3d_backprop_filter(x, s, g, o);
}

template <typename Opt>
Tensor conv_impl(const Tensor& x, const Tensor& filter, const Opt& options) {
  const ConvNames& nm = names_for(options);
  const DType      dt = float_type(x, filter);
  const Tensor     xc = as_dtype(x, dt), fc = as_dtype(filter, dt);
  const auto       g  = conv_geometry(xc.shape(), fc.shape(), options, nm.forward);
  Tensor           out = empty(g.out_shape(), dt);
  {
    NoGradGuard  guard;
    const Tensor xk = nograd(xc).contiguous(), fk = nograd(fc).contiguous();
    dispatch_float(dt, nm.forward, [&](auto tag) {
      using T = typename decltype(tag)::type;
      conv_forward<T>(g, xk.data_ptr<T>(), fk.data_ptr<T>(), out.data_ptr<T>());
    });
  }
  const SavedTensor sx(xc), sf(fc);
  const bool        need_x = xc.requires_grad(), need_f = fc.requires_grad();
  record(nm.forward_op, {xc, fc}, {out}, [sx, sf, options, need_x, need_f](const Grads& gr, const Grads&) {
    const Tensor& X = sx.get();
    const Tensor& F = sf.get();
    return Grads{need_x ? any_backprop_input(X.shape(), F, gr[0], options) : Tensor(),
                 need_f ? any_backprop_filter(X, F.shape(), gr[0], options) : Tensor()};
  });
  return out;
}

template <typename Opt>
Tensor backprop_input_impl(const Shape& input_shape, const Tensor& filter, const Tensor& grad, const Opt& options) {
  const ConvNames& nm = names_for(options);
  const DType      dt = float_type(filter, grad);
  const Tensor     fc = as_dtype(filter, dt), gc = as_dtype(grad, dt);
  const auto       g  = conv_geometry(input_shape, fc.shape(), options, nm.input);
  check_grad_shape(g, gc, nm.input);
  Tensor out = empty(input_shape, dt);
  {
    NoGradGuard  guard;
    const Tensor fk = nograd(fc).contiguous(), gk = nograd(gc).contiguous();
    dispatch_float(dt, nm.input, [&](auto tag) {
      using T = typename decltype(tag)::type;
      conv_backward_input<T>(g, fk.data_ptr<T>(), gk.data_ptr<T>(), out.data_ptr<T>());
    });
  }
  const SavedTensor sf(fc), sg(gc);
  const bool        need_f = fc.requires_grad(), need_g = gc.requires_grad();
  record(nm.input_op, {fc, gc}, {out}, [sf, sg, options, need_f, need_g](const Grads& gr, const Grads&) {
    const Tensor& F = sf.get();
    const Tensor& G = sg.get();
    return Grads{need_f ? any_backprop_filter(gr[0], F.shape(), G, options) : Tensor(),
                 need_g ? any_conv(gr[0], F, options) : Tensor()};
  });
  return out;
}

template <typename Opt>
Tensor backprop_filter_impl(const Tensor& x, const Shape& filter_shape, const Tensor& grad, const Opt& options) {
  const ConvNames& nm = names_for(options);
  const DType      dt = float_type(x, grad);
  const Tensor     xc = as_dtype(x, dt), gc = as_dtype(grad, dt);
  const auto       g  = conv_geometry(xc.shape(), filter_shape, options, nm.filter);
  check_grad_shape(g, gc, nm.filter);
  Tensor out = empty(filter_shape, dt);
  {
    NoGradGuard  guard;
    const Tensor xk = nograd(xc).contiguous(), gk = nograd(gc).contiguous();
    dispatch_float(dt, nm.filter, [&](auto tag) {
      using T = typename decltype(tag)::type;
      conv_backward_filter<T>(g, xk.data_ptr<T>(), gk.data_ptr<T>(), out.data_ptr<T>());
    });
  }
  const SavedTensor sx(xc), sg(gc);
  const bool        need_x = xc.requires_grad(), need_g = gc.requires_grad();
  record(nm.filter_op, {xc, gc}, {out}, [sx, sg, options, need_x, need_g](const Grads& gr, const Grads&) {
    const Tensor& X = sx.get();
    const Tensor& G = sg.get();
    return Grads{need_x ? any_backprop_input(X.shape(), gr[0], G, options) : Tensor(),
                 need_g ? any_conv(X, gr[0], options) : Tensor()};
  });
  return out;
}

}  // namespace

Tensor conv2d(const Tensor& x, const Tensor& filter, const Conv2DOptions& options) {
  if (detail::is_native(x) || detail::is_native(filter)) {
    const auto g = conv_geometry(x.shape(), filter.shape(), options, "conv2d");
    return detail::device_conv2d(
        x, filter,
        {g.n, g.h, g.w, g.c, g.kh, g.kw, g.o, g.oh, g.ow, g.sh, g.sw, g.dh, g.dw, g.pt, g.pl,
         g.groups});
  }
  return conv_impl(x, filter, options);
}

Tensor conv2d_bias_relu(const Tensor& x, const Tensor& filter, const Tensor& bias, const Conv2DOptions& options) {
  if (filter.dim() != 4 || bias.dim() != 1 || bias.shape()[0] != filter.shape()[3])
    throw std::invalid_argument("conv2d_bias_relu: bias " + shape_str(bias.shape()) + " must be [C_out] for filter " +
                                shape_str(filter.shape()));
  if (detail::is_native(x) || detail::is_native(filter) || detail::is_native(bias) || options.groups != 1)
    return bias_add_relu(conv2d(x, filter, options), bias);
  DType dt = promote_types(promote_types(x.dtype(), filter.dtype()), bias.dtype());
  if (!is_floating(dt)) dt = DType::Float32;
  const Tensor xc = as_dtype(x, dt), fc = as_dtype(filter, dt), bc = as_dtype(bias, dt);
  const auto   g  = conv_geometry(xc.shape(), fc.shape(), options, "conv2d_bias_relu");
  if (is_depthwise(g)) return bias_add_relu(conv2d(xc, fc, options), bc);
  Tensor out = empty(g.out_shape(), dt);
  {
    NoGradGuard  guard;
    const Tensor xk = nograd(xc).contiguous(), fk = nograd(fc).contiguous(), bk = nograd(bc).contiguous();
    dispatch_float(dt, "conv2d_bias_relu", [&](auto tag) {
      using T = typename decltype(tag)::type;
      conv_bias_relu_forward<T>(g, xk.data_ptr<T>(), fk.data_ptr<T>(), bk.data_ptr<T>(), out.data_ptr<T>(), g.o);
    });
  }
  const SavedTensor sx(xc), sf(fc);
  const bool        need_x = xc.requires_grad(), need_f = fc.requires_grad(), need_b = bc.requires_grad();
  record(
      "Conv2DBiasRelu", {xc, fc, bc}, {out},
      [sx, sf, options, need_x, need_f, need_b](const Grads& gr, const Grads& outs) {
        const Tensor& X = sx.get();
        const Tensor& F = sf.get();
        const Tensor  Y = outs[0].detach();
        if (is_grad_enabled()) {
          // Recording: the differentiable composition, for higher-order gradients.
          const Tensor dz = where(greater(Y, 0.0), gr[0], 0.0);
          Axes         axes;
          for (std::int64_t i = 0; i + 1 < Y.dim(); ++i) axes.push_back(i);
          return Grads{need_x ? conv2d_backprop_input(X.shape(), F, dz, options) : Tensor(),
                       need_f ? conv2d_backprop_filter(X, F.shape(), dz, options) : Tensor(),
                       need_b ? sum(dz, axes) : Tensor()};
        }
        const DType dt = Y.dtype();
        const auto  g  = conv_geometry(X.shape(), F.shape(), options, "conv2d_bias_relu");
        check_grad_shape(g, gr[0], "conv2d_bias_relu");
        Tensor dx = need_x ? empty(X.shape(), dt) : Tensor(), df = need_f ? empty(F.shape(), dt) : Tensor(),
               db = need_b ? empty({g.o}, dt) : Tensor();
        const Tensor xk = nograd(X).contiguous(), fk = nograd(F).contiguous();
        Tensor       gk = detail::cast_raw(nograd(gr[0]), dt);
        I64          ld = detail::uniform_row_stride(gk);
        if (ld < 0) {
          gk = gk.contiguous();
          ld = g.o;
        }
        dispatch_float(dt, "conv2d_bias_relu backward", [&](auto tag) {
          using T = typename decltype(tag)::type;
          conv_bias_relu_backward<T>(g, xk.data_ptr<T>(), Y.data_ptr<T>(), g.o, gk.data_ptr<T>(), ld,
                                     fk.data_ptr<T>(), need_x ? dx.data_ptr<T>() : nullptr, false,
                                     need_f ? df.data_ptr<T>() : nullptr, need_b ? db.data_ptr<T>() : nullptr);
        });
        return Grads{dx, df, db};
      },
      /*save_outputs=*/true);
  return out;
}

Tensor conv2d_bias_relu_concat(const Tensor& x, const std::vector<Tensor>& filters, const std::vector<Tensor>& biases,
                               const std::vector<Conv2DOptions>& options) {
  const std::size_t branches = filters.size();
  if (branches == 0 || biases.size() != branches || options.size() != branches)
    throw std::invalid_argument("conv2d_bias_relu_concat: need matching, nonempty filter, bias and option lists");
  for (std::size_t i = 0; i < branches; ++i)
    if (filters[i].dim() != 4 || biases[i].dim() != 1 || biases[i].shape()[0] != filters[i].shape()[3])
      throw std::invalid_argument("conv2d_bias_relu_concat: bias " + shape_str(biases[i].shape()) +
                                  " must be [C_out] for filter " + shape_str(filters[i].shape()));
  // The composition: every case the fused kernels do not cover.
  const auto composed = [&] {
    std::vector<Tensor> outs;
    for (std::size_t i = 0; i < branches; ++i) outs.push_back(conv2d_bias_relu(x, filters[i], biases[i], options[i]));
    return branches == 1 ? outs[0] : concat(outs, -1);
  };
  DType dt = x.dtype();
  bool  fused = !detail::is_native(x);
  for (std::size_t i = 0; i < branches; ++i) {
    dt    = promote_types(promote_types(dt, filters[i].dtype()), biases[i].dtype());
    fused = fused && !detail::is_native(filters[i]) && !detail::is_native(biases[i]) && options[i].groups == 1;
  }
  if (!is_floating(dt)) dt = DType::Float32;
  if (!fused) return composed();
  const Tensor          xc = as_dtype(x, dt);
  std::vector<Tensor>   fc, bc;
  std::vector<Geometry> geos;
  std::vector<I64>      offsets;
  I64                   width = 0;
  for (std::size_t i = 0; i < branches; ++i) {
    fc.push_back(as_dtype(filters[i], dt));
    bc.push_back(as_dtype(biases[i], dt));
    geos.push_back(conv_geometry(xc.shape(), fc.back().shape(), options[i], "conv2d_bias_relu_concat"));
    const Geometry& g = geos.back();
    if (is_depthwise(g) || g.oh != geos[0].oh || g.ow != geos[0].ow) return composed();
    offsets.push_back(width);
    width += g.o;
  }
  const Geometry& g0  = geos[0];
  Tensor          out = empty({g0.n, g0.oh, g0.ow, width}, dt);
  {
    NoGradGuard  guard;
    const Tensor xk = nograd(xc).contiguous();
    for (std::size_t i = 0; i < branches; ++i) {
      const Tensor fk = nograd(fc[i]).contiguous(), bk = nograd(bc[i]).contiguous();
      dispatch_float(dt, "conv2d_bias_relu_concat", [&](auto tag) {
        using T = typename decltype(tag)::type;
        conv_bias_relu_forward<T>(geos[i], xk.data_ptr<T>(), fk.data_ptr<T>(), bk.data_ptr<T>(),
                                  out.data_ptr<T>() + offsets[i], width);
      });
    }
  }
  std::vector<Tensor> inputs{xc};
  inputs.insert(inputs.end(), fc.begin(), fc.end());
  inputs.insert(inputs.end(), bc.begin(), bc.end());
  std::vector<bool> need;
  for (const Tensor& t : inputs) need.push_back(t.requires_grad());
  const SavedTensor        sx(xc);
  std::vector<SavedTensor> sf;
  for (const Tensor& f : fc) sf.emplace_back(f);
  record(
      "Conv2DBiasReluConcat", inputs, {out},
      [sx, sf, options, need, offsets, width](const Grads& gr, const Grads& outs) {
        const std::size_t branches = sf.size();
        const Tensor&     X        = sx.get();
        const Tensor      Y        = outs[0].detach();
        Grads             result(1 + 2 * branches);
        if (is_grad_enabled()) {
          // Recording: the differentiable composition, for higher-order gradients.
          const Tensor dz = where(greater(Y, 0.0), gr[0], 0.0);
          for (std::size_t i = 0; i < branches; ++i) {
            const Tensor& F   = sf[i].get();
            const Tensor  dzi = slice_axis(dz, -1, offsets[i], offsets[i] + F.shape()[3]);
            if (need[0]) {
              const Tensor dxi = conv2d_backprop_input(X.shape(), F, dzi, options[i]);
              result[0]        = result[0].defined() ? add(result[0], dxi) : dxi;
            }
            if (need[1 + i]) result[1 + i] = conv2d_backprop_filter(X, F.shape(), dzi, options[i]);
            if (need[1 + branches + i]) result[1 + branches + i] = sum(dzi, Axes{0, 1, 2});
          }
          return result;
        }
        const DType dt = Y.dtype();
        if (gr[0].shape() != Y.shape())
          throw std::invalid_argument("conv2d_bias_relu_concat: gradient shape " + shape_str(gr[0].shape()) +
                                      " does not match the output " + shape_str(Y.shape()));
        const Tensor xk = nograd(X).contiguous();
        Tensor       gk = detail::cast_raw(nograd(gr[0]), dt);
        I64          ld = detail::uniform_row_stride(gk);
        if (ld < 0) {
          gk = gk.contiguous();
          ld = width;
        }
        if (need[0]) result[0] = empty(X.shape(), dt);
        for (std::size_t i = 0; i < branches; ++i) {
          const Tensor& F  = sf[i].get();
          const auto    g  = conv_geometry(X.shape(), F.shape(), options[i], "conv2d_bias_relu_concat");
          const Tensor  fk = nograd(F).contiguous();
          if (need[1 + i]) result[1 + i] = empty(F.shape(), dt);
          if (need[1 + branches + i]) result[1 + branches + i] = empty({g.o}, dt);
          dispatch_float(dt, "conv2d_bias_relu_concat backward", [&](auto tag) {
            using T = typename decltype(tag)::type;
            conv_bias_relu_backward<T>(g, xk.data_ptr<T>(), Y.data_ptr<T>() + offsets[i], width,
                                       gk.data_ptr<T>() + offsets[i], ld, fk.data_ptr<T>(),
                                       need[0] ? result[0].data_ptr<T>() : nullptr, /*dx_accumulate=*/i > 0,
                                       need[1 + i] ? result[1 + i].data_ptr<T>() : nullptr,
                                       need[1 + branches + i] ? result[1 + branches + i].data_ptr<T>() : nullptr);
          });
        }
        return result;
      },
      /*save_outputs=*/true);
  return out;
}

Tensor conv2d_backprop_input(const Shape& input_shape, const Tensor& filter, const Tensor& grad,
                             const Conv2DOptions& options) {
  return backprop_input_impl(input_shape, filter, grad, options);
}

Tensor conv2d_backprop_filter(const Tensor& x, const Shape& filter_shape, const Tensor& grad,
                              const Conv2DOptions& options) {
  return backprop_filter_impl(x, filter_shape, grad, options);
}

// ---- convolution compositions -----------------------------------------------------------------

Tensor conv2d_transpose(const Tensor& x, const Tensor& filter, const Shape& output_shape,
                        const Conv2DOptions& options) {
  return conv2d_backprop_input(output_shape, filter, x, options);
}

Tensor conv2d_transpose(const Tensor& x, const Tensor& filter, const Conv2DOptions& options) {
  if (x.dim() != 4 || filter.dim() != 4)
    throw std::invalid_argument("conv2d_transpose: need x [N, H, W, C] and filter [KH, KW, O, C]");
  return conv2d_transpose(x, filter, transposed_shape(x.shape(), filter.shape(), options), options);
}

Tensor depthwise_conv2d(const Tensor& x, const Tensor& filter, const Conv2DOptions& options) {
  if (x.dim() != 4 || filter.dim() != 4 || filter.shape()[2] != x.shape()[3])
    throw std::invalid_argument("depthwise_conv2d: need x [N, H, W, C] and filter [KH, KW, C, M], got " +
                                shape_str(x.shape()) + " and " + shape_str(filter.shape()));
  const auto& fs = filter.shape();
  Conv2DOptions o = options;
  o.groups        = fs[2];
  return conv2d(x, reshape(filter, {fs[0], fs[1], 1, fs[2] * fs[3]}), o);
}

Tensor separable_conv2d(const Tensor& x, const Tensor& depthwise_filter, const Tensor& pointwise_filter,
                        const Conv2DOptions& options) {
  const Tensor h = depthwise_conv2d(x, depthwise_filter, options);
  return conv2d(h, pointwise_filter, conv_options(1, Padding::Valid));
}

Tensor conv1d(const Tensor& x, const Tensor& filter, std::int64_t stride, Padding padding, std::int64_t dilation) {
  if (x.dim() != 3 || filter.dim() != 3)
    throw std::invalid_argument("conv1d: need x [N, L, C] and filter [K, C, O], got " + shape_str(x.shape()) + " and " +
                                shape_str(filter.shape()));
  Conv2DOptions o;
  o.strides   = {1, stride};
  o.dilations = {1, dilation};
  o.padding   = padding;
  const auto& fs = filter.shape();
  return squeeze(conv2d(expand_dims(x, 1), reshape(filter, {1, fs[0], fs[1], fs[2]}), o), {1});
}

// ---- 3-D convolution -------------------------------------------------------------------------

Conv3DOptions conv3d_options(std::int64_t stride, Padding padding, std::int64_t dilation) {
  Conv3DOptions o;
  o.strides   = {stride, stride, stride};
  o.dilations = {dilation, dilation, dilation};
  o.padding   = padding;
  return o;
}

Tensor conv3d(const Tensor& x, const Tensor& filter, const Conv3DOptions& options) {
  return conv_impl(x, filter, options);
}

Tensor conv3d_backprop_input(const Shape& input_shape, const Tensor& filter, const Tensor& grad,
                             const Conv3DOptions& options) {
  return backprop_input_impl(input_shape, filter, grad, options);
}

Tensor conv3d_backprop_filter(const Tensor& x, const Shape& filter_shape, const Tensor& grad,
                              const Conv3DOptions& options) {
  return backprop_filter_impl(x, filter_shape, grad, options);
}

Tensor conv3d_transpose(const Tensor& x, const Tensor& filter, const Shape& output_shape,
                        const Conv3DOptions& options) {
  return conv3d_backprop_input(output_shape, filter, x, options);
}

Tensor conv3d_transpose(const Tensor& x, const Tensor& filter, const Conv3DOptions& options) {
  if (x.dim() != 5 || filter.dim() != 5)
    throw std::invalid_argument("conv3d_transpose: need x [N, D, H, W, C] and filter [KD, KH, KW, O, C]");
  return conv3d_transpose(x, filter, transposed_shape(x.shape(), filter.shape(), options), options);
}

// ---- pooling --------------------------------------------------------------------------------

namespace {

/// @brief Native 2-D geometry as consumed by pooling kernels.
using PoolGeometry = ConvGeometry<false>;

/// @brief Plan a two-dimensional pooling window.
PoolGeometry pool_geometry(
    const Shape& xs, std::array<I64, 2> window, std::array<I64, 2> strides, Padding padding,
    const char* what) {
  return pool_plan(xs, window, strides, padding, what);
}

/// @brief Route packed Tensor buffers to the native average-pooling implementation.
void run_avg_pool(const datamunge_nn_ConvGeometry& g, std::size_t axes, bool backward,
                  const Tensor& input, Tensor& output, const char* operation) {
  dispatch_float(input.dtype(), operation, [&](auto tag) {
    using T = typename decltype(tag)::type;
    const int dtype = std::is_same_v<T, float> ? DATAMUNGE_NN_FLOAT32 : DATAMUNGE_NN_FLOAT64;
    const auto status = datamunge_nn_avg_pool_cpu(
        &g, axes, dtype, backward, input.data_ptr<T>(), output.data_ptr<T>());
    if (status != DATAMUNGE_OK)
      base::check(status);
  });
}

Tensor avg_pool_grad(const Tensor& grad, const Shape& input_shape, std::array<I64, 2> window,
                     std::array<I64, 2> strides, Padding padding);

Tensor avg_pool_impl(const Tensor& x_in, std::array<I64, 2> window, std::array<I64, 2> strides, Padding padding) {
  const Tensor       x = is_floating(x_in.dtype()) ? x_in : cast(x_in, DType::Float32);
  const PoolGeometry g = pool_geometry(x.shape(), window, strides, padding, "avg_pool2d");
  Tensor             out = empty(g.out_shape(), x.dtype());
  {
    NoGradGuard  guard;
    const Tensor xk = nograd(x).contiguous();
    run_avg_pool(g, 2, false, xk, out, "avg_pool2d");
  }
  const Shape xs = x.shape();
  record("AvgPool", {x}, {out}, [xs, window, strides, padding](const Grads& gr, const Grads&) {
    return Grads{avg_pool_grad(gr[0], xs, window, strides, padding)};
  });
  return out;
}

Tensor avg_pool_grad(const Tensor& grad, const Shape& input_shape, std::array<I64, 2> window,
                     std::array<I64, 2> strides, Padding padding) {
  const PoolGeometry g = pool_geometry(input_shape, window, strides, padding, "avg_pool2d_grad");
  if (grad.shape() != g.out_shape()) throw std::invalid_argument("avg_pool2d_grad: gradient shape mismatch");
  Tensor out = empty(input_shape, grad.dtype());
  {
    NoGradGuard  guard;
    const Tensor gk = nograd(grad).contiguous();
    run_avg_pool(g, 2, true, gk, out, "avg_pool2d_grad");
  }
  record("AvgPoolGrad", {grad}, {out}, [window, strides, padding](const Grads& gr, const Grads&) {
    return Grads{avg_pool_impl(gr[0], window, strides, padding)};
  });
  return out;
}

/// @brief Route saved pooling indices through the native scatter or gather.
void run_max_pool_route(const Tensor& input, Tensor& output, const Tensor& argmax,
                        I64 batch, bool gather, const char* operation) {
  const I64 dense = gather ? input.numel() : output.numel();
  dispatch_float(input.dtype(), operation, [&](auto tag) {
    using T = typename decltype(tag)::type;
    const int dtype = std::is_same_v<T, float> ? DATAMUNGE_NN_FLOAT32 : DATAMUNGE_NN_FLOAT64;
    const auto status = datamunge_nn_max_pool_route_tensor(
        batch, batch ? dense / batch : 0, batch ? argmax.numel() / batch : 0, dtype,
        gather, argmax.data_ptr<I64>(), input.data_ptr<T>(), output.data_ptr<T>());
    if (status != DATAMUNGE_OK)
      base::check(status);
  });
}

Tensor max_pool_gather(const Tensor& grad_in, const Tensor& argmax);

Tensor max_pool_scatter(const Tensor& grad_out, const Tensor& argmax, const Shape& input_shape) {
  Tensor out = empty(input_shape, grad_out.dtype());
  {
    NoGradGuard guard;
    const Tensor gk = nograd(grad_out).contiguous();
    run_max_pool_route(gk, out, argmax, input_shape[0], false, "max_pool2d backward");
  }
  record("MaxPoolGrad", {grad_out}, {out}, [argmax](const Grads& gr, const Grads&) {
    return Grads{max_pool_gather(gr[0], argmax)};
  });
  return out;
}

Tensor max_pool_gather(const Tensor& grad_in, const Tensor& argmax) {
  Tensor out = empty(argmax.shape(), grad_in.dtype());
  {
    NoGradGuard guard;
    const Tensor gk = nograd(grad_in).contiguous();
    run_max_pool_route(gk, out, argmax, grad_in.size(0), true, "max_pool2d double backward");
  }
  const Shape in_shape = grad_in.shape();
  record("MaxPoolGradGrad", {grad_in}, {out}, [argmax, in_shape](const Grads& gr, const Grads&) {
    return Grads{max_pool_scatter(gr[0], argmax, in_shape)};
  });
  return out;
}

/// @brief Pool packed Tensor buffers, saving either global indices or compact taps.
void run_max_pool(const datamunge_nn_ConvGeometry& g, std::size_t axes,
                  const Tensor& input, Tensor& output, I64* argmax, std::uint8_t* taps,
                  const char* operation) {
  dispatch_float(input.dtype(), operation, [&](auto tag) {
    using T = typename decltype(tag)::type;
    const int dtype = std::is_same_v<T, float> ? DATAMUNGE_NN_FLOAT32 : DATAMUNGE_NN_FLOAT64;
    const auto status = datamunge_nn_max_pool_tensor(
        &g, axes, dtype, input.data_ptr<T>(), output.data_ptr<T>(), argmax, taps);
    if (status != DATAMUNGE_OK)
      base::check(status);
  });
}

/// @brief Pool an image and retain the global indices for its gradient.
std::pair<Tensor, Tensor> max_pool_with_global_argmax(const Tensor& x_in, std::array<I64, 2> window,
                                                      std::array<I64, 2> strides, Padding padding, const char* what) {
  const Tensor       x = is_floating(x_in.dtype()) ? x_in : cast(x_in, DType::Float32);
  const PoolGeometry g = pool_geometry(x.shape(), window, strides, padding, what);
  Tensor             out    = empty(g.out_shape(), x.dtype());
  Tensor             argmax = empty(g.out_shape(), DType::Int64);
  {
    NoGradGuard  guard;
    const Tensor xk = nograd(x).contiguous();
    run_max_pool(g, 2, xk, out, argmax.data_ptr<I64>(), nullptr, "max_pool2d");
  }
  const Shape xs = x.shape();
  record("MaxPool", {x}, {out}, [argmax, xs](const Grads& gr, const Grads&) {
    return Grads{max_pool_scatter(gr[0], argmax, xs)};
  });
  return {out, argmax};
}

/// @brief Make the global switches used for higher-order gradients of the compact path.
Tensor taps_to_argmax(const PoolGeometry& g, const std::vector<std::uint8_t>& taps) {
  Tensor argmax = empty(g.out_shape(), DType::Int64);
  base::check(datamunge_nn_max_pool_expand_taps(&g, taps.data(), argmax.data_ptr<I64>()));
  return argmax;
}

Tensor max_pool_with_taps(const Tensor& x_in, std::array<I64, 2> window, std::array<I64, 2> strides,
                          Padding padding) {
  const Tensor       x = is_floating(x_in.dtype()) ? x_in : cast(x_in, DType::Float32);
  const PoolGeometry g = pool_geometry(x.shape(), window, strides, padding, "max_pool2d");
  Tensor             out  = empty(g.out_shape(), x.dtype());
  auto               taps = std::make_shared<std::vector<std::uint8_t>>(static_cast<std::size_t>(out.numel()));
  {
    NoGradGuard  guard;
    const Tensor xk = nograd(x).contiguous();
    run_max_pool(g, 2, xk, out, nullptr, taps->data(), "max_pool2d");
  }
  record("MaxPool", {x}, {out}, [g, taps](const Grads& gr, const Grads&) {
    if (is_grad_enabled()) return Grads{max_pool_scatter(gr[0], taps_to_argmax(g, *taps), {g.n, g.h, g.w, g.c})};
    const DType  dt = gr[0].dtype();
    const Tensor gk = nograd(gr[0]).contiguous();
    Tensor       dx = empty({g.n, g.h, g.w, g.c}, dt);
    dispatch_float(dt, "max_pool2d backward", [&](auto tag) {
      using T = typename decltype(tag)::type;
      const int dtype = std::is_same_v<T, float> ? DATAMUNGE_NN_FLOAT32 : DATAMUNGE_NN_FLOAT64;
      base::check(datamunge_nn_max_pool_tap_grad_cpu(&g, dtype, taps->data(), gk.data_ptr<T>(), dx.data_ptr<T>()));
    });
    return Grads{dx};
  });
  return out;
}

}  // namespace

Tensor max_pool2d(const Tensor& x, std::array<std::int64_t, 2> window, std::array<std::int64_t, 2> strides,
                  Padding padding) {
  if (detail::is_native(x)) {
    const PoolGeometry g = pool_geometry(x.shape(), window, strides, padding, "max_pool2d");
    return detail::device_max_pool2d(
        x, {g.n, g.h, g.w, g.c, g.kh, g.kw, g.sh, g.sw, g.oh, g.ow, g.pt, g.pl});
  }
  if (datamunge_nn_max_pool_uses_taps(window[0], window[1]))
    return max_pool_with_taps(x, window, strides, padding);
  return max_pool_with_global_argmax(x, window, strides, padding, "max_pool2d").first;
}

PoolWithArgmax max_pool2d_with_argmax(const Tensor& x, std::array<std::int64_t, 2> window,
                                      std::array<std::int64_t, 2> strides, Padding padding,
                                      bool include_batch_in_index) {
  auto [out, argmax] = max_pool_with_global_argmax(x, window, strides, padding, "max_pool2d_with_argmax");
  if (!include_batch_in_index && argmax.numel() > 0) {
    argmax = argmax.clone();  // the MaxPool backward keeps the global indices
    const I64 n = x.size(0), per_image = x.numel() / n, per_out = argmax.numel() / n;
    datamunge_nn_max_pool_local_indices(n, per_image, per_out, argmax.data_ptr<I64>());
  }
  return {out, argmax};
}

PoolWithArgmax max_pool2d_with_argmax(const Tensor& x, std::int64_t window, std::int64_t stride, Padding padding,
                                      bool include_batch_in_index) {
  return max_pool2d_with_argmax(x, {window, window}, {stride, stride}, padding, include_batch_in_index);
}

Tensor max_unpool2d(const Tensor& values, const Tensor& argmax, const Shape& output_shape,
                    bool include_batch_in_index) {
  if (output_shape.size() != 4)
    throw std::invalid_argument("max_unpool2d: output_shape must be [N, H, W, C], got " + shape_str(output_shape));
  if (values.dim() < 1 || values.shape() != argmax.shape() || values.size(0) != output_shape[0])
    throw std::invalid_argument("max_unpool2d: values " + shape_str(values.shape()) + " and argmax " +
                                shape_str(argmax.shape()) + " must have the same shape, with batch " +
                                std::to_string(output_shape[0]));
  if (is_floating(argmax.dtype()) || argmax.dtype() == DType::Bool)
    throw std::invalid_argument("max_unpool2d: argmax must be an integer tensor");
  const Tensor v = is_floating(values.dtype()) ? values : cast(values, DType::Float32);
  Tensor       global = cast(argmax, DType::Int64).contiguous();
  if (global.is_same(argmax)) global = global.clone();
  base::check(datamunge_nn_max_unpool_indices(
      {output_shape.data(), output_shape.size()}, global.numel(), include_batch_in_index, global.data_ptr<I64>()));
  return max_pool_scatter(v, global, output_shape);
}

namespace {

/// @brief Leading Tensor axes used by the recorded normalization primitives.
Axes leading_axes(const Tensor& x) {
  Axes axes;
  for (I64 i = 0; i + 1 < x.dim(); ++i)
    axes.push_back(i);
  return axes;
}

/// @brief Supply the recorded Tensor operations selected by the native formula.
struct NormWorkspace {
  std::array<Tensor, NORM_FORMULA_SLOTS> slots{}; ///< Operands and temporary values.
  Axes axes{}; ///< Reduction axes for the higher-order batch adjoint.
  DType dtype = DType::Float32; ///< CPU inference dtype selected by the adapter.
  I64 radius = 0; ///< Zero padding on either side of the channels.
  I64 width = 0;  ///< Size of the channel window after padding.

  /// @brief Evaluate a single Tensor primitive using the normal recording and dispatch paths.
  Tensor evaluate(NormPrimitive op, const Tensor& a, const Tensor& b, double scalar) const {
    switch (op) {
      case NORM_CAST: return as_dtype(a, dtype);
      case NORM_ADD_SCALAR: return add(a, scalar);
      case NORM_MUL_SCALAR: return mul(a, scalar);
      case NORM_DIV_SCALAR: return div(a, scalar);
      case NORM_ADD: return add(a, b);
      case NORM_MUL: return mul(a, b);
      case NORM_SUB: return sub(a, b);
      case NORM_SQUARE: return square(a);
      case NORM_RSQRT: return rsqrt(a);
      case NORM_POW: return pow(a, scalar);
      case NORM_MEAN_KEEP: return mean(a, axes, true);
      case NORM_SUM_LEADING: return sum(a, axes);
      case NORM_CHANNEL_ROWS: {
        const I64 channels = slots[0].size(-1);
        return reshape(a, {channels ? a.numel() / channels : 0, 1, channels, 1});
      }
      case NORM_PAD_CHANNELS: return pad(a, {{0, 0}, {0, 0}, {radius, radius}, {0, 0}});
      case NORM_AVG_CHANNELS: return avg_pool2d(a, {1, width}, {1, 1}, Padding::Valid);
      case NORM_RESTORE: return reshape(a, slots[0].shape());
    }
    throw std::logic_error("normalization: unexpected tensor primitive");
  }

  /// @brief Store the result without propagating exceptions through the C caller.
  static datamunge_status apply(void* user, std::size_t dest, NormPrimitive op,
                                std::size_t a, std::size_t b, double scalar) {
    return base::guard([&] {
      auto& w = *static_cast<NormWorkspace*>(user);
      if (op == NORM_CAST && w.slots[a].dtype() == w.dtype && dest == a)
        return;
      w.slots[dest] = w.evaluate(op, w.slots[a], w.slots[b], scalar);
    });
  }
};

}  // namespace

Tensor local_response_normalization(const Tensor& x, std::int64_t depth_radius, double bias, double alpha,
                                    double beta) {
  if (x.dim() < 1) throw std::invalid_argument("local_response_normalization: x needs a channel (last) axis");
  NormWorkspace work{.radius = depth_radius};
  base::check(datamunge_nn_norm_channel_window(x.size(-1), depth_radius, &work.width));
  work.slots[0] = is_floating(x.dtype()) ? x : cast(x, DType::Float32);
  base::check(datamunge_nn_norm_response_formula(NormWorkspace::apply, &work, work.width, bias, alpha, beta));
  return std::move(work.slots[NORM_VALUE]);
}

Tensor max_pool2d(const Tensor& x, std::int64_t window, std::int64_t stride, Padding padding) {
  return max_pool2d(x, {window, window}, {stride, stride}, padding);
}


Tensor avg_pool2d(const Tensor& x, std::array<std::int64_t, 2> window, std::array<std::int64_t, 2> strides,
                  Padding padding) {
  return avg_pool_impl(x, window, strides, padding);
}

Tensor avg_pool2d(const Tensor& x, std::int64_t window, std::int64_t stride, Padding padding) {
  return avg_pool2d(x, {window, window}, {stride, stride}, padding);
}

Tensor max_pool1d(const Tensor& x, std::int64_t window, std::int64_t stride, Padding padding) {
  if (x.dim() != 3) throw std::invalid_argument("max_pool1d: input must be [N, L, C]");
  return squeeze(max_pool2d(expand_dims(x, 1), {1, window}, {1, stride}, padding), {1});
}

Tensor avg_pool1d(const Tensor& x, std::int64_t window, std::int64_t stride, Padding padding) {
  if (x.dim() != 3) throw std::invalid_argument("avg_pool1d: input must be [N, L, C]");
  return squeeze(avg_pool2d(expand_dims(x, 1), {1, window}, {1, stride}, padding), {1});
}

Tensor global_avg_pool2d(const Tensor& x, bool keepdims) {
  if (x.dim() != 4) throw std::invalid_argument("global_avg_pool2d: input must be [N, H, W, C]");
  if (detail::is_native(x)) return detail::device_global_avg_pool2d(x, keepdims);
  return mean(x, {1, 2}, keepdims);
}

Tensor global_max_pool2d(const Tensor& x, bool keepdims) {
  if (x.dim() != 4) throw std::invalid_argument("global_max_pool2d: input must be [N, H, W, C]");
  return max(x, {1, 2}, keepdims);
}

// ---- 3-D pooling ------------------------------------------------------------------------------

namespace {

/// @brief Native 3-D geometry as consumed by pooling kernels.
using PoolGeometry3 = ConvGeometry<true>;

/// @brief Plan a three-dimensional pooling window.
PoolGeometry3 pool_geometry3(
    const Shape& xs, std::array<I64, 3> window, std::array<I64, 3> strides, Padding padding,
    const char* what) {
  return pool_plan(xs, window, strides, padding, what);
}

Tensor avg_pool3d_grad(const Tensor& grad, const Shape& input_shape, std::array<I64, 3> window,
                       std::array<I64, 3> strides, Padding padding);

Tensor avg_pool3d_impl(const Tensor& x_in, std::array<I64, 3> window, std::array<I64, 3> strides, Padding padding) {
  const Tensor        x = is_floating(x_in.dtype()) ? x_in : cast(x_in, DType::Float32);
  const PoolGeometry3 g = pool_geometry3(x.shape(), window, strides, padding, "avg_pool3d");
  Tensor              out = empty(g.out_shape(), x.dtype());
  {
    NoGradGuard  guard;
    const Tensor xk = nograd(x).contiguous();
    run_avg_pool(g, 3, false, xk, out, "avg_pool3d");
  }
  const Shape xs = x.shape();
  record("AvgPool3D", {x}, {out}, [xs, window, strides, padding](const Grads& gr, const Grads&) {
    return Grads{avg_pool3d_grad(gr[0], xs, window, strides, padding)};
  });
  return out;
}

Tensor avg_pool3d_grad(const Tensor& grad, const Shape& input_shape, std::array<I64, 3> window,
                       std::array<I64, 3> strides, Padding padding) {
  const PoolGeometry3 g = pool_geometry3(input_shape, window, strides, padding, "avg_pool3d_grad");
  if (grad.shape() != g.out_shape()) throw std::invalid_argument("avg_pool3d_grad: gradient shape mismatch");
  Tensor out = empty(input_shape, grad.dtype());
  {
    NoGradGuard  guard;
    const Tensor gk = nograd(grad).contiguous();
    run_avg_pool(g, 3, true, gk, out, "avg_pool3d_grad");
  }
  // The adjoint of the adjoint is the pooling itself.
  record("AvgPool3DGrad", {grad}, {out}, [window, strides, padding](const Grads& gr, const Grads&) {
    return Grads{avg_pool3d_impl(gr[0], window, strides, padding)};
  });
  return out;
}

}  // namespace

Tensor max_pool3d(const Tensor& x_in, std::array<std::int64_t, 3> window, std::array<std::int64_t, 3> strides,
                  Padding padding) {
  const Tensor        x = is_floating(x_in.dtype()) ? x_in : cast(x_in, DType::Float32);
  const PoolGeometry3 g = pool_geometry3(x.shape(), window, strides, padding, "max_pool3d");
  Tensor              out    = empty(g.out_shape(), x.dtype());
  Tensor              argmax = empty(g.out_shape(), DType::Int64);
  {
    NoGradGuard  guard;
    const Tensor xk = nograd(x).contiguous();
    run_max_pool(g, 3, xk, out, argmax.data_ptr<I64>(), nullptr, "max_pool3d");
  }
  const Shape xs = x.shape();
  record("MaxPool3D", {x}, {out}, [argmax, xs](const Grads& gr, const Grads&) {
    return Grads{max_pool_scatter(gr[0], argmax, xs)};
  });
  return out;
}

Tensor max_pool3d(const Tensor& x, std::int64_t window, std::int64_t stride, Padding padding) {
  return max_pool3d(x, {window, window, window}, {stride, stride, stride}, padding);
}

Tensor avg_pool3d(const Tensor& x, std::array<std::int64_t, 3> window, std::array<std::int64_t, 3> strides,
                  Padding padding) {
  return avg_pool3d_impl(x, window, strides, padding);
}

Tensor avg_pool3d(const Tensor& x, std::int64_t window, std::int64_t stride, Padding padding) {
  return avg_pool3d(x, {window, window, window}, {stride, stride, stride}, padding);
}

Tensor global_avg_pool3d(const Tensor& x, bool keepdims) {
  if (x.dim() != 5) throw std::invalid_argument("global_avg_pool3d: input must be [N, D, H, W, C]");
  return mean(x, {1, 2, 3}, keepdims);
}

Tensor global_max_pool3d(const Tensor& x, bool keepdims) {
  if (x.dim() != 5) throw std::invalid_argument("global_max_pool3d: input must be [N, D, H, W, C]");
  return max(x, {1, 2, 3}, keepdims);
}

// ---- batch normalization ------------------------------------------------------------------------

BatchNormResult batch_norm_train(const Tensor& x_in, const Tensor& gamma_in, const Tensor& beta_in, double eps) {
  if (x_in.dim() < 1) throw std::invalid_argument("batch_norm_train: input needs rank >= 1");
  const Tensor x     = is_floating(x_in.dtype()) ? x_in : cast(x_in, DType::Float32);
  const DType  dt    = x.dtype();
  const I64    c     = x.shape().back();
  const I64    rows  = c == 0 ? 0 : x.numel() / c;
  const Tensor gamma = as_dtype(gamma_in, dt), beta = as_dtype(beta_in, dt);
  if (gamma.shape() != Shape{c} || beta.shape() != Shape{c})
    throw std::invalid_argument("batch_norm_train: gamma and beta must be [" + std::to_string(c) + "]");

  Tensor y = empty(x.shape(), dt), mean_t = empty({c}, dt), var_t = empty({c}, dt), inv_t = empty({c}, dt);
  {
    NoGradGuard  guard;
    const Tensor xk = nograd(x).contiguous(), gk = nograd(gamma).contiguous(), bk = nograd(beta).contiguous();
    dispatch_float(dt, "batch_norm_train", [&](auto tag) {
      using T = typename decltype(tag)::type;
      const int dtype = std::is_same_v<T, float> ? DATAMUNGE_NN_FLOAT32 : DATAMUNGE_NN_FLOAT64;
      base::check(datamunge_nn_batch_norm_train_cpu(
          rows, c, dtype, eps, xk.data_ptr<T>(), gk.data_ptr<T>(), bk.data_ptr<T>(),
          y.data_ptr<T>(), mean_t.data_ptr<T>(), var_t.data_ptr<T>(), inv_t.data_ptr<T>()));
    });
  }

  const SavedTensor sx(x), sg(gamma);
  const Tensor      saved_mean = mean_t, saved_inv = inv_t;
  const bool        need_x = x.requires_grad(), need_g = gamma.requires_grad(), need_b = beta.requires_grad();
  record("FusedBatchNormV3", {x, gamma, beta}, {y},
         [sx, sg, saved_mean, saved_inv, eps, need_x, need_g, need_b](const Grads& gr, const Grads&) {
           const Tensor& X  = sx.get();
           const Tensor& G  = sg.get();
           const Tensor& dy = gr[0];
           const I64     c  = X.shape().back();
           const I64     rows = c == 0 ? 0 : X.numel() / c;
           if (!is_grad_enabled()) {
             // First-order pass: one fused kernel.
             Tensor       dx = empty(X.shape(), X.dtype()), dg = empty({c}, X.dtype()), db = empty({c}, X.dtype());
             const Tensor xk = X.contiguous(), gyk = dy.contiguous(), gk = G.contiguous();
             dispatch_float(X.dtype(), "batch_norm_train backward", [&](auto tag) {
               using T = typename decltype(tag)::type;
               const int dtype = std::is_same_v<T, float> ? DATAMUNGE_NN_FLOAT32 : DATAMUNGE_NN_FLOAT64;
               base::check(datamunge_nn_batch_norm_grad_cpu(
                   rows, c, dtype, xk.data_ptr<T>(), gk.data_ptr<T>(), saved_mean.data_ptr<T>(),
                   saved_inv.data_ptr<T>(), gyk.data_ptr<T>(), dx.data_ptr<T>(), dg.data_ptr<T>(),
                   db.data_ptr<T>()));
             });
             return Grads{need_x ? dx : Tensor(), need_g ? dg : Tensor(), need_b ? db : Tensor()};
           }
           NormWorkspace work{.slots = {X, G, dy}, .axes = leading_axes(X)};
           base::check(datamunge_nn_norm_grad_formula(NormWorkspace::apply, &work, rows, eps, need_x));
           return Grads{std::move(work.slots[NORM_VALUE]),
                        need_g ? std::move(work.slots[NORM_SCALE_GRAD]) : Tensor(),
                        need_b ? std::move(work.slots[NORM_OFFSET_GRAD]) : Tensor()};
         });
  return {y, mean_t, var_t};
}

Tensor batch_norm_infer(const Tensor& x, const Tensor& gamma, const Tensor& beta, const Tensor& mean_in,
                        const Tensor& variance, double eps) {
  if (detail::is_native(x))
    return detail::device_batch_norm_infer(x, gamma, beta, mean_in, variance, eps);
  const DType  dt    = is_floating(x.dtype()) ? x.dtype() : DType::Float32;
  NormWorkspace work{.slots = {x, gamma, beta, mean_in, variance}, .dtype = dt};
  base::check(datamunge_nn_norm_infer_formula(NormWorkspace::apply, &work, eps));
  return std::move(work.slots[NORM_VALUE]);
}

}  // namespace datamunge::nn
