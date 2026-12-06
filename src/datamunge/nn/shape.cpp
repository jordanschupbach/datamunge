/// @file shape.cpp
/// @brief Tensor views, copying, and autograd adapters for native shape plans.

#include <datamunge/base/bridge.hpp>
#include <utility>

#include "datamunge/nn/views.hpp"
#include "detail.hpp"
#include "device_ops.hpp"
#include "shape_impl.h"

namespace datamunge::nn {

using detail::as_dtype;
using detail::make_view;
using detail::nograd;

/// @brief Shape adapters private to this translation unit.
namespace {

/// @brief Gradient tensors passed through an autograd node.
using Grads = std::vector<Tensor>;

/// @brief Native slice record used to lay out a tensor view.
using AxisSlice = datamunge_nn_AxisSlice;

/// @brief Apply slices to borrowed storage without recording an autograd node.
Tensor strided_view_raw(const Tensor& x, const std::vector<AxisSlice>& slices) {
  Shape        shape   = x.shape();
  Shape        strides = x.strides();
  std::int64_t offset  = x.offset();
  const auto   status  = datamunge_nn_slice_layout(
      shape.data(), strides.data(), slices.data(), slices.size(), &offset);
  if (status != DATAMUNGE_OK)
    base::check(status);
  return make_view(x, std::move(shape), std::move(strides), offset);
}

Tensor strided_embed(const Tensor& g, const Shape& shape, const std::vector<AxisSlice>& slices);

/// Differentiable strided view.
Tensor strided_view(const Tensor& x, const std::vector<AxisSlice>& slices) {
  Tensor      out      = strided_view_raw(nograd(x), slices);
  const Shape in_shape = x.shape();
  record("StridedSlice", {x}, {out}, [in_shape, slices](const Grads& g, const Grads&) {
    return Grads{strided_embed(g[0], in_shape, slices)};
  });
  return out;
}

/// zeros(shape) with `g` written at the strided positions (gradient of strided_view).
Tensor strided_embed(const Tensor& g, const Shape& shape, const std::vector<AxisSlice>& slices) {
  Tensor out = zeros(shape, g.dtype());
  {
    NoGradGuard guard;
    Tensor      target = strided_view_raw(out, slices);
    target.copy_(nograd(g));
  }
  record("StridedSliceGrad", {g}, {out}, [slices](const Grads& gg, const Grads&) {
    return Grads{strided_view(gg[0], slices)};
  });
  return out;
}

/// @brief Borrow the dimensions of a C++ shape for a native layout calculation.
datamunge_nn_ShapeSpan span(const Shape& shape) {
  return {shape.data(), shape.size()};
}

/// @brief Obtain a normalized axis for C++ tensor indexing and recording.
std::int64_t
axis_index(const Tensor& tensor, std::int64_t axis, const char* operation, bool added = false) {
  std::size_t index = 0;
  base::check(
      datamunge_nn_shape_axis_inline(axis, tensor.shape().size() + added, operation, &index));
  return static_cast<std::int64_t>(index);
}

/// @brief Initialize a full slice for each axis of a valid tensor shape.
std::vector<AxisSlice> full_slices(const Shape& shape) {
  std::vector<AxisSlice> slices(shape.size());
  datamunge_nn_shape_full_slices_inline(span(shape), slices.data());
  return slices;
}

} // namespace

// ---- broadcasting ------------------------------------------------------------------------

Shape broadcast_shapes(const Shape& a, const Shape& b) {
  Shape out(std::max(a.size(), b.size()));
  if (datamunge_nn_broadcast_shapes_inline(a.data(), a.size(), b.data(), b.size(), out.data()) !=
      DATAMUNGE_OK)
    throw std::invalid_argument("cannot broadcast shapes " + shape_str(a) + " and " + shape_str(b));
  return out;
}

Tensor broadcast_to(const Tensor& x, const Shape& shape) {
  if (x.shape() == shape)
    return x;
  Shape strides(shape.size());
  base::check(datamunge_nn_shape_broadcast_to(
      span(x.shape()), x.strides().data(), span(shape), strides.data()));
  Tensor      out      = make_view(nograd(x), shape, std::move(strides), x.offset());
  const Shape in_shape = x.shape();
  record("BroadcastTo", {x}, {out}, [in_shape](const Grads& g, const Grads&) {
    return Grads{sum_to(g[0], in_shape)};
  });
  return out;
}

Tensor sum_to(const Tensor& x, const Shape& shape) {
  if (x.shape() == shape)
    return x;
  Axes        axes(x.shape().size());
  std::size_t count;
  base::check(datamunge_nn_shape_sum_axes(span(x.shape()), span(shape), axes.data(), &count));
  axes.resize(count);
  if (axes.empty())
    return reshape(x, shape);
  return reshape(sum(x, axes, true), shape);
}

// ---- reshape family -------------------------------------------------------------------------

Tensor reshape(const Tensor& x, const Shape& shape_in) {
  Shape shape(shape_in.size());
  base::check(datamunge_nn_shape_resolve_reshape(span(x.shape()), span(shape_in), shape.data()));
  Tensor out;
  {
    NoGradGuard guard;
    // A view whenever the strides allow one (view_strides); otherwise pack first.
    if (const auto strides = view_strides(x.shape(), x.strides(), shape)) {
      out = make_view(nograd(x), shape, *strides, x.offset());
    } else {
      const Tensor packed = nograd(x).contiguous();
      out                 = make_view(packed, shape, contiguous_strides(shape), packed.offset());
    }
  }
  const Shape in_shape = x.shape();
  record("Reshape", {x}, {out}, [in_shape](const Grads& g, const Grads&) {
    return Grads{reshape(g[0], in_shape)};
  });
  return out;
}

Tensor flatten(const Tensor& x) {
  return reshape(x, {-1});
}

/// @brief Make a reshape with one additional singleton dimension.
Tensor expand_dims(const Tensor& x, std::int64_t axis) {
  Shape shape(x.shape().size() + 1);
  base::check(datamunge_nn_shape_expand(span(x.shape()), axis, shape.data()));
  return reshape(x, shape);
}

Tensor squeeze(const Tensor& x, const Axes& axes) {
  Shape       shape(x.shape().size());
  std::size_t count;
  base::check(datamunge_nn_shape_squeeze(span(x.shape()), span(axes), shape.data(), &count));
  shape.resize(count);
  return reshape(x, shape);
}

Tensor transpose(const Tensor& x, const Axes& perm) {
  const auto rank = x.shape().size();
  Shape      shape(rank), strides(rank);
  Axes       inverse(rank);
  base::check(datamunge_nn_shape_transpose(
      span(x.shape()),
      x.strides().data(),
      span(perm),
      shape.data(),
      strides.data(),
      inverse.data()));
  Tensor out = make_view(nograd(x), std::move(shape), std::move(strides), x.offset());
  record("Transpose", {x}, {out}, [inverse = std::move(inverse)](const Grads& g, const Grads&) {
    return Grads{transpose(g[0], inverse)};
  });
  return out;
}

Tensor swapaxes(const Tensor& x, std::int64_t axis0, std::int64_t axis1) {
  Axes perm(x.shape().size());
  base::check(datamunge_nn_shape_swap_axes(perm.size(), axis0, axis1, perm.data()));
  return transpose(x, perm);
}

// ---- slicing ------------------------------------------------------------------------------------

Tensor slice(const Tensor& x, const Shape& begin, const Shape& size) {
  std::vector<AxisSlice> slices(x.shape().size());
  base::check(datamunge_nn_shape_slices(span(x.shape()), span(begin), span(size), slices.data()));
  return strided_view(x, slices);
}

Tensor slice_axis(
    const Tensor& x,
    std::int64_t  axis,
    std::int64_t  start,
    std::int64_t  stop,
    std::int64_t  step) {
  std::vector<AxisSlice> slices(x.shape().size());
  base::check(
      datamunge_nn_shape_slice_axis(span(x.shape()), axis, start, stop, step, slices.data()));
  return strided_view(x, slices);
}

Tensor strided_slice(const Tensor& x, const Shape& begin, const Shape& end, const Shape& strides) {
  std::vector<AxisSlice> slices(x.shape().size());
  base::check(datamunge_nn_shape_strided_slices(
      span(x.shape()), span(begin), span(end), span(strides), slices.data()));
  return strided_view(x, slices);
}

Tensor select(const Tensor& x, std::int64_t axis, std::int64_t index) {
  std::vector<AxisSlice> slices(x.shape().size());
  std::size_t            normalized;
  base::check(datamunge_nn_shape_select(span(x.shape()), axis, index, slices.data(), &normalized));
  return squeeze(strided_view(x, slices), {static_cast<std::int64_t>(normalized)});
}

// ---- concat / split / stack ---------------------------------------------------------------------

/// @brief Copy tensors into a common layout and record its split gradient.
Tensor concat(const std::vector<Tensor>& tensors, std::int64_t axis_in) {
  if (tensors.empty())
    throw std::invalid_argument("concat: no tensors");
  const std::int64_t axis               = axis_index(tensors.front(), axis_in, "concat");
  DType              dt                 = tensors[0].dtype();
  Shape              shape              = tensors[0].shape();
  shape[static_cast<std::size_t>(axis)] = 0;
  for (const auto& t : tensors) {
    base::check(datamunge_nn_shape_concat_extend(
        span(tensors.front().shape()),
        span(t.shape()),
        std::size_t(axis),
        &shape[std::size_t(axis)]));
    dt = promote_types(dt, t.dtype());
  }
  if (std::any_of(
          tensors.begin(), tensors.end(), [](const Tensor& t) { return detail::is_native(t); }))
    return detail::device_concat(tensors, axis, shape);
  std::vector<Tensor> inputs;
  for (const auto& t : tensors)
    inputs.push_back(as_dtype(t, dt));
  Tensor out = empty(shape, dt);
  Shape  sizes;
  {
    NoGradGuard  guard;
    std::int64_t at = 0;
    for (const auto& t : inputs) {
      const std::int64_t n                   = t.shape()[static_cast<std::size_t>(axis)];
      auto               slices              = full_slices(shape);
      slices[static_cast<std::size_t>(axis)] = {at, 1, n};
      Tensor target                          = strided_view_raw(out, slices);
      target.copy_(nograd(t));
      at += n;
      sizes.push_back(n);
    }
  }
  record("ConcatV2", inputs, {out}, [sizes, axis](const Grads& g, const Grads&) {
    return split(g[0], sizes, axis);
  });
  return out;
}

std::vector<Tensor> split(const Tensor& x, const Shape& sizes_in, std::int64_t axis_in) {
  const std::int64_t axis = axis_index(x, axis_in, "split");
  const std::int64_t n    = x.shape()[static_cast<std::size_t>(axis)];
  Shape              sizes(sizes_in.size()), starts(sizes_in.size());
  base::check(datamunge_nn_shape_split(n, span(sizes_in), sizes.data(), starts.data()));
  std::vector<Tensor> outs;
  outs.reserve(sizes.size());
  auto slices = full_slices(x.shape());
  for (std::size_t i = 0; i < sizes.size(); ++i) {
    slices[std::size_t(axis)] = {starts[i], 1, sizes[i]};
    outs.push_back(strided_view_raw(nograd(x), slices));
  }
  record(
      "Split", {x}, outs, [axis](const Grads& g, const Grads&) { return Grads{concat(g, axis)}; });
  return outs;
}

std::vector<Tensor> split(const Tensor& x, std::int64_t count, std::int64_t axis) {
  const std::int64_t n = x.shape()[static_cast<std::size_t>(axis_index(x, axis, "split"))];
  std::int64_t       length;
  base::check(datamunge_nn_shape_equal_split(n, count, &length));
  return split(x, Shape(static_cast<std::size_t>(count), length), axis);
}

/// @brief Expand each input before concatenating on the added axis.
Tensor stack(const std::vector<Tensor>& tensors, std::int64_t axis_in) {
  if (tensors.empty())
    throw std::invalid_argument("stack: no tensors");
  const std::int64_t  axis = axis_index(tensors.front(), axis_in, "stack", true);
  std::vector<Tensor> expanded;
  expanded.reserve(tensors.size());
  for (const auto& t : tensors) {
    base::check(datamunge_nn_shape_stack_match(span(tensors.front().shape()), span(t.shape())));
    expanded.push_back(expand_dims(t, axis));
  }
  return concat(expanded, axis);
}

/// @brief Split off one tensor per axis entry and squeeze the selected axis.
std::vector<Tensor> unstack(const Tensor& x, std::int64_t axis_in) {
  const std::int64_t  axis = axis_index(x, axis_in, "unstack");
  std::vector<Tensor> parts =
      split(x, Shape(static_cast<std::size_t>(x.shape()[static_cast<std::size_t>(axis)]), 1), axis);
  for (auto& p : parts)
    p = squeeze(p, {axis});
  return parts;
}

Tensor tile(const Tensor& x, const Shape& multiples) {
  const auto source = span(x.shape());
  Shape      expanded(2 * source.rank), broadcast(2 * source.rank), result(source.rank);
  base::check(datamunge_nn_shape_tile(
      source, span(multiples), expanded.data(), broadcast.data(), result.data()));
  return reshape(broadcast_to(reshape(x, expanded), broadcast), result);
}

Tensor repeat(const Tensor& x, std::int64_t repeats, std::int64_t axis) {
  const auto source = span(x.shape());
  Shape      expanded(source.rank + 1), broadcast(source.rank + 1), result(source.rank);
  base::check(datamunge_nn_shape_repeat(
      source, repeats, axis, expanded.data(), broadcast.data(), result.data()));
  return reshape(broadcast_to(reshape(x, expanded), broadcast), result);
}

// ---- pad / reverse
// --------------------------------------------------------------------------------

Tensor pad(
    const Tensor&                                             x,
    const std::vector<std::pair<std::int64_t, std::int64_t>>& paddings,
    PadMode                                                   mode,
    double                                                    value) {
  if (static_cast<std::int64_t>(paddings.size()) != x.dim())
    throw std::invalid_argument(
        "pad: need one (before, after) pair per axis of " + shape_str(x.shape()));
  for (const auto& p : paddings)
    base::check(datamunge_nn_shape_pad_axis(0, p.first, p.second, nullptr));

  if (mode == PadMode::Constant) {
    if (detail::is_native(x))
      return detail::device_pad_constant(x, paddings, value);
    Shape shape  = x.shape();
    auto  slices = full_slices(x.shape());
    for (std::size_t i = 0; i < paddings.size(); ++i) {
      base::check(
          datamunge_nn_shape_pad_axis(shape[i], paddings[i].first, paddings[i].second, &shape[i]));
      slices[i] = {paddings[i].first, 1, x.shape()[i]};
    }
    Tensor out = full(shape, value, x.dtype());
    {
      NoGradGuard guard;
      Tensor      interior = strided_view_raw(out, slices);
      interior.copy_(nograd(x));
    }
    record("Pad", {x}, {out}, [slices](const Grads& g, const Grads&) {
      return Grads{strided_view(g[0], slices)};
    });
    return out;
  }

  // Reflect (edge not repeated) and symmetric (edge repeated) as a gather per axis.
  Tensor out = x;
  for (std::size_t i = 0; i < paddings.size(); ++i) {
    const auto [before, after] = paddings[i];
    if (before == 0 && after == 0)
      continue;
    const std::int64_t n       = x.shape()[i];
    const bool         reflect = mode == PadMode::Reflect;
    std::size_t        count;
    base::check(datamunge_nn_shape_mirror_indices(n, before, after, reflect, nullptr, &count));
    std::vector<std::int64_t> index(count);
    base::check(datamunge_nn_shape_mirror_indices(n, before, after, reflect, index.data(), &count));
    out = gather(out, from_vector(index), static_cast<std::int64_t>(i));
  }
  return out;
}

Tensor reverse(const Tensor& x, const Axes& axes) {
  if (axes.empty())
    return x;
  std::vector<AxisSlice> slices(x.shape().size());
  base::check(datamunge_nn_shape_reverse(span(x.shape()), span(axes), slices.data()));
  return strided_view(x, slices);
}

} // namespace datamunge::nn
