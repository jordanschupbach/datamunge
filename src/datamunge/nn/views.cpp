/// @file views.cpp
/// @brief view_strides(), can_view(), sliding_window(), may_share_memory() and storage_bytes().

#include "datamunge/nn/views.hpp"

#include <datamunge/base/bridge.hpp>
#include <datamunge/nn/shape.h>
#include <datamunge/nn/views.h>
#include "dtype_impl.h"

#include "detail.hpp"
#include "views_impl.h"

namespace datamunge::nn {

using detail::make_view;
using detail::nograd;

std::optional<Shape> view_strides(const Shape& shape, const Shape& strides, const Shape& new_shape) {
    if (shape.size() != strides.size()) throw std::invalid_argument("view_strides: shape and strides differ in rank");
    Shape out(new_shape.size());
    bool compatible;
    const auto status = datamunge_nn_view_strides(
        shape.data(), strides.data(), shape.size(), new_shape.data(), new_shape.size(), out.data(), &compatible);
    if (status == DATAMUNGE_LENGTH_ERROR)
        throw std::invalid_argument("view_strides: cannot view " + shape_str(shape) + " as " + shape_str(new_shape));
    if (status == DATAMUNGE_INVALID_ARGUMENT) {
        // Attach the same shape to validation errors as shape_numel().
        (void)shape_numel(shape);
        (void)shape_numel(new_shape);
    }
    if (status != DATAMUNGE_OK)
        base::check(status);
    if (!compatible)
        return std::nullopt;
    return out;
}

bool can_view(const Tensor& x, const Shape& new_shape) {
    return view_strides(x.shape(), x.strides(), new_shape).has_value();
}

/// @brief Helpers private to this file.
namespace {

/// @brief Borrow the geometry of a tensor's backing storage.
datamunge_nn_HostLayout layout_of(const Tensor& tensor) {
    return {tensor.impl()->storage->nbytes, tensor.strides().data(), tensor.offset()};
}

/// @brief zeros(shape) with each window of @p g added back where it came from (the gradient of sliding_window()).
/// @param g  Gradient of the window view.
/// @param shape  Input shape.
/// @param axis  Normalised axis.
/// @param size  Window length.
/// @param step  Window step.
/// @return The input gradient; differentiable, with sliding_window() as its own gradient.
Tensor window_sum(const Tensor& g, const Shape& shape, std::int64_t axis, std::int64_t size, std::int64_t step) {
    Tensor out = zeros(shape, g.dtype());
    if (g.device().backend != compute::Backend::CPU)
        throw std::logic_error("add: native numerical kernels are implemented for CUDA only");
    auto& output = out.impl()->storage->bytes;
    const auto status = datamunge_nn_window_sum(
        g.impl()->storage->bytes.host_data(), layout_of(g), output.host_data(), output.size(),
        static_cast<int>(g.dtype()), shape.data(), shape.size(), static_cast<std::size_t>(axis), size, step);
    if (status != DATAMUNGE_OK)
        base::check(status);
    out.impl()->storage->version += static_cast<std::uint64_t>(size);
    record("SlidingWindowGrad", {g}, {out}, [axis, size, step](const std::vector<Tensor>& gg, const std::vector<Tensor>&) {
        return std::vector<Tensor>{sliding_window(gg[0], axis, size, step)};
    });
    return out;
}

}  // namespace

Tensor sliding_window(const Tensor& x, std::int64_t axis_in, std::int64_t size, std::int64_t step) {
    const std::int64_t axis = detail::normalize_axis(axis_in, x.dim(), "sliding_window");
    const std::int64_t n    = x.shape()[static_cast<std::size_t>(axis)];
    if (size < 1 || size > n)
        throw std::invalid_argument("sliding_window: size " + std::to_string(size) + " outside [1, " + std::to_string(n) + "]");
    if (step < 1) throw std::invalid_argument("sliding_window: step must be at least 1");
    const Shape shape = x.shape();
    Shape windows(shape.size() + 1), strides(shape.size() + 1);
    const auto status = datamunge_nn_window_layout(
        shape.data(), x.strides().data(), shape.size(), static_cast<std::size_t>(axis),
        size, step, windows.data(), strides.data());
    if (status != DATAMUNGE_OK)
        base::check(status);
    Tensor out = make_view(nograd(x), std::move(windows), std::move(strides), x.offset());
    record("SlidingWindow", {x}, {out}, [shape, axis, size, step](const std::vector<Tensor>& g, const std::vector<Tensor>&) {
        return std::vector<Tensor>{window_sum(g[0], shape, axis, size, step)};
    });
    return out;
}

bool may_share_memory(const Tensor& a, const Tensor& b) {
    if (!a.defined() || !b.defined() || a.impl()->storage != b.impl()->storage)
        return false;
    auto interval = [](const Tensor& tensor, std::size_t* first, std::size_t* end) {
        const auto& impl = *tensor.impl();
        return datamunge_nn_view_range_inline(
            impl.shape.data(), impl.strides.data(), impl.shape.size(), datamunge_nn_dtype_size_inline(static_cast<int>(impl.dtype)),
            impl.offset, first, end);
    };
    std::size_t alo, ahi, blo, bhi;
    return interval(a, &alo, &ahi) && interval(b, &blo, &bhi) && alo < bhi && blo < ahi;
}

std::size_t storage_bytes(const Tensor& x) {
    if (!x.defined()) throw std::logic_error("storage_bytes: undefined tensor");
    return x.impl()->storage->nbytes;
}

}  // namespace datamunge::nn
