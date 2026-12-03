#pragma once

#include <datamunge/base/bridge.hpp>
#include <datamunge/cv/nn.h>
#include <datamunge/image/image.hpp>
#include <datamunge/linalg/tensor.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace datamunge::cv {

namespace nn_detail {
/// @brief Takes the tensor a C call produced, throwing its error instead.
/// @param status The C call's result.
/// @param t The produced tensor (owned on success).
/// @return The owning C++ tensor.
[[nodiscard]] inline linalg::Tensor take(datamunge_status status, datamunge_linalg_Tensor* t) {
    base::check(status);
    return linalg::Tensor(t);
}
} // namespace nn_detail

/// @brief @p img as a [channels, height, width] Tensor with values normalized to [0, 1] --
///        the bridge between the image module and this basic neural-network inference
///        scaffolding (forward-pass building blocks only: no training, no autograd wiring, no
///        pretrained weights -- callers supply their own kernel/bias tensors).
[[nodiscard]] inline linalg::Tensor image_to_tensor(const image::Image& img) {
    datamunge_linalg_Tensor* t = nullptr;
    const auto s = datamunge_cv_image_to_tensor(img.data().data(), img.width(), img.height(), static_cast<int>(img.mode()), &t);
    return nn_detail::take(s, t);
}

[[nodiscard]] inline linalg::Tensor relu(const linalg::Tensor& input) {
    datamunge_linalg_Tensor* t = nullptr;
    const auto s = datamunge_cv_relu(input.c_handle(), &t);
    return nn_detail::take(s, t);
}

[[nodiscard]] inline linalg::Tensor sigmoid(const linalg::Tensor& input) {
    datamunge_linalg_Tensor* t = nullptr;
    const auto s = datamunge_cv_sigmoid(input.c_handle(), &t);
    return nn_detail::take(s, t);
}

/// @brief Numerically-stable softmax (subtract the max before exponentiating) over a 1D
///        tensor. Throws std::invalid_argument for any other rank -- flatten a multi-
///        dimensional activation first if needed.
[[nodiscard]] inline linalg::Tensor softmax(const linalg::Tensor& input) {
    datamunge_linalg_Tensor* t = nullptr;
    const auto s = datamunge_cv_softmax(input.c_handle(), &t);
    return nn_detail::take(s, t);
}

/// @brief 2D convolution ("valid"/"same" via explicit @p padding) over a single [C_in, H, W]
///        input (no batch dimension -- run in a loop over a batch if needed) with a [C_out,
///        C_in, KH, KW] kernel and a [C_out] bias, producing a [C_out, H_out, W_out] output.
///        Direct nested-loop implementation (no im2col/FFT speedup) -- this is inference
///        SCAFFOLDING (matching the explicitly-scoped ask: forward pass only, no training, no
///        pretrained weights bundled), not a performance-tuned engine.
[[nodiscard]] inline linalg::Tensor conv2d(const linalg::Tensor& input, const linalg::Tensor& kernel, const linalg::Tensor& bias,
                                            int stride = 1, int padding = 0) {
    datamunge_linalg_Tensor* t = nullptr;
    const auto s = datamunge_cv_conv2d(input.c_handle(), kernel.c_handle(), bias.c_handle(), stride, padding, &t);
    return nn_detail::take(s, t);
}

enum class PoolMode { Max, Average };

namespace detail {
[[nodiscard]] inline linalg::Tensor pool2d(const linalg::Tensor& input, int pool_size, int stride, PoolMode mode) {
    datamunge_linalg_Tensor* t = nullptr;
    const auto s = datamunge_cv_pool2d(input.c_handle(), pool_size, stride,
                                       mode == PoolMode::Max ? DATAMUNGE_CV_POOL_MAX : DATAMUNGE_CV_POOL_AVERAGE, &t);
    return nn_detail::take(s, t);
}
} // namespace detail

/// @brief Max pooling over a [C, H, W] tensor: each output pixel is the max of a @p pool_size
///        x @p pool_size window. @p stride <= 0 defaults to @p pool_size (non-overlapping
///        windows, the typical CNN pooling configuration).
[[nodiscard]] inline linalg::Tensor max_pool2d(const linalg::Tensor& input, int pool_size, int stride = -1) {
    return detail::pool2d(input, pool_size, stride, PoolMode::Max);
}

/// @brief Average pooling over a [C, H, W] tensor: each output pixel is the mean of a @p
///        pool_size x @p pool_size window. @p stride <= 0 defaults to @p pool_size.
[[nodiscard]] inline linalg::Tensor avg_pool2d(const linalg::Tensor& input, int pool_size, int stride = -1) {
    return detail::pool2d(input, pool_size, stride, PoolMode::Average);
}

} // namespace datamunge::cv
