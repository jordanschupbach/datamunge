/** @file nn.h
 *  @brief Small CNN building blocks on datamunge_linalg_Tensor: image to [C,H,W] tensor,
 *         ReLU/sigmoid/softmax, direct 2-D cross-correlation and max/average pooling.
 *
 *  Numeric inputs may be float64 or bool tensors (bool reads as 0/1); string tensors fail as in
 *  datamunge_linalg_Tensor_at(). Every result is a new float64 tensor the caller releases with
 *  datamunge_linalg_Tensor_free().
 *
 *  C++: datamunge/cv/nn.hpp wraps this API (datamunge::cv::image_to_tensor, relu, sigmoid,
 *  softmax, conv2d, max_pool2d, avg_pool2d).
 */
#ifndef DATAMUNGE_CV_NN_H
#define DATAMUNGE_CV_NN_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/linalg/tensor.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Pooling reduction. */
typedef enum datamunge_cv_PoolMode {
  DATAMUNGE_CV_POOL_MAX = 0,    /**< Window maximum. */
  DATAMUNGE_CV_POOL_AVERAGE = 1 /**< Window mean. */
} datamunge_cv_PoolMode;

/** @brief [C, H, W] tensor of an image's bytes scaled by 1/255.
 *
 *  Channel c of a pixel is field c of its expanded RGBA form (datamunge_image_get_pixel()), for
 *  c < channel count of @p mode.
 *  @param data Image bytes (row-major, interleaved).
 *  @param width Columns.
 *  @param height Rows.
 *  @param mode A datamunge_image_ImageMode value.
 *  @param[out] out The tensor.
 *  @return DATAMUNGE_OK; the errors of datamunge_image_get_pixel(); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_cv_image_to_tensor(const uint8_t* data, int width, int height, int mode,
                                                              datamunge_linalg_Tensor** out);

/** @brief max(x, 0) elementwise (x > 0 ? x : 0).
 *  @param input Numeric tensor.  @param[out] out The result.
 *  @return As datamunge_linalg_Tensor_apply(). */
DATAMUNGE_C_API datamunge_status datamunge_cv_relu(const datamunge_linalg_Tensor* input, datamunge_linalg_Tensor** out);

/** @brief 1 / (1 + exp(-x)) elementwise.
 *  @param input Numeric tensor.  @param[out] out The result.
 *  @return As datamunge_linalg_Tensor_apply(). */
DATAMUNGE_C_API datamunge_status datamunge_cv_sigmoid(const datamunge_linalg_Tensor* input,
                                                      datamunge_linalg_Tensor** out);

/** @brief Max-shifted softmax of a 1-D tensor.
 *  @param input 1-D numeric tensor.  @param[out] out The probabilities.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("softmax: expected a 1D tensor (flatten() first)",
 *          and the empty-tensor error of the MAX reduction); DATAMUNGE_LOGIC_ERROR for a string tensor;
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_cv_softmax(const datamunge_linalg_Tensor* input,
                                                      datamunge_linalg_Tensor** out);

/** @brief Direct 2-D cross-correlation plus bias: input [C_in,H,W], kernel [C_out,C_in,KH,KW],
 *         bias [C_out]; zero padding of @p padding cells on each side.
 *  @param input Input tensor.
 *  @param kernel Kernel tensor.
 *  @param bias Bias tensor.
 *  @param stride Positive stride.
 *  @param padding Padding (applied in size_t arithmetic, as the C++ original).
 *  @param[out] out [C_out, H_out, W_out] result.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("conv2d: expected input [C_in,H,W], kernel
 *          [C_out,C_in,KH,KW], bias [C_out]", "conv2d: stride must be positive", "conv2d: kernel's C_in
 *          dimension must match the input's channel count", "conv2d: bias length must match the kernel's
 *          C_out dimension", "conv2d: kernel is larger than the (padded) input"); DATAMUNGE_LENGTH_ERROR
 *          ("conv2d: output too large", when a negative padding wraps the padded size); element access
 *          errors; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_cv_conv2d(const datamunge_linalg_Tensor* input,
                                                     const datamunge_linalg_Tensor* kernel,
                                                     const datamunge_linalg_Tensor* bias, int stride, int padding,
                                                     datamunge_linalg_Tensor** out);

/** @brief Square-window pooling of [C,H,W].
 *  @param input Input tensor.
 *  @param pool_size Positive window side.
 *  @param stride Stride (below 1 means @p pool_size, non-overlapping windows).
 *  @param mode Max or average.
 *  @param[out] out [C, H_out, W_out] result.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("pool2d: expected input [C,H,W]",
 *          "pool2d: pool_size must be positive", "pool2d: pool_size is larger than the input");
 *          element access errors; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_cv_pool2d(const datamunge_linalg_Tensor* input, int pool_size, int stride,
                                                     datamunge_cv_PoolMode mode, datamunge_linalg_Tensor** out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_CV_NN_H */
