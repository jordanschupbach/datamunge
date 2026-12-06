/** @file device_ops.h
 *  @brief Private CUDA inference operations over packed device buffer views. C++: device_ops.hpp.
 */
#ifndef DATAMUNGE_NN_DEVICE_OPS_H
#define DATAMUNGE_NN_DEVICE_OPS_H

#include <datamunge/compute/context.h>
#include <datamunge/nn/dtype.h>
#include <stdbool.h>

DATAMUNGE_C_BEGIN

/** @brief One retained CUDA context and its lazily compiled inference kernels. */
typedef struct datamunge_nn_DeviceKernels datamunge_nn_DeviceKernels;

/** @brief Retain a CUDA context and set up an initially empty, synchronized cache. */
DATAMUNGE_C_API datamunge_status datamunge_nn_DeviceKernels_create(
    datamunge_compute_Context*   context,
    datamunge_nn_DeviceKernels** out);
/** @brief Release the compiled programs and context once no calls are using the cache. */
DATAMUNGE_C_API void datamunge_nn_DeviceKernels_free(datamunge_nn_DeviceKernels* kernels);

/** @brief Resolved NHWC convolution geometry, with HWIO filter and one group. */
typedef struct datamunge_nn_DeviceConvGeometry {
  int64_t n;      /**< Batch size. */
  int64_t h;      /**< Input height. */
  int64_t w;      /**< Input width. */
  int64_t c;      /**< Input channels. */
  int64_t kh;     /**< Filter height. */
  int64_t kw;     /**< Filter width. */
  int64_t o;      /**< Output channels. */
  int64_t oh;     /**< Output height. */
  int64_t ow;     /**< Output width. */
  int64_t sh;     /**< Vertical stride. */
  int64_t sw;     /**< Horizontal stride. */
  int64_t dh;     /**< Vertical dilation. */
  int64_t dw;     /**< Horizontal dilation. */
  int64_t pt;     /**< Top padding. */
  int64_t pl;     /**< Left padding. */
  int64_t groups; /**< Channel groups, which must be one. */
} datamunge_nn_DeviceConvGeometry;

/** @brief Resolved NHWC maximum pooling geometry. */
typedef struct datamunge_nn_DevicePoolGeometry {
  int64_t n;  /**< Batch size. */
  int64_t h;  /**< Input height. */
  int64_t w;  /**< Input width. */
  int64_t c;  /**< Channels shared by input and output. */
  int64_t kh; /**< Window height. */
  int64_t kw; /**< Window width. */
  int64_t sh; /**< Vertical stride. */
  int64_t sw; /**< Horizontal stride. */
  int64_t oh; /**< Output height. */
  int64_t ow; /**< Output width. */
  int64_t pt; /**< Top padding. */
  int64_t pl; /**< Left padding. */
} datamunge_nn_DevicePoolGeometry;

/** @brief Packed concatenation layout, treating the tensor as a row-major matrix. */
typedef struct datamunge_nn_DeviceConcatLayout {
  uint64_t outer;   /**< Number of rows, product of axes before the concatenation axis. */
  uint64_t inner;   /**< Elements per lane, product of subsequent axes. */
  uint64_t out_row; /**< Output elements per row. */
} datamunge_nn_DeviceConcatLayout;

/** @brief Test whether convolution can use the original input directly as the GEMM left operand. */
DATAMUNGE_C_API bool datamunge_nn_device_conv_pointwise(datamunge_nn_DeviceConvGeometry geometry);

/** @brief Add a packed tensor and a trailing broadcast operand. */
DATAMUNGE_C_API datamunge_status datamunge_nn_device_add(
    datamunge_nn_DeviceKernels* kernels,
    int                         dtype,
    datamunge_compute_Buffer    out,
    datamunge_compute_Buffer    input,
    datamunge_compute_Buffer    broadcast);
/** @brief Apply ReLU, mapping NaN to zero. */
DATAMUNGE_C_API datamunge_status datamunge_nn_device_relu(
    datamunge_nn_DeviceKernels* kernels,
    int                         dtype,
    datamunge_compute_Buffer    out,
    datamunge_compute_Buffer    input);
/** @brief Execute packed NHWC convolution with bounded im2col workspace.
 *  Pointwise convolutions accept a null kernel cache and use the context's GEMM directly. */
DATAMUNGE_C_API datamunge_status datamunge_nn_device_conv2d(
    datamunge_compute_Context*      context,
    datamunge_nn_DeviceKernels*     kernels,
    int                             dtype,
    datamunge_compute_Buffer        out,
    datamunge_compute_Buffer        input,
    datamunge_compute_Buffer        filter,
    datamunge_nn_DeviceConvGeometry geometry);
/** @brief Apply inference batch normalization using one coefficient per channel. */
DATAMUNGE_C_API datamunge_status datamunge_nn_device_batch_norm(
    datamunge_nn_DeviceKernels* kernels,
    int                         dtype,
    datamunge_compute_Buffer    out,
    datamunge_compute_Buffer    input,
    datamunge_compute_Buffer    gamma,
    datamunge_compute_Buffer    beta,
    datamunge_compute_Buffer    mean,
    datamunge_compute_Buffer    variance,
    uint64_t                    channels,
    double                      epsilon);
/** @brief Average all spatial positions per image and channel. */
DATAMUNGE_C_API datamunge_status datamunge_nn_device_global_average(
    datamunge_nn_DeviceKernels* kernels,
    int                         dtype,
    datamunge_compute_Buffer    out,
    datamunge_compute_Buffer    input,
    uint64_t                    height,
    uint64_t                    width,
    uint64_t                    channels);
/** @brief Calculate the matrix dimensions used to concatenate packed tensors. */
DATAMUNGE_C_API datamunge_status datamunge_nn_device_concat_layout(
    const int64_t*                   shape,
    size_t                           rank,
    size_t                           axis,
    datamunge_nn_DeviceConcatLayout* out);
/** @brief Copy one packed concatenation operand into a band of the output. */
DATAMUNGE_C_API datamunge_status datamunge_nn_device_concat_copy(
    datamunge_nn_DeviceKernels*     kernels,
    int                             dtype,
    datamunge_compute_Buffer        out,
    datamunge_compute_Buffer        input,
    datamunge_nn_DeviceConcatLayout layout,
    uint64_t                        axis_size,
    uint64_t                        offset);
/** @brief Resolve the shape of a rank-zero through rank-four padded input. */
DATAMUNGE_C_API datamunge_status datamunge_nn_device_pad_shape(
    const int64_t* shape,
    size_t         rank,
    const int64_t* before,
    const int64_t* after,
    int64_t*       out_shape);
/** @brief Apply constant padding to packed input using the resolved shapes. */
DATAMUNGE_C_API datamunge_status datamunge_nn_device_pad_constant(
    datamunge_nn_DeviceKernels* kernels,
    int                         dtype,
    datamunge_compute_Buffer    out,
    datamunge_compute_Buffer    input,
    const int64_t*              shape,
    const int64_t*              out_shape,
    const int64_t*              before,
    size_t                      rank,
    double                      value);
/** @brief Apply NHWC max pooling with resolved padding and window dimensions. */
DATAMUNGE_C_API datamunge_status datamunge_nn_device_max_pool(
    datamunge_nn_DeviceKernels*     kernels,
    int                             dtype,
    datamunge_compute_Buffer        out,
    datamunge_compute_Buffer        input,
    datamunge_nn_DevicePoolGeometry geometry);

DATAMUNGE_C_END
#endif
