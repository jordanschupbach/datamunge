/** @file conv.h
 *  @brief Channels-last geometry, CPU convolution and pooling. */

#ifndef DATAMUNGE_NN_CONV_H
#define DATAMUNGE_NN_CONV_H

#include <datamunge/nn/dtype.h>
#include <datamunge/nn/shape.h>

DATAMUNGE_C_BEGIN

/** @brief Padding conventions for convolution and pooling. */
typedef enum datamunge_nn_ConvPadding {
  DATAMUNGE_NN_CONV_SAME,    /**< Divide the input length by stride, rounding up. */
  DATAMUNGE_NN_CONV_VALID,   /**< Use only windows wholly within the input. */
  DATAMUNGE_NN_CONV_EXPLICIT /**< Use the caller's before and after padding. */
} datamunge_nn_ConvPadding;

/** @brief Borrowed options in spatial-axis order (H, W or D, H, W). */
typedef struct datamunge_nn_ConvOptions {
  const int64_t*           strides;   /**< One positive stride per spatial axis. */
  const int64_t*           dilations; /**< One positive dilation per spatial axis. */
  const int64_t*           padding;   /**< Before/after pairs, used for explicit padding. */
  int64_t                  groups;    /**< Positive number of channel groups. */
  datamunge_nn_ConvPadding mode;      /**< Spatial padding convention. */
} datamunge_nn_ConvOptions;

/** @brief Output extent and leading padding along one axis. */
typedef struct datamunge_nn_ConvAxis {
  int64_t out;        /**< Output positions. */
  int64_t pad_before; /**< Padding before the input. */
} datamunge_nn_ConvAxis;

/** @brief Channels-last convolution or pooling plan. Depth values are one for 2-D lengths and zero
 * for front padding. */
typedef struct datamunge_nn_ConvGeometry {
  int64_t n;         /**< Batch size. */
  int64_t d;         /**< Input depth. */
  int64_t h;         /**< Input height. */
  int64_t w;         /**< Input width. */
  int64_t c;         /**< Input channels. */
  int64_t kd;        /**< Kernel depth. */
  int64_t kh;        /**< Kernel height. */
  int64_t kw;        /**< Kernel width. */
  int64_t o;         /**< Output channels. */
  int64_t od;        /**< Output depth. */
  int64_t oh;        /**< Output height. */
  int64_t ow;        /**< Output width. */
  int64_t sd;        /**< Depth stride. */
  int64_t sh;        /**< Height stride. */
  int64_t sw;        /**< Width stride. */
  int64_t dd;        /**< Depth dilation. */
  int64_t dh;        /**< Height dilation. */
  int64_t dw;        /**< Width dilation. */
  int64_t pf;        /**< Front padding. */
  int64_t pt;        /**< Top padding. */
  int64_t pl;        /**< Left padding. */
  int64_t groups;    /**< Independent channel groups. */
  int64_t cg;        /**< Input channels per group. */
  int64_t og;        /**< Output channels per group. */
  int64_t columns;   /**< Flattened patch length per group. */
  int64_t planes;    /**< Batch size times output depth. */
  int64_t rows;      /**< Positions per output plane. */
  int64_t pixels;    /**< Spatial positions per input example. */
  bool    pointwise; /**< Whether convolution reduces to a matrix product over pixels. */
} datamunge_nn_ConvGeometry;

/** @brief Plan one forward cross-correlation axis.
 *  @param input Nonnegative input extent.
 *  @param kernel Nonnegative kernel extent before dilation.
 *  @param stride Positive step between windows.
 *  @param dilation Positive step between kernel elements.
 *  @param mode Padding convention.
 *  @param before Explicit padding before the input, signed.
 *  @param after Explicit padding after the input, signed.
 *  @param out Receives the plan on success.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, or DATAMUNGE_OVERFLOW.
 *  @par Example
 *  @code{.c}
 *  datamunge_nn_ConvAxis axis;
 *  datamunge_nn_conv_axis(7, 3, 2, 1, DATAMUNGE_NN_CONV_SAME, 0, 0, &axis);
 *  // axis.out is 4 and axis.pad_before is 1.
 *  @endcode */
DATAMUNGE_C_API datamunge_status datamunge_nn_conv_axis(
    int64_t                  input,
    int64_t                  kernel,
    int64_t                  stride,
    int64_t                  dilation,
    datamunge_nn_ConvPadding mode,
    int64_t                  before,
    int64_t                  after,
    datamunge_nn_ConvAxis*   out);

/** @brief Validate shapes and plan channels-last grouped convolution.
 *  @param input Shape [N,H,W,C] or [N,D,H,W,C].
 *  @param filter Shape [KH,KW,C/groups,O] or [KD,KH,KW,C/groups,O].
 *  @param axes Number of spatial axes, two or three.
 *  @param options Options with arrays of length axes, or twice axes for padding.
 *  @param operation Operation name for error messages.
 *  @param out Destination plan, written only on success.
 *  @return DATAMUNGE_OK or an invalid argument, overflow, or allocation error.
 *  @par Example
 *  @code{.c}
 *  const int64_t input[] = {1, 7, 7, 2}, filter[] = {3, 3, 2, 4}, unit[] = {1, 1};
 *  const datamunge_nn_ConvOptions options = {unit, unit, NULL, 1, DATAMUNGE_NN_CONV_SAME};
 *  datamunge_nn_ConvGeometry plan;
 *  datamunge_nn_conv_geometry((datamunge_nn_ShapeSpan){input, 4},
 *      (datamunge_nn_ShapeSpan){filter, 4}, 2, options, "conv2d", &plan);
 *  // plan.oh is 7 and plan.o is 4.
 *  @endcode */
DATAMUNGE_C_API datamunge_status datamunge_nn_conv_geometry(
    datamunge_nn_ShapeSpan     input,
    datamunge_nn_ShapeSpan     filter,
    size_t                     axes,
    datamunge_nn_ConvOptions   options,
    const char*                operation,
    datamunge_nn_ConvGeometry* out);

/** @brief Validate and plan channels-last pooling windows.
 *  @param input Shape [N,H,W,C] or [N,D,H,W,C].
 *  @param window Positive window extents in spatial-axis order.
 *  @param strides Positive strides in spatial-axis order.
 *  @param axes Number of spatial axes, two or three.
 *  @param mode Same or valid padding.
 *  @param operation Operation name for error messages.
 *  @param out Destination plan, written only on success.
 *  @return DATAMUNGE_OK or an invalid argument, overflow, or allocation error.
 *  @par Example
 *  @code{.c}
 *  const int64_t input[] = {1, 6, 8, 2}, pair[] = {2, 2};
 *  datamunge_nn_ConvGeometry plan;
 *  datamunge_nn_pool_geometry((datamunge_nn_ShapeSpan){input, 4},
 *      pair, pair, 2, DATAMUNGE_NN_CONV_VALID, "average_pool", &plan);
 *  // plan.oh is 3, plan.ow is 4, and plan.o is 2.
 *  @endcode */
DATAMUNGE_C_API datamunge_status datamunge_nn_pool_geometry(
    datamunge_nn_ShapeSpan     input,
    const int64_t*             window,
    const int64_t*             strides,
    size_t                     axes,
    datamunge_nn_ConvPadding   mode,
    const char*                operation,
    datamunge_nn_ConvGeometry* out);

/** @brief Average pooling with a planned channels-last window, or its input adjoint.
 *
 *  Windows are divided by their in-bounds area or volume. The adjoint first
 *  clears the destination and then accumulates contributions in a fixed order.
 *  @param plan Geometry returned by datamunge_nn_pool_geometry.
 *  @param axes Number of spatial axes, two or three, used to build the plan.
 *  @param dtype DATAMUNGE_NN_FLOAT32 or DATAMUNGE_NN_FLOAT64.
 *  @param backward True to compute the adjoint.
 *  @param source Dense input in forward mode, or dense output gradient in backward mode.
 *  @param destination Dense output in forward mode, or dense input gradient in backward mode.
 *         The two buffers must be disjoint, and either can be NULL if empty.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_OVERFLOW, or a worker error.
 *  @par Example
 *  @code{.c}
 *  const int64_t shape[] = {1, 1, 3, 1}, window[] = {1, 2}, strides[] = {1, 1};
 *  const float input[] = {2, 4, 9};
 *  datamunge_nn_ConvGeometry plan;
 *  float output[2];
 *  if (datamunge_nn_pool_geometry((datamunge_nn_ShapeSpan){shape, 4}, window,
 *          strides, 2, DATAMUNGE_NN_CONV_VALID, "avg_pool2d", &plan) == DATAMUNGE_OK)
 *    datamunge_nn_avg_pool_cpu(&plan, 2, DATAMUNGE_NN_FLOAT32, false, input, output);
 *  // output is {3, 6.5} on success.
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_nn_avg_pool_cpu(
    const datamunge_nn_ConvGeometry* plan,
    size_t                           axes,
    int                              dtype,
    bool                             backward,
    const void*                      source,
    void*                            destination);

/** @brief Max-pool dense channels-last values and save each winning input position.
 *
 *  Ties retain the first in-bounds tap in spatial order. The first tap also
 *  wins if it is NaN. A later NaN never replaces the saved value.
 *  @param plan Geometry returned by datamunge_nn_pool_geometry.
 *  @param axes Number of spatial axes, two or three.
 *  @param dtype DATAMUNGE_NN_FLOAT32 or DATAMUNGE_NN_FLOAT64.
 *  @param input Dense image or volume.
 *  @param output Dense pooled values.
 *  @param argmax Optional global flat input indices including batch and channel.
 *  @param taps Optional 2-D row-major window positions for windows with fewer
 *         than 255 taps. Supply either argmax or taps for a nonempty output.
 *         All buffers are disjoint.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_OVERFLOW, or a worker error.
 *  @par Example
 *  @code{.c}
 *  const int64_t shape[] = {1, 1, 3, 1}, window[] = {1, 2}, stride[] = {1, 1};
 *  const float image[] = {3, 1, 4};
 *  datamunge_nn_ConvGeometry plan;
 *  float output[2];
 *  int64_t index[2];
 *  if (datamunge_nn_pool_geometry((datamunge_nn_ShapeSpan){shape, 4}, window,
 *          stride, 2, DATAMUNGE_NN_CONV_VALID, "max_pool2d", &plan) == DATAMUNGE_OK)
 *    datamunge_nn_max_pool_cpu(&plan, 2, DATAMUNGE_NN_FLOAT32, image, output, index, NULL);
 *  // output is {3, 4}, with index {0, 2}.
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_nn_max_pool_cpu(
    const datamunge_nn_ConvGeometry* plan,
    size_t                           axes,
    int                              dtype,
    const void*                      input,
    void*                            output,
    int64_t*                         argmax,
    uint8_t*                         taps);

/** @brief Route gradients between pooled and dense elements using saved global indices.
 *
 *  Scatter clears its destination and adds duplicate contributions in input
 *  order. The sentinel -1 skips a scatter contribution and gives zero on gather.
 *  @param batch Number of images.
 *  @param image_elements Dense elements per image.
 *  @param pooled_elements Pooled elements per image.
 *  @param dtype DATAMUNGE_NN_FLOAT32 or DATAMUNGE_NN_FLOAT64.
 *  @param gather True for dense-to-pooled gather, false for pooled-to-dense scatter.
 *  @param argmax One global input index per pooled element. Each index must
 *         refer to its own image or be -1.
 *  @param source Dense source values for the selected direction.
 *  @param destination Dense destination values, disjoint from the inputs.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_OVERFLOW, or a worker error.
 *  @par Example
 *  @code{.c}
 *  const int64_t index[] = {1, 1};
 *  const float seed[] = {3, 4};
 *  float gradient[3];
 *  datamunge_nn_max_pool_route_cpu(1, 3, 2, DATAMUNGE_NN_FLOAT32, false, index, seed, gradient);
 *  // gradient is {0, 7, 0}.
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_nn_max_pool_route_cpu(
    int64_t        batch,
    int64_t        image_elements,
    int64_t        pooled_elements,
    int            dtype,
    bool           gather,
    const int64_t* argmax,
    const void*    source,
    void*          destination);

/** @brief Scatter a 2-D max-pooling gradient using its compact saved taps.
 *  @param plan Geometry used by datamunge_nn_max_pool_cpu with compact taps.
 *  @param dtype DATAMUNGE_NN_FLOAT32 or DATAMUNGE_NN_FLOAT64.
 *  @param taps Saved compact window positions, disjoint from the other buffers.
 *  @param gradient Dense pooled gradient.
 *  @param destination Dense input gradient, disjoint from the source.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_OVERFLOW, or a worker error.
 *  @par Example
 *  @code{.c}
 *  // For the example window in datamunge_nn_max_pool_cpu, compact taps are {0, 1}.
 *  const uint8_t taps[] = {0, 1};
 *  const float grad[] = {2, 7};
 *  float dx[3];
 *  datamunge_nn_max_pool_tap_grad_cpu(&plan, DATAMUNGE_NN_FLOAT32, taps, grad, dx);
 *  // dx is {2, 0, 7}.
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_nn_max_pool_tap_grad_cpu(
    const datamunge_nn_ConvGeometry* plan,
    int                              dtype,
    const uint8_t*                   taps,
    const void*                      gradient,
    void*                            destination);

/** @brief Validate max-unpooling indices and convert image-local indices to global.
 *  @param shape Dense unpooled shape [N,H,W,C].
 *  @param count Total number of pooled elements, divisible by N for a nonempty buffer.
 *  @param global True when indices already include their batch offsets.
 *  @param argmax Dense indices to validate. The buffer is updated in place on success.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, or DATAMUNGE_OVERFLOW.
 *  @par Example
 *  @code{.c}
 *  const int64_t shape[] = {2, 1, 3, 1};
 *  int64_t index[] = {1, 2};
 *  datamunge_nn_max_unpool_indices((datamunge_nn_ShapeSpan){shape, 4}, 2, false, index);
 *  // index is {1, 5}. Pass it to datamunge_nn_max_pool_route_cpu with gather=false.
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_nn_max_unpool_indices(
    datamunge_nn_ShapeSpan shape,
    int64_t                count,
    bool                   global,
    int64_t*               argmax);

/** @brief Train batch normalization over the rows of a dense channels-last matrix.
 *
 *  Forward normalization uses the population variance. The variance output is
 *  unbiased when rows exceeds one. Empty batches have zero mean and variance.
 *  All nonempty buffers contain the selected floating dtype and are disjoint.
 *  @param rows Number of examples after flattening the leading dimensions.
 *  @param channels Last-axis length.
 *  @param dtype DATAMUNGE_NN_FLOAT32 or DATAMUNGE_NN_FLOAT64.
 *  @param epsilon Added to the population variance before taking the square root.
 *  @param input Dense [rows, channels] input.
 *  @param gamma Scale per channel.
 *  @param beta Offset per channel.
 *  @param output Dense normalized and affine-transformed result.
 *  @param mean Saved per-channel mean.
 *  @param variance Per-channel variance for updating the running statistics.
 *  @param inv_std Saved inverse standard deviation for the training adjoint.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_OVERFLOW, or an allocation or worker
 * error.
 *  @par Example
 *  @code{.c}
 *  const double x[] = {1, 3}, gamma = 2, beta = 1;
 *  double y[2], mean, variance, inv_std;
 *  datamunge_nn_batch_norm_train_cpu(2, 1, DATAMUNGE_NN_FLOAT64, 0,
 *      x, &gamma, &beta, y, &mean, &variance, &inv_std);
 *  // y is {-1, 3}, mean is 2, variance is 2, and inv_std is 1.
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_nn_batch_norm_train_cpu(
    int64_t     rows,
    int64_t     channels,
    int         dtype,
    double      epsilon,
    const void* input,
    const void* gamma,
    const void* beta,
    void*       output,
    void*       mean,
    void*       variance,
    void*       inv_std);

/** @brief Compute the adjoints of the training output using its saved channel statistics.
 *  @param rows Number of rows supplied to datamunge_nn_batch_norm_train_cpu.
 *  @param channels Number of last-axis channels.
 *  @param dtype DATAMUNGE_NN_FLOAT32 or DATAMUNGE_NN_FLOAT64.
 *  @param input Original dense training input.
 *  @param gamma Original scale per channel.
 *  @param mean Saved training mean.
 *  @param inv_std Saved training inverse standard deviation.
 *  @param gradient Dense output adjoint.
 *  @param input_gradient Dense destination for the input adjoint.
 *  @param gamma_gradient Per-channel scale adjoint.
 *  @param beta_gradient Per-channel offset adjoint.
 *         All nonempty buffers contain the selected dtype, and output buffers are
 *         disjoint from one another and the inputs.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_OVERFLOW, or an allocation or worker
 * error.
 *  @par Example
 *  @code{.c}
 *  const double x[] = {1, 3}, gamma = 2, mean = 2, inv_std = 1, dy[] = {1, 3};
 *  double dx[2], dgamma, dbeta;
 *  datamunge_nn_batch_norm_grad_cpu(2, 1, DATAMUNGE_NN_FLOAT64, x, &gamma,
 *      &mean, &inv_std, dy, dx, &dgamma, &dbeta);
 *  // dx is {0, 0}, dgamma is 2, and dbeta is 4.
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_nn_batch_norm_grad_cpu(
    int64_t     rows,
    int64_t     channels,
    int         dtype,
    const void* input,
    const void* gamma,
    const void* mean,
    const void* inv_std,
    const void* gradient,
    void*       input_gradient,
    void*       gamma_gradient,
    void*       beta_gradient);

/** @brief Infer the conventional output shape of a transposed convolution.
 *  @param input Channels-last input shape of rank axes + 2.
 *  @param filter Kernel shape of rank axes + 2, ending in [output/groups,input].
 *  @param axes Number of spatial axes, two or three.
 *  @param options Convolution strides, dilations, padding and group count.
 *  @param out Disjoint buffer of axes + 2 extents, written only on success.
 *  @return DATAMUNGE_OK or an invalid argument or overflow error.
 *  @par Example
 *  @code{.c}
 *  const int64_t input[] = {1, 4, 4, 2}, filter[] = {3, 3, 5, 2}, step[] = {2, 2}, unit[] = {1, 1};
 *  const datamunge_nn_ConvOptions options = {step, unit, NULL, 1, DATAMUNGE_NN_CONV_SAME};
 *  int64_t out[4];
 *  datamunge_nn_conv_transposed_shape((datamunge_nn_ShapeSpan){input, 4},
 *      (datamunge_nn_ShapeSpan){filter, 4}, 2, options, out);
 *  // out is {1, 8, 8, 5}.
 *  @endcode */
DATAMUNGE_C_API datamunge_status datamunge_nn_conv_transposed_shape(
    datamunge_nn_ShapeSpan   input,
    datamunge_nn_ShapeSpan   filter,
    size_t                   axes,
    datamunge_nn_ConvOptions options,
    int64_t*                 out);

/** @brief Pack a tile of dense host patches from one output plane.
 *  The patch matrix is ordered by output row, output column, kernel depth,
 *  kernel height, kernel width, and channel within the group. Samples outside
 *  the input are zero. Each plane is one example and one output depth.
 *  @param plan Geometry from datamunge_nn_conv_geometry().
 *  @param dtype DATAMUNGE_NN_FLOAT32 or DATAMUNGE_NN_FLOAT64.
 *  @param input Borrowed dense channels-last input, cast to dtype.
 *  @param plane Flattened batch and output-depth index.
 *  @param first_row First output row, inclusive.
 *  @param last_row End of the output row range, exclusive.
 *  @param group Input-channel group to pack.
 *  @param patches Disjoint caller buffer of (last_row-first_row) * ow * columns elements.
 *  @return DATAMUNGE_OK or a shape, dtype, or size error.
 *  @par Example
 *  @code{.c}
 *  const int64_t dims[] = {1, 1, 3, 1}, filter[] = {1, 2, 1, 1}, unit[] = {1, 1};
 *  const datamunge_nn_ConvOptions opts = {unit, unit, NULL, 1, DATAMUNGE_NN_CONV_VALID};
 *  datamunge_nn_ConvGeometry plan;
 *  datamunge_nn_conv_geometry((datamunge_nn_ShapeSpan){dims, 4},
 *      (datamunge_nn_ShapeSpan){filter, 4}, 2, opts, "conv2d", &plan);
 *  const float input[] = {1, 2, 3};
 *  float patches[4];
 *  datamunge_nn_conv_pack_rows(&plan, DATAMUNGE_NN_FLOAT32, input, 0, 0, 1, 0, patches);
 *  // patches is {1, 2, 2, 3}.
 *  @endcode */
DATAMUNGE_C_API datamunge_status datamunge_nn_conv_pack_rows(
    const datamunge_nn_ConvGeometry* plan,
    int                              dtype,
    const void*                      input,
    int64_t                          plane,
    int64_t                          first_row,
    int64_t                          last_row,
    int64_t                          group,
    void*                            patches);

/** @brief Add the tile's patch values back to a dense input gradient.
 *  This is the adjoint of pack_rows. Existing gradient values are retained
 *  and updated. Calls writing overlapping input pixels must be serialized.
 *  @param plan Geometry from datamunge_nn_conv_geometry().
 *  @param dtype DATAMUNGE_NN_FLOAT32 or DATAMUNGE_NN_FLOAT64.
 *  @param patches Borrowed tile in the order used by pack_rows.
 *  @param plane Flattened batch and output-depth index.
 *  @param first_row First output row, inclusive.
 *  @param last_row End of the output row range, exclusive.
 *  @param group Input-channel group to update.
 *  @param gradient Disjoint caller buffer with the original dense input shape.
 *  @return DATAMUNGE_OK or a shape, dtype, or size error.
 *  @par Example
 *  @see datamunge_nn_conv_pack_rows() for the plan and tile from a three-element input.
 *  @code{.c}
 *  const float patches[] = {1, 2, 2, 3};
 *  float gradient[3] = {0};
 *  datamunge_nn_conv_fold_rows(&plan, DATAMUNGE_NN_FLOAT32, patches, 0, 0, 1, 0, gradient);
 *  // gradient is {1, 4, 3}.
 *  @endcode */
DATAMUNGE_C_API datamunge_status datamunge_nn_conv_fold_rows(
    const datamunge_nn_ConvGeometry* plan,
    int                              dtype,
    const void*                      patches,
    int64_t                          plane,
    int64_t                          first_row,
    int64_t                          last_row,
    int64_t                          group,
    void*                            gradient);

/** @brief Pack a range of full output planes using the native worker pool.
 *  @param plan Geometry from datamunge_nn_conv_geometry().
 *  @param dtype DATAMUNGE_NN_FLOAT32 or DATAMUNGE_NN_FLOAT64.
 *  @param input Borrowed dense channels-last input, cast to dtype.
 *  @param first_plane First flattened batch and output-depth index.
 *  @param last_plane End of the plane range, exclusive.
 *  @param group Input-channel group to pack.
 *  @param patches Disjoint caller buffer of (last_plane-first_plane) * rows * columns elements.
 *  @return DATAMUNGE_OK, an invalid argument, overflow, or a worker pool error.
 *  @par Example
 *  @see datamunge_nn_conv_pack_rows() for the plan and buffers used here.
 *  @code{.c}
 *  datamunge_nn_conv_pack_planes(&plan, DATAMUNGE_NN_FLOAT32, input, 0, 1, 0, patches);
 *  @endcode */
DATAMUNGE_C_API datamunge_status datamunge_nn_conv_pack_planes(
    const datamunge_nn_ConvGeometry* plan,
    int                              dtype,
    const void*                      input,
    int64_t                          first_plane,
    int64_t                          last_plane,
    int64_t                          group,
    void*                            patches);

/** @brief Accumulate an output-plane range into a dense input gradient.
 *  Depth phases run in increasing order. Parallel tasks within one phase
 *  touch disjoint input slices, preserving addition order across thread counts.
 *  @param plan Geometry from datamunge_nn_conv_geometry().
 *  @param dtype DATAMUNGE_NN_FLOAT32 or DATAMUNGE_NN_FLOAT64.
 *  @param patches Borrowed plane range in the order used by pack_planes.
 *  @param first_plane First flattened batch and output-depth index.
 *  @param last_plane End of the plane range, exclusive.
 *  @param group Input-channel group to update.
 *  @param gradient Disjoint caller buffer with the original dense input shape.
 *  @return DATAMUNGE_OK, an invalid argument, overflow, or a worker pool error.
 *  @par Example
 *  @see datamunge_nn_conv_fold_rows() for the plan and buffers used here.
 *  @code{.c}
 *  datamunge_nn_conv_fold_planes(&plan, DATAMUNGE_NN_FLOAT32, patches, 0, 1, 0, gradient);
 *  @endcode */
DATAMUNGE_C_API datamunge_status datamunge_nn_conv_fold_planes(
    const datamunge_nn_ConvGeometry* plan,
    int                              dtype,
    const void*                      patches,
    int64_t                          first_plane,
    int64_t                          last_plane,
    int64_t                          group,
    void*                            gradient);

/** @brief Select how dense buffers are used by depthwise cross-correlation. */
typedef enum datamunge_nn_DepthwiseDirection {
  DATAMUNGE_NN_DEPTHWISE_FORWARD,        /**< Input and filter produce activation values. */
  DATAMUNGE_NN_DEPTHWISE_INPUT_GRADIENT, /**< Filter and output gradient produce input gradients. */
  DATAMUNGE_NN_DEPTHWISE_FILTER_GRADIENT /**< Input and output gradient produce filter gradients. */
} datamunge_nn_DepthwiseDirection;

/** @brief Run depthwise 2-D cross-correlation or either adjoint on dense host buffers.
 *  Each group reads one input channel. The output channel for a group and
 *  multiplier is stored in group-major order. The filter adjoint multiplies
 *  in the element dtype, then accumulates per-image and batch sums in double.
 *  @param plan 2-D geometry from datamunge_nn_conv_geometry() with one channel per group.
 *  @param dtype DATAMUNGE_NN_FLOAT32 or DATAMUNGE_NN_FLOAT64.
 *  @param direction Chooses the interpretation of the three buffers.
 *  @param first Image for forward and filter gradient, or filter for input gradient.
 *  @param second Filter for forward, or the activation gradient for either adjoint.
 *  @param output Disjoint caller buffer for the full result, overwritten on success.
 *  @return DATAMUNGE_OK, a shape, dtype, size, allocation, or worker error.
 *  @par Example
 *  @code{.c}
 *  const int64_t dims[] = {1, 1, 1, 2}, filter_shape[] = {1, 1, 1, 2}, unit[] = {1, 1};
 *  const datamunge_nn_ConvOptions options = {unit, unit, NULL, 2, DATAMUNGE_NN_CONV_VALID};
 *  datamunge_nn_ConvGeometry plan;
 *  datamunge_nn_conv_geometry((datamunge_nn_ShapeSpan){dims, 4},
 *      (datamunge_nn_ShapeSpan){filter_shape, 4}, 2, options, "conv2d", &plan);
 *  const float input[] = {2, 3}, filter[] = {5, 7};
 *  float output[2];
 *  datamunge_nn_depthwise_2d(&plan, DATAMUNGE_NN_FLOAT32, DATAMUNGE_NN_DEPTHWISE_FORWARD,
 *      input, filter, output);
 *  // output is {10, 21}.
 *  @endcode */
DATAMUNGE_C_API datamunge_status datamunge_nn_depthwise_2d(
    const datamunge_nn_ConvGeometry* plan,
    int                              dtype,
    datamunge_nn_DepthwiseDirection  direction,
    const void*                      first,
    const void*                      second,
    void*                            output);

/** @brief Select the CPU convolution operation on dense buffers. */
typedef enum datamunge_nn_ConvDirection {
  DATAMUNGE_NN_CONV_FORWARD,        /**< Input and filter produce activations. */
  DATAMUNGE_NN_CONV_INPUT_GRADIENT, /**< Filter and activation gradient produce input gradients. */
  DATAMUNGE_NN_CONV_FILTER_GRADIENT /**< Input and activation gradient produce filter gradients. */
} datamunge_nn_ConvDirection;

/** @brief Run channels-last CPU convolution or either adjoint.
 *  The dense buffers must match the original input, filter and output shapes
 *  of plan. Destination storage must not overlap either input. Tasks use a
 *  fixed tile order for summing partial filter gradients.
 *  @param plan Geometry from datamunge_nn_conv_geometry().
 *  @param axes Number of spatial axes, two or three.
 *  @param dtype DATAMUNGE_NN_FLOAT32 or DATAMUNGE_NN_FLOAT64.
 *  @param direction Operation to execute.
 *  @param first Input image, or filter for the input adjoint.
 *  @param second Filter for forward, or activation gradient for an adjoint.
 *  @param output Caller-owned dense destination, overwritten by the operation.
 *  @return DATAMUNGE_OK or an invalid argument, overflow, allocation, or worker error.
 *  @par Example
 *  @code{.c}
 *  const int64_t dims[] = {1, 1, 1, 1}, unit[] = {1, 1};
 *  const datamunge_nn_ConvOptions options = {unit, unit, NULL, 1, DATAMUNGE_NN_CONV_VALID};
 *  datamunge_nn_ConvGeometry plan;
 *  const datamunge_nn_ShapeSpan shape = {dims, 4};
 *  datamunge_nn_conv_geometry(shape, shape, 2, options, "conv2d", &plan);
 *  const float pixel = 3, weight = 2;
 *  float output;
 *  datamunge_nn_conv_cpu(&plan, 2, DATAMUNGE_NN_FLOAT32, DATAMUNGE_NN_CONV_FORWARD,
 *      &pixel, &weight, &output);
 *  // output is 6.
 *  @endcode */
DATAMUNGE_C_API datamunge_status datamunge_nn_conv_cpu(
    const datamunge_nn_ConvGeometry* plan,
    size_t                           axes,
    int                              dtype,
    datamunge_nn_ConvDirection       direction,
    const void*                      first,
    const void*                      second,
    void*                            output);

/** @brief Apply ungrouped CPU convolution, channel bias and ReLU as one 2-D operation.
 *  Output pixel rows may occupy part of a wider interleaved tensor.
 *  @param plan Ungrouped 2-D geometry from datamunge_nn_conv_geometry().
 *  @param dtype DATAMUNGE_NN_FLOAT32 or DATAMUNGE_NN_FLOAT64.
 *  @param input Dense channels-last image.
 *  @param filter Dense convolution filter.
 *  @param bias Array containing one value per output channel.
 *  @param output Disjoint destination, pointing to the first channel in its band.
 *  @param output_pitch Distance between adjacent output pixels in elements.
 *  @return DATAMUNGE_OK or an invalid argument, overflow, allocation, or worker error.
 *  @par Example
 *  @see datamunge_nn_conv_cpu() for the plan in this example.
 *  @code{.c}
 *  const float bias = -7;
 *  datamunge_nn_conv_bias_relu_cpu(&plan, DATAMUNGE_NN_FLOAT32,
 *      &pixel, &weight, &bias, &output, 1);
 *  // output is 0.
 *  @endcode */
DATAMUNGE_C_API datamunge_status datamunge_nn_conv_bias_relu_cpu(
    const datamunge_nn_ConvGeometry* plan,
    int                              dtype,
    const void*                      input,
    const void*                      filter,
    const void*                      bias,
    void*                            output,
    int64_t                          output_pitch);

/** @brief Compute optional adjoints of fused convolution, bias and ReLU.
 *  Output channels are masked by the saved post-ReLU activations.
 *  @param plan Ungrouped 2-D geometry from datamunge_nn_conv_geometry().
 *  @param dtype DATAMUNGE_NN_FLOAT32 or DATAMUNGE_NN_FLOAT64.
 *  @param input Dense channels-last image, needed for the filter gradient.
 *  @param filter Dense convolution filter, needed for the input gradient.
 *  @param activation Saved post-ReLU activation for the channel band.
 *  @param activation_pitch Distance between activation pixels in elements.
 *  @param gradient Incoming gradient for the same band.
 *  @param gradient_pitch Distance between gradient pixels in elements.
 *  @param input_gradient Optional dense input gradient destination.
 *  @param accumulate_input Add to an existing input gradient when true.
 *  @param filter_gradient Optional dense filter gradient destination.
 *  @param bias_gradient Optional array of bias gradients.
 *  @return DATAMUNGE_OK or an invalid argument, overflow, allocation, or worker error.
 *  @par Example
 *  @see datamunge_nn_conv_cpu() for the plan in this example.
 *  @code{.c}
 *  const float activation = 6, seed = 1;
 *  float input_gradient;
 *  datamunge_nn_conv_bias_relu_grad_cpu(&plan, DATAMUNGE_NN_FLOAT32,
 *      NULL, &weight, &activation, 1, &seed, 1, &input_gradient, false, NULL, NULL);
 *  // input_gradient is 2.
 *  @endcode */
DATAMUNGE_C_API datamunge_status datamunge_nn_conv_bias_relu_grad_cpu(
    const datamunge_nn_ConvGeometry* plan,
    int                              dtype,
    const void*                      input,
    const void*                      filter,
    const void*                      activation,
    int64_t                          activation_pitch,
    const void*                      gradient,
    int64_t                          gradient_pitch,
    void*                            input_gradient,
    bool                             accumulate_input,
    void*                            filter_gradient,
    void*                            bias_gradient);

DATAMUNGE_C_END
#endif
