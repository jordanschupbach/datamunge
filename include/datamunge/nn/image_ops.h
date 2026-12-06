/** @file image_ops.h
 *  @brief Native separable image sampling for packed NHWC tensors.
 *  C++: image_ops.hpp. */
#ifndef DATAMUNGE_NN_IMAGE_OPS_H
#define DATAMUNGE_NN_IMAGE_OPS_H

#include <datamunge/nn/dtype.h>

DATAMUNGE_C_BEGIN

/** @brief Immutable sampling geometry shared by a forward call and its adjoints. */
typedef struct datamunge_nn_SamplePlan datamunge_nn_SamplePlan;

/** @brief Plan an image resize for one or more images sharing the same spatial layout.
 *  @param images Number of input and output images, possibly zero.
 *  @param in_height Positive input height.
 *  @param in_width Positive input width.
 *  @param out_height Positive output height.
 *  @param out_width Positive output width.
 *  @param align_corners Whether first and last samples align to input corners.
 *  @param half_pixel Whether to use half-pixel centers. Mutually exclusive with align_corners.
 *  @param nearest Use nearest-neighbor sampling if true, otherwise bilinear.
 *  @param out Receives an owned plan, released with datamunge_nn_sample_plan_free().
 *  @return DATAMUNGE_OK or an argument, extent or allocation error.
 *  @see datamunge_nn_sample_forward() for an example. */
DATAMUNGE_C_API datamunge_status datamunge_nn_resize_plan(
    int64_t images, int64_t in_height, int64_t in_width, int64_t out_height, int64_t out_width,
    bool align_corners, bool half_pixel, bool nearest, datamunge_nn_SamplePlan** out);

/** @brief Plan sampling from normalized boxes with a per-box source image.
 *  @param images Number of source images.
 *  @param in_height Input height.
 *  @param in_width Input width.
 *  @param boxes Packed [crops,4] coordinates in y1,x1,y2,x2 order. Coordinates outside the image use fill.
 *  @param indices Length crops array of source image indices.
 *  @param crops Number of output images.
 *  @param out_height Positive crop height.
 *  @param out_width Positive crop width.
 *  @param nearest Use nearest-neighbor sampling if true, otherwise bilinear.
 *  @param out Receives an owned plan, released with datamunge_nn_sample_plan_free().
 *  @return DATAMUNGE_OK or an argument, range, extent or allocation error.
 *  @see datamunge_nn_sample_forward() */
DATAMUNGE_C_API datamunge_status datamunge_nn_crop_resize_plan(
    int64_t images, int64_t in_height, int64_t in_width, const float* boxes, const int64_t* indices,
    int64_t crops, int64_t out_height, int64_t out_width, bool nearest, datamunge_nn_SamplePlan** out);

/** @brief Release a sampling plan. NULL is ignored. */
DATAMUNGE_C_API void datamunge_nn_sample_plan_free(const datamunge_nn_SamplePlan* plan);

/** @brief Copy the chosen leg of a sampling plan's N,H,W geometry.
 *  @param plan Borrowed valid plan.
 *  @param output Select output geometry when true, input geometry otherwise.
 *  @param shape Receives three dimensions. */
DATAMUNGE_C_API void datamunge_nn_sample_plan_shape(const datamunge_nn_SamplePlan* plan, bool output, int64_t shape[3]);

/** @brief Apply prepared sampling and fill out-of-image positions with fill.
 *  @param plan Borrowed plan.
 *  @param dtype Common Float32 or Float64 element type.
 *  @param channels Nonnegative number of channels.
 *  @param input Packed input NHWC values.
 *  @param fill Value for positions outside the image.
 *  @param output Packed output NHWC values, disjoint from input.
 *  @return DATAMUNGE_OK or an argument or extent error.
 *  @par Example
 *  @code
 *  datamunge_nn_SamplePlan* plan = NULL;
 *  const float input[] = {8, 3};
 *  float output[4];
 *  datamunge_nn_resize_plan(1, 1, 2, 1, 4, false, false, true, &plan);
 *  datamunge_nn_sample_forward(plan, DATAMUNGE_NN_FLOAT32, 1, input, 0, output);
 *  // output is {8, 8, 3, 3}.
 *  datamunge_nn_sample_plan_free(plan);
 *  @endcode */
DATAMUNGE_C_API datamunge_status datamunge_nn_sample_forward(
    const datamunge_nn_SamplePlan* plan, int dtype, int64_t channels, const void* input, double fill, void* output);

/** @brief Apply the sampling map's adjoint in deterministic scatter order.
 *  Positions outside the image do not contribute. Initializes the entire input gradient.
 *  @param plan Borrowed plan used for the forward call.
 *  @param dtype Common Float32 or Float64 element type.
 *  @param channels Nonnegative number of channels.
 *  @param gradient Packed output NHWC gradient.
 *  @param input_grad Packed input NHWC gradient, disjoint from gradient.
 *  @return DATAMUNGE_OK or an argument or extent error.
 *  @see datamunge_nn_sample_forward() */
DATAMUNGE_C_API datamunge_status datamunge_nn_sample_adjoint(
    const datamunge_nn_SamplePlan* plan, int dtype, int64_t channels, const void* gradient, void* input_grad);

/** @brief Mapping from grid coordinates to pixels and the sampling rules. */
typedef struct datamunge_nn_PointSampler {
  int64_t height, width; /**< Positive spatial dimensions. */
  double ax, bx, ay, by;  /**< Pixel x = ax*gx+bx, pixel y = ay*gy+by. */
  bool nearest;          /**< Nearest-neighbor when true, bilinear otherwise. */
  bool border;           /**< Clamp at the border when true, otherwise read zeros. */
} datamunge_nn_PointSampler;

/** @brief Set up the map from normalized grid coordinates to image pixels.
 *  @param height Positive image height.
 *  @param width Positive image width.
 *  @param align_corners Whether -1 and 1 select the outermost pixel centers.
 *  @param nearest Whether to select the nearest pixel.
 *  @param border Whether to clamp to border pixels.
 *  @return A point sampler for the supplied dimensions and options. */
DATAMUNGE_C_API datamunge_nn_PointSampler datamunge_nn_normalized_sampler(
    int64_t height, int64_t width, bool align_corners, bool nearest, bool border);

/** @brief Packed batch extents and derivative orders for point sampling. */
typedef struct datamunge_nn_PointShape {
  int64_t images, points, channels; /**< N, P and C. */
  int dx, dy;                       /**< Derivative orders, nonnegative. */
  datamunge_nn_DType dtype;         /**< Shared Float32 or Float64 type. */
} datamunge_nn_PointShape;

/** @brief Sample packed [N,H,W,C] images at packed [N,P,2] coordinates.
 *  @param sampler Borrowed pixel mapping and padding rules.
 *  @param shape Batch extents, type and derivative orders.
 *  @param pixels Packed source images.
 *  @param grid Packed (x,y) points.
 *  @param output Packed [N,P,C] samples, disjoint from the inputs.
 *  @return DATAMUNGE_OK or an argument, extent or execution error.
 *  @see datamunge_nn_points_adjoint() */
DATAMUNGE_C_API datamunge_status datamunge_nn_points_sample(
    const datamunge_nn_PointSampler* sampler, datamunge_nn_PointShape shape,
    const void* pixels, const void* grid, void* output);

/** @brief Scatter sample gradients into a zero-initialized host image gradient.
 *  @param sampler Borrowed pixel mapping and padding rules.
 *  @param shape Batch extents, type and derivative orders.
 *  @param gradient Packed [N,P,C] sample gradients.
 *  @param grid Packed (x,y) points.
 *  @param output Packed [N,H,W,C] image gradients, disjoint from the inputs.
 *  @return DATAMUNGE_OK or an argument, extent or execution error. */
DATAMUNGE_C_API datamunge_status datamunge_nn_points_adjoint(
    const datamunge_nn_PointSampler* sampler, datamunge_nn_PointShape shape,
    const void* gradient, const void* grid, void* output);

/** @brief Compute derivatives of the sample loss with respect to the grid coordinates.
 *  @param sampler Borrowed pixel mapping and padding rules.
 *  @param shape Batch extents, type and derivative orders of the forward sampling map.
 *  @param pixels Packed source images.
 *  @param grid Packed (x,y) points.
 *  @param gradient Packed [N,P,C] sample gradients.
 *  @param output Packed [N,P,2] coordinate gradients, disjoint from the inputs.
 *  @return DATAMUNGE_OK or an argument, extent or execution error. */
DATAMUNGE_C_API datamunge_status datamunge_nn_points_grid_gradient(
    const datamunge_nn_PointSampler* sampler, datamunge_nn_PointShape shape,
    const void* pixels, const void* grid, const void* gradient, void* output);

/** @brief Build the homogeneous x,y,1 target grid for a spatial affine transform.
 *  @param height Positive target height.
 *  @param width Positive target width.
 *  @param align_corners Whether the outermost samples map to -1 and 1.
 *  @param dtype Float32 or Float64 output representation.
 *  @param output Packed array of height*width*3 elements.
 *  @return DATAMUNGE_OK or an argument or extent error. */
DATAMUNGE_C_API datamunge_status datamunge_nn_affine_grid_base(
    int64_t height, int64_t width, bool align_corners, int dtype, void* output);

/** @brief Validated spatial stencil geometry for deformable convolution. */
typedef struct datamunge_nn_DeformablePlan {
  int64_t kernel_h, kernel_w; /**< Stencil height and width. */
  int64_t stride, pad_h, pad_w, dilation; /**< Stencil traversal and padding. */
  int64_t height, width;    /**< Output spatial dimensions. */
  int64_t taps;            /**< Number of stencil positions per output pixel. */
} datamunge_nn_DeformablePlan;

/** @brief Calculate the output geometry and check the deformable stencil extents.
 *  @param height Input height.
 *  @param width Input width.
 *  @param kh Positive kernel height.
 *  @param kw Positive kernel width.
 *  @param stride Positive stride.
 *  @param pad_h Nonnegative vertical padding.
 *  @param pad_w Nonnegative horizontal padding.
 *  @param dilation Positive tap spacing.
 *  @param out Receives the validated plan.
 *  @return DATAMUNGE_OK or an argument or extent error. */
DATAMUNGE_C_API datamunge_status datamunge_nn_deformable_plan(
    int64_t height, int64_t width, int64_t kh, int64_t kw, int64_t stride,
    int64_t pad_h, int64_t pad_w, int64_t dilation, datamunge_nn_DeformablePlan* out);

/** @brief Fill the packed stencil coordinates before user offsets are applied.
 *  @param plan Borrowed validated plan.
 *  @param dtype Float32 or Float64 output representation.
 *  @param x Packed horizontal coordinates [height,width,taps].
 *  @param y Packed vertical coordinates [height,width,taps], disjoint from x.
 *  @return DATAMUNGE_OK or an argument or extent error. */
DATAMUNGE_C_API datamunge_status datamunge_nn_deformable_base(
    const datamunge_nn_DeformablePlan* plan, int dtype, void* x, void* y);

/** @brief Plan NHWC space/depth rearrangement as a reshape, permutation and reshape.
 *  @param shape Input shape, read as four nonnegative axes.
 *  @param block Spatial block size, at least two.
 *  @param to_space Whether to decode channels into pixels instead of pixels into channels.
 *  @param channel_first Whether channels precede block offsets in the block's channel order.
 *  @param expanded Receives six dimensions for the initial reshape.
 *  @param permutation Receives six axes for the transpose.
 *  @param output Receives four dimensions for the final reshape.
 *  @return DATAMUNGE_OK or an argument or extent error. */
DATAMUNGE_C_API datamunge_status datamunge_nn_space_depth_plan(
    const int64_t shape[4], int64_t block, bool to_space, bool channel_first,
    int64_t expanded[6], int64_t permutation[6], int64_t output[4]);

DATAMUNGE_C_END
#endif
