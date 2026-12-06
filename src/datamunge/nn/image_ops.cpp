// Image ops: resizes, crop_and_resize, space/depth rearrangements.
//
// Resizes and crop_and_resize share one separable sampling kernel driven by
// a precomputed plan (per output row and column: two source taps and a lerp
// weight). The forward map and its adjoint are recorded as each other's
// gradient, so every order of derivative is available.

#include "datamunge/nn/image_ops.hpp"

#include <datamunge/base/bridge.hpp>
#include <datamunge/nn/image_ops.h>

#include <memory>

#include "detail.hpp"

namespace datamunge::nn {

namespace {

using Grads = std::vector<Tensor>;

using PlanPtr = std::shared_ptr<const datamunge_nn_SamplePlan>;

Tensor sample_adjoint(const Tensor& grad, const PlanPtr& plan);

/// @brief Borrow the first logical element of a packed host tensor.
const uint8_t* packed_pixels(const Tensor& tensor) {
  const auto* storage = tensor.impl()->storage->bytes.host_data();
  return storage ? storage + tensor.offset() * dtype_size(tensor.dtype()) : nullptr;
}

/// @brief Sample a packed host tensor and attach its native adjoint.
Tensor sample_forward(const Tensor& images, const PlanPtr& plan, double fill, const char* name) {
  std::int64_t shape[3];
  datamunge_nn_sample_plan_shape(plan.get(), true, shape);
  const auto channels = images.shape().back();
  Tensor out = empty({shape[0], shape[1], shape[2], channels}, images.dtype());
  {
    NoGradGuard guard;
    const Tensor source = images.contiguous();
    const auto status = datamunge_nn_sample_forward(
        plan.get(), static_cast<int>(images.dtype()), channels, packed_pixels(source), fill,
        out.impl()->storage->bytes.host_data());
    if (status != DATAMUNGE_OK) base::check(status);
  }
  record(name, {images}, {out}, [plan](const Grads& g, const Grads&) { return Grads{sample_adjoint(g[0], plan)}; });
  return out;
}

/// @brief Scatter a packed seed and attach the forward map as its derivative.
Tensor sample_adjoint(const Tensor& grad, const PlanPtr& plan) {
  std::int64_t shape[3];
  datamunge_nn_sample_plan_shape(plan.get(), false, shape);
  const auto channels = grad.shape().back();
  Tensor out = empty({shape[0], shape[1], shape[2], channels}, grad.dtype());
  {
    NoGradGuard guard;
    const Tensor source = grad.contiguous();
    const auto status = datamunge_nn_sample_adjoint(
        plan.get(), static_cast<int>(grad.dtype()), channels, packed_pixels(source),
        out.impl()->storage->bytes.host_data());
    if (status != DATAMUNGE_OK) base::check(status);
  }
  record("ResizeGrad", {grad}, {out}, [plan](const Grads& g, const Grads&) {
    return Grads{sample_forward(g[0], plan, 0.0, "ResizeGradGrad")};
  });
  return out;
}

/// Converts to a float dtype and adds a batch axis to a single [H, W, C] image.
Tensor as_float_batch(const Tensor& x, bool& unbatched, const char* what) {
  if (x.dim() != 3 && x.dim() != 4)
    throw std::invalid_argument(std::string(what) + ": expected [N, H, W, C] or [H, W, C], got " +
                                shape_str(x.shape()));
  Tensor f  = is_floating(x.dtype()) ? x : cast(x, DType::Float32);
  unbatched = x.dim() == 3;
  return unbatched ? expand_dims(f, 0) : f;
}

Tensor resize_impl(const Tensor& images, ImageSize size, bool align_corners, bool half_pixel, bool nearest,
                   const char* name) {
  if (align_corners && half_pixel)
    throw std::invalid_argument(std::string(name) + ": align_corners and half_pixel_centers are mutually exclusive");
  if (size.height <= 0 || size.width <= 0)
    throw std::invalid_argument(std::string(name) + ": output size must be positive");
  bool         unbatched = false;
  const Tensor x         = as_float_batch(images, unbatched, name);
  if (x.shape()[1] <= 0 || x.shape()[2] <= 0)
    throw std::invalid_argument(std::string(name) + ": empty input image");
  datamunge_nn_SamplePlan* native = nullptr;
  const auto status = datamunge_nn_resize_plan(
      x.shape()[0], x.shape()[1], x.shape()[2], size.height, size.width, align_corners, half_pixel, nearest, &native);
  if (status != DATAMUNGE_OK) base::check(status);
  const PlanPtr plan(native, datamunge_nn_sample_plan_free);
  const Tensor out = sample_forward(x, plan, 0.0, name);
  return unbatched ? squeeze(out, {0}) : out;
}

}  // namespace

Tensor resize_bilinear(const Tensor& images, ImageSize size, bool align_corners, bool half_pixel_centers) {
  return resize_impl(images, size, align_corners, half_pixel_centers, false, "ResizeBilinear");
}

Tensor resize_nearest(const Tensor& images, ImageSize size, bool align_corners, bool half_pixel_centers) {
  return resize_impl(images, size, align_corners, half_pixel_centers, true, "ResizeNearestNeighbor");
}

Tensor crop_and_resize(const Tensor& images, const Tensor& boxes, const Tensor& box_indices, ImageSize crop_size,
                       ResizeMethod method, double extrapolation_value) {
  if (images.dim() != 4)
    throw std::invalid_argument("crop_and_resize: images must be [N, H, W, C], got " + shape_str(images.shape()));
  if (boxes.dim() != 2 || boxes.shape()[1] != 4)
    throw std::invalid_argument("crop_and_resize: boxes must be [B, 4], got " + shape_str(boxes.shape()));
  if (box_indices.dim() != 1 || box_indices.shape()[0] != boxes.shape()[0] || !is_integral(box_indices.dtype()))
    throw std::invalid_argument("crop_and_resize: box_indices must be an integer [B] tensor");
  if (crop_size.height <= 0 || crop_size.width <= 0)
    throw std::invalid_argument("crop_and_resize: crop size must be positive");
  bool         unbatched = false;
  const Tensor x         = as_float_batch(images, unbatched, "crop_and_resize");
  const auto   bx        = boxes.to_vector<float>();
  const auto   bi        = box_indices.to_vector<std::int64_t>();
  datamunge_nn_SamplePlan* native = nullptr;
  const auto status = datamunge_nn_crop_resize_plan(
      x.shape()[0], x.shape()[1], x.shape()[2], bx.data(), bi.data(), boxes.shape()[0],
      crop_size.height, crop_size.width, method == ResizeMethod::Nearest, &native);
  if (status != DATAMUNGE_OK) base::check(status);
  return sample_forward(x, PlanPtr(native, datamunge_nn_sample_plan_free), extrapolation_value, "CropAndResize");
}

namespace {

/// @brief Apply the native reshape and axis plan while preserving view autograd nodes.
Tensor space_depth(const Tensor& x, std::int64_t block, bool to_space, DepthToSpaceMode mode) {
  const std::string_view operation = to_space ? "depth_to_space" : "space_to_depth";
  const auto& shape = x.shape();
  if (shape.size() != 4)
    throw std::invalid_argument(std::string(operation) + ": expected [N, H, W, C], got " + shape_str(shape));
  Shape expanded(6), output(4);
  Axes perm(6);
  const auto status = datamunge_nn_space_depth_plan(
      shape.data(), block, to_space, mode == DepthToSpaceMode::CRD, expanded.data(), perm.data(), output.data());
  if (status == DATAMUNGE_INVALID_ARGUMENT) {
    const char* constraint = to_space ? " must be >= 2 and b*b must divide C of " : " must be >= 2 and divide H and W of ";
    throw std::invalid_argument(std::string(operation) + ": block size " + std::to_string(block) + constraint +
                                shape_str(shape));
  }
  if (status != DATAMUNGE_OK) base::check(status);
  return reshape(transpose(reshape(x, expanded), perm), output);
}

} // namespace

Tensor space_to_depth(const Tensor& x, std::int64_t b) { return space_to_depth(x, b, DepthToSpaceMode::DCR); }

Tensor depth_to_space(const Tensor& x, std::int64_t b) { return depth_to_space(x, b, DepthToSpaceMode::DCR); }

Tensor space_to_depth(const Tensor& x, std::int64_t b, DepthToSpaceMode mode) {
  return space_depth(x, b, false, mode);
}

Tensor depth_to_space(const Tensor& x, std::int64_t b, DepthToSpaceMode mode) {
  return space_depth(x, b, true, mode);
}

Tensor upsample_nearest(const Tensor& x, std::int64_t factor) {
  if (x.dim() != 3 && x.dim() != 4)
    throw std::invalid_argument("upsample_nearest: expected [N, H, W, C] or [H, W, C], got " + shape_str(x.shape()));
  if (factor < 1) throw std::invalid_argument("upsample_nearest: factor must be >= 1");
  if (factor == 1) return x;
  const std::int64_t h = x.dim() - 3;  // H axis
  return repeat(repeat(x, factor, h), factor, h + 1);
}

Tensor mirror_pad(const Tensor& x, std::int64_t pad_h, std::int64_t pad_w, PadMode mode) {
  if (x.dim() != 3 && x.dim() != 4)
    throw std::invalid_argument("mirror_pad: expected [N, H, W, C] or [H, W, C], got " + shape_str(x.shape()));
  std::vector<std::pair<std::int64_t, std::int64_t>> p(static_cast<std::size_t>(x.dim()), {0, 0});
  const auto h = static_cast<std::size_t>(x.dim() - 3);
  p[h]         = {pad_h, pad_h};
  p[h + 1]     = {pad_w, pad_w};
  return pad(x, p, mode);
}

// ---- arbitrary-position sampling ----------------------------------------------------
//
// One kernel samples images [N, H, W, C] at points grid [N, P, 2] (x, y in
// grid units, mapped affinely to pixels) with the corner weights
// differentiated `ox` times w.r.t. the point's x and `oy` times w.r.t. its y
// (bilinear weights are linear in each coordinate, so orders above one vanish).
// Its adjoint scatters into an image. Gradients:
//   d<g, S_ab(img, grid)>/dimg  = A_ab(g, grid)
//   d<g, S_ab(img, grid)>/dgrid = (sum_c g * S_(a+1)b(img), sum_c g * S_a(b+1)(img))
//   d<u, A_ab(g, grid)>/dg      = S_ab(u, grid)
//   d<u, A_ab(g, grid)>/dgrid   = d<g, S_ab(u, grid)>/dgrid
// all built from these two primitives, so every order is available.

namespace {

using PointSampler = datamunge_nn_PointSampler;
using SamplerPtr = std::shared_ptr<const PointSampler>;

/// @brief Select only the derivative orders that can contribute to the autograd graph.
bool order_exists(const PointSampler& s, int ox, int oy) {
  return ox <= 1 && oy <= 1 && (!s.nearest || (ox == 0 && oy == 0));
}

Tensor sample_points(const Tensor& images, const Tensor& grid, const SamplerPtr& sampler, int ox, int oy);
Tensor sample_points_adjoint(const Tensor& grad, const Tensor& grid, const SamplerPtr& sampler, int ox, int oy);

/// d<g, S_(ox,oy)(images, grid)>/dgrid as [N, P, 2]. Fused when no history
/// is needed, else composed of recorded primitives.
Tensor grid_gradient(const Tensor& images, const Tensor& grid, const Tensor& g, const SamplerPtr& sampler, int ox,
                     int oy) {
  const PointSampler& s = *sampler;
  const std::int64_t  N = grid.shape()[0], P = grid.shape()[1], C = images.shape()[3];
  if (any_requires_grad({images, grid, g})) {
    std::vector<Tensor> parts;
    for (int axis = 0; axis < 2; ++axis) {
      const int ax = ox + (axis == 0), ay = oy + (axis == 1);
      parts.push_back(order_exists(s, ax, ay) ? sum(g * sample_points(images, grid, sampler, ax, ay), {-1})
                                              : zeros({N, P}, grid.dtype()));
    }
    return stack(parts, -1);
  }
  Tensor out = empty({N, P, 2}, grid.dtype());
  NoGradGuard guard;
  const Tensor ic = images.contiguous(), gc = grid.contiguous(), dc = g.contiguous();
  const datamunge_nn_PointShape shape{N, P, C, ox, oy, static_cast<datamunge_nn_DType>(grid.dtype())};
  const auto status = datamunge_nn_points_grid_gradient(
      &s, shape, packed_pixels(ic), packed_pixels(gc), packed_pixels(dc),
      out.impl()->storage->bytes.host_data());
  if (status != DATAMUNGE_OK) base::check(status);
  return out;
}

/// S_(ox,oy): images [N, H, W, C] sampled at grid [N, P, 2] -> [N, P, C].
Tensor sample_points(const Tensor& images, const Tensor& grid, const SamplerPtr& sampler, int ox, int oy) {
  const PointSampler& s = *sampler;
  const std::int64_t  N = grid.shape()[0], P = grid.shape()[1], C = images.shape()[3];
  Tensor              out = empty({N, P, C}, images.dtype());
  {
    NoGradGuard guard;
    const Tensor ic = images.contiguous(), gc = grid.contiguous();
    const datamunge_nn_PointShape shape{N, P, C, ox, oy, static_cast<datamunge_nn_DType>(images.dtype())};
    const auto status = datamunge_nn_points_sample(
        &s, shape, packed_pixels(ic), packed_pixels(gc), out.impl()->storage->bytes.host_data());
    if (status != DATAMUNGE_OK) base::check(status);
  }
  const SavedTensor saved_images(images), saved_grid(grid);
  record("GridSample", {images, grid}, {out}, [saved_images, saved_grid, sampler, ox, oy](const Grads& g, const Grads&) {
    const Tensor& img = saved_images.get();
    const Tensor& pts = saved_grid.get();
    Grads         r(2);
    if (img.requires_grad()) r[0] = sample_points_adjoint(g[0], pts, sampler, ox, oy);
    if (pts.requires_grad()) r[1] = grid_gradient(img, pts, g[0], sampler, ox, oy);
    return r;
  });
  return out;
}

/// A_(ox,oy): the adjoint of S_(ox,oy), grad [N, P, C] -> [N, H, W, C].
Tensor sample_points_adjoint(const Tensor& grad, const Tensor& grid, const SamplerPtr& sampler, int ox, int oy) {
  const PointSampler& s = *sampler;
  const std::int64_t  N = grid.shape()[0], P = grid.shape()[1], C = grad.shape()[2];
  Tensor out = empty({N, s.height, s.width, C}, grad.dtype());
  {
    NoGradGuard guard;
    const Tensor dc = grad.contiguous(), gc = grid.contiguous();
    const datamunge_nn_PointShape shape{N, P, C, ox, oy, static_cast<datamunge_nn_DType>(grad.dtype())};
    const auto status = datamunge_nn_points_adjoint(
        &s, shape, packed_pixels(dc), packed_pixels(gc), out.impl()->storage->bytes.host_data());
    if (status != DATAMUNGE_OK) base::check(status);
  }
  const SavedTensor saved_grad(grad), saved_grid(grid);
  record("GridSampleGrad", {grad, grid}, {out}, [saved_grad, saved_grid, sampler, ox, oy](const Grads& g, const Grads&) {
    const Tensor& gr  = saved_grad.get();
    const Tensor& pts = saved_grid.get();
    Grads         r(2);
    if (gr.requires_grad()) r[0] = sample_points(g[0], pts, sampler, ox, oy);
    if (pts.requires_grad()) r[1] = grid_gradient(g[0], pts, gr, sampler, ox, oy);
    return r;
  });
  return out;
}

/// Checks images [N, H, W, C] (converted to float) and returns them.
Tensor sampling_images(const Tensor& images, const char* what) {
  if (images.dim() != 4)
    throw std::invalid_argument(std::string(what) + ": images must be [N, H, W, C], got " + shape_str(images.shape()));
  if (images.shape()[1] <= 0 || images.shape()[2] <= 0)
    throw std::invalid_argument(std::string(what) + ": empty images");
  return is_floating(images.dtype()) ? images : cast(images, DType::Float32);
}

/// Samples images at points [N, ..., 2]; returns [N, ..., C].
Tensor sample_at(const Tensor& images, const Tensor& points, PointSampler sampler, const char* what) {
  const std::int64_t N = images.shape()[0], C = images.shape()[3];
  if (points.dim() < 2 || points.shape().back() != 2 || points.shape()[0] != N)
    throw std::invalid_argument(std::string(what) + ": positions must be [N, ..., 2] with N = " + std::to_string(N) +
                                ", got " + shape_str(points.shape()));
  sampler.height = images.shape()[1];
  sampler.width = images.shape()[2];
  const Tensor  pts     = detail::as_dtype(points, images.dtype());
  const std::int64_t P  = N ? points.numel() / (2 * N) : 0;
  Shape         out_shape(points.shape().begin(), points.shape().end() - 1);
  out_shape.push_back(C);
  const Tensor out = sample_points(images, reshape(pts, {N, P, 2}), std::make_shared<PointSampler>(sampler), 0, 0);
  return reshape(out, out_shape);
}

}  // namespace

Tensor grid_sample(const Tensor& images, const Tensor& grid, const GridSampleOptions& options) {
  const Tensor x = sampling_images(images, "grid_sample");
  if (grid.dim() != 4)
    throw std::invalid_argument("grid_sample: grid must be [N, Ho, Wo, 2], got " + shape_str(grid.shape()));
  const auto sampler = datamunge_nn_normalized_sampler(
      x.shape()[1], x.shape()[2], options.align_corners,
      options.mode == GridSampleMode::Nearest, options.padding == GridSamplePadding::Border);
  return sample_at(x, grid, sampler, "grid_sample");
}

Tensor sample_pixels(const Tensor& images, const Tensor& coords, GridSampleMode mode, GridSamplePadding padding) {
  PointSampler s{};
  s.ax = s.ay = 1.0;
  s.nearest = mode == GridSampleMode::Nearest;
  s.border = padding == GridSamplePadding::Border;
  return sample_at(sampling_images(images, "sample_pixels"), coords, s, "sample_pixels");
}

Tensor affine_grid(const Tensor& theta, ImageSize size, bool align_corners) {
  if (size.height <= 0 || size.width <= 0) throw std::invalid_argument("affine_grid: output size must be positive");
  if (!((theta.dim() == 3 && theta.shape()[1] == 2 && theta.shape()[2] == 3) || (theta.dim() == 2 && theta.shape()[1] == 6)))
    throw std::invalid_argument("affine_grid: theta must be [N, 2, 3] or [N, 6], got " + shape_str(theta.shape()));
  const Tensor t = reshape(is_floating(theta.dtype()) ? theta : cast(theta, DType::Float32), {theta.shape()[0], 2, 3});
  Tensor base = empty({1, size.height, size.width, 3}, t.dtype());
  const auto status = datamunge_nn_affine_grid_base(
      size.height, size.width, align_corners, static_cast<int>(t.dtype()),
      base.impl()->storage->bytes.host_data());
  if (status != DATAMUNGE_OK) base::check(status);
  const Tensor target = reshape(base, {1, size.height * size.width, 3});
  return reshape(matmul(target, t, false, true), {theta.shape()[0], size.height, size.width, 2});
}

namespace {

/// @brief Prepare the native stencil layout for the existing deformable API.
datamunge_nn_DeformablePlan deformable_plan(std::int64_t height, std::int64_t width, const DeformableOptions& o) {
  datamunge_nn_DeformablePlan plan{};
  const auto status = datamunge_nn_deformable_plan(
      height, width, o.kernel_h, o.kernel_w, o.stride, o.pad_h, o.pad_w, o.dilation, &plan);
  if (status != DATAMUNGE_OK) base::check(status);
  return plan;
}

} // namespace

ImageSize deformable_output_size(std::int64_t height, std::int64_t width, const DeformableOptions& o) {
  const auto plan = deformable_plan(height, width, o);
  return {plan.height, plan.width};
}

Tensor deformable_sample(const Tensor& images, const Tensor& offsets, const DeformableOptions& o) {
  const Tensor       x   = sampling_images(images, "deformable_sample");
  const std::int64_t N   = x.shape()[0];
  const auto plan = deformable_plan(x.shape()[1], x.shape()[2], o);
  const std::int64_t K = plan.taps;
  const Shape expected{N, plan.height, plan.width, 2 * K};
  if (offsets.shape() != expected)
    throw std::invalid_argument("deformable_sample: offsets must be " + shape_str(expected) +
                                ", got " + shape_str(offsets.shape()));
  const Shape base_shape{1, plan.height, plan.width, K};
  Tensor bx = empty(base_shape, x.dtype()), by = empty(base_shape, x.dtype());
  const auto status = datamunge_nn_deformable_base(
      &plan, static_cast<int>(x.dtype()), bx.impl()->storage->bytes.host_data(),
      by.impl()->storage->bytes.host_data());
  if (status != DATAMUNGE_OK) base::check(status);
  const Tensor pairs = reshape(detail::as_dtype(offsets, x.dtype()), {N, plan.height, plan.width, K, 2});
  const Tensor py = by + select(pairs, 4, 0);
  const Tensor px = bx + select(pairs, 4, 1);
  return sample_pixels(x, stack({px, py}, -1));
}

Tensor deformable_conv2d(const Tensor& images, const Tensor& offsets, const Tensor& filter, const DeformableOptions& o,
                         const Tensor& mask) {
  const std::int64_t C = images.dim() == 4 ? images.shape()[3] : -1;
  if (filter.dim() != 4 || filter.shape()[0] != o.kernel_h || filter.shape()[1] != o.kernel_w || filter.shape()[2] != C)
    throw std::invalid_argument("deformable_conv2d: filter must be [kernel_h, kernel_w, C, Cout], got " +
                                shape_str(filter.shape()));
  Tensor             samples = deformable_sample(images, offsets, o);  // [N, Ho, Wo, K, C]
  // Applying a mask replaces samples. In inference there is no autograd
  // node retaining the old tensor, so a reference to its shape would dangle.
  const Shape        s       = samples.shape();
  const std::int64_t K       = s[3];
  if (mask.defined()) {
    if (mask.shape() != Shape{s[0], s[1], s[2], K})
      throw std::invalid_argument("deformable_conv2d: mask must be " + shape_str({s[0], s[1], s[2], K}) + ", got " +
                                  shape_str(mask.shape()));
    samples = samples * expand_dims(detail::as_dtype(mask, samples.dtype()), 4);
  }
  const Tensor w = reshape(detail::as_dtype(filter, samples.dtype()), {K * C, filter.shape()[3]});
  return reshape(matmul(reshape(samples, {-1, K * C}), w), {s[0], s[1], s[2], filter.shape()[3]});
}

}  // namespace datamunge::nn
