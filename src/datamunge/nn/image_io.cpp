// Tensor <-> image::Image conversion, sample sheets and PNG output.

#include "datamunge/nn/image_io.hpp"

#include <datamunge/base/bridge.hpp>
#include <datamunge/nn/image_io.h>

#include "datamunge/image/png.hpp"
#include "detail.hpp"

namespace datamunge::nn {

namespace {

/// @brief Borrow packed host values at the tensor's logical offset.
const uint8_t* packed_data(const Tensor& tensor) {
  const auto* storage = tensor.impl()->storage->bytes.host_data();
  return storage ? storage + tensor.offset() * dtype_size(tensor.dtype()) : nullptr;
}

}  // namespace

image::Image to_image(const Tensor& x, double low, double high) {
  if (!(high > low)) throw std::invalid_argument("to_image: need high > low");
  const auto& shape = x.shape();
  int width = 0, height = 0;
  datamunge_image_ImageMode mode{};
  const auto status = datamunge_nn_image_dimensions(shape.data(), shape.size(), &width, &height, &mode);
  if (status == DATAMUNGE_INVALID_ARGUMENT &&
      std::string_view(datamunge_last_error()) == "to_image: expected [H, W], [H, W, C] or [1, H, W, C]")
    throw std::invalid_argument(std::string(datamunge_last_error()) + ", got " + shape_str(shape));
  if (status != DATAMUNGE_OK) base::check(status);
  image::Image result(width, height, static_cast<image::ImageMode>(mode));
  if (x.device().backend != compute::Backend::CPU)
    throw std::logic_error("to_vector: transfer GPU tensors to an explicit CPU context first");

  NoGradGuard guard;
  const Tensor source = x.contiguous();
  const auto converted = datamunge_nn_image_to_u8(
      packed_data(source), result.data().size(), static_cast<int>(source.dtype()), low, high, result.data().data());
  if (converted != DATAMUNGE_OK) base::check(converted);
  return result;
}

Tensor from_image(const image::Image& img, DType dtype) {
  const Shape shape{img.height(), img.width(), img.channels()};
  const auto& pixels = img.data();
  if (static_cast<std::size_t>(shape_numel(shape)) != pixels.size())
    throw std::invalid_argument("from_vector: " + std::to_string(pixels.size()) + " values do not fill shape " +
                                shape_str(shape));
  if (!dtype_size(dtype)) throw std::logic_error("nn: unknown dtype");
  Tensor result = empty(shape, dtype);
  const auto status = datamunge_nn_image_from_u8(
      pixels.data(), pixels.size(), static_cast<int>(dtype), result.impl()->storage->bytes.host_data());
  if (status != DATAMUNGE_OK) base::check(status);
  return result;
}

Tensor image_grid(const Tensor& batch, std::int64_t cols, std::int64_t padding, double pad_value, std::int64_t scale) {
  NoGradGuard guard;
  const auto& shape = batch.shape();
  datamunge_nn_ImageGridPlan plan{};
  const auto planned = datamunge_nn_image_grid_plan(shape.data(), shape.size(), cols, padding, scale, &plan);
  if (planned == DATAMUNGE_INVALID_ARGUMENT &&
      std::string_view(datamunge_last_error()) == "image_grid: expected a nonempty [N, H, W, C] or [N, H, W] batch")
    throw std::invalid_argument(std::string(datamunge_last_error()) + ", got " + shape_str(shape));
  if (planned != DATAMUNGE_OK) base::check(planned);
  Tensor result = empty({plan.shape[0], plan.shape[1], plan.shape[2]}, batch.dtype());
  const Tensor source = batch.contiguous();
  const auto status = datamunge_nn_image_grid_packed(
      &plan, packed_data(source), static_cast<int>(source.dtype()), pad_value,
      result.impl()->storage->bytes.host_data());
  if (status == DATAMUNGE_INVALID_ARGUMENT &&
      std::string_view(datamunge_last_error()) == "scalar outside integral dtype range")
    throw std::invalid_argument("full: scalar outside integral dtype range");
  if (status != DATAMUNGE_OK) base::check(status);
  return result;
}

void save_png(const Tensor& x, const std::string& path, double low, double high) {
  image::write_png(to_image(x, low, high), path);
}

void save_image_grid(const Tensor& batch, const std::string& path, std::int64_t cols, double low, double high,
                     std::int64_t padding, double pad_value, std::int64_t scale) {
  save_png(image_grid(batch, cols, padding, pad_value, scale), path, low, high);
}

}  // namespace datamunge::nn
