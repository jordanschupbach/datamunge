/// @file bar_images.cpp
/// @brief Adapt the original standard-library random stream to native bar-image generation.

#include <datamunge/nn/bar_images.h>

#include <algorithm>
#include <datamunge/base/bridge.hpp>
#include <datamunge/nn/bar_images.hpp>
#include <random>

namespace datamunge::nn {

/// @brief Private standard-library sampling adapters.
namespace {

/// @brief Retain the engine and the position distribution for the whole batch.
struct Sampling {
  std::mt19937_64 engine; ///< Shared engine for positions, noise, and the final shuffle.
  std::uniform_int_distribution<std::int64_t> positions; ///< Original bounded position mapping.
};

/// @brief Draw a position with the original uniform-integer distribution.
datamunge_status position(void* user, std::int64_t, std::int64_t, std::int64_t* out) {
  return base::guard([&] {
    auto& rng = *static_cast<Sampling*>(user);
    *out      = rng.positions(rng.engine);
  });
}

/// @brief Draw one row-major image with a fresh normal-distribution cache.
datamunge_status noise(void* user, double stddev, double* out, std::size_t count) {
  return base::guard([&] {
    auto&                            engine = static_cast<Sampling*>(user)->engine;
    std::normal_distribution<double> sample(0.0, stddev);
    for (std::size_t i = 0; i < count; ++i)
      out[i] = sample(engine);
  });
}

/// @brief Shuffle all IDs with the platform's original standard-library algorithm.
datamunge_status shuffle(void* user, std::int64_t* out, std::size_t count) {
  return base::guard([&] { std::shuffle(out, out + count, static_cast<Sampling*>(user)->engine); });
}

/// @brief Borrow the packed address of a floating output.
void* pixels(Tensor& tensor) {
  if (tensor.dtype() == DType::Float32)
    return tensor.data_ptr<float>();
  return tensor.data_ptr<double>();
}

} // namespace

BarImageBatch make_bar_images(std::int64_t per_class, std::uint64_t seed, BarImageOptions options) {
  const datamunge_nn_BarImageOptions native{
      options.side,
      options.thickness,
      options.min_position,
      options.max_position,
      options.noise_stddev,
      static_cast<int>(options.dtype)};
  datamunge_nn_BarImagePlan plan{};
  base::check(datamunge_nn_bar_image_plan(per_class, native, &plan));
  const Shape   image_shape{plan.rows, options.side, options.side, 1};
  BarImageBatch out{
      empty(image_shape, options.dtype),
      empty({plan.rows}, DType::Int64),
      empty({plan.rows}, DType::Int64),
      empty(image_shape, options.dtype),
      std::vector<std::int64_t>(static_cast<std::size_t>(plan.rows))};
  Sampling sampling{
      std::mt19937_64(seed),
      std::uniform_int_distribution<std::int64_t>(options.min_position, plan.last_position)};
  const datamunge_nn_BarImageRandom  random{&sampling, position, noise, shuffle};
  const datamunge_nn_BarImageBuffers buffers{
      pixels(out.images),
      pixels(out.object_mask),
      out.labels.data_ptr<std::int64_t>(),
      out.positions.data_ptr<std::int64_t>(),
      out.shuffled_rows.data()};
  base::check(datamunge_nn_make_bar_images(per_class, native, &random, buffers));
  return out;
}

} // namespace datamunge::nn
