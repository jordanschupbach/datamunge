/// @file random.cpp
/// @brief Tensor allocation and views for the native NN samplers.

#include "datamunge/nn/random.hpp"

#include <datamunge/base/bridge.hpp>
#include <datamunge/nn/ops.hpp>

#include "random_impl.hpp"
#include "random_impl.h"

namespace datamunge::nn {

namespace {

/// @brief Allocate an owning floating tensor and fill it in row-major order.
Tensor fill_float(const Shape& shape, DType dtype, Generator& gen,
                  datamunge_nn_RandomDistribution distribution, double first, double second) {
  Tensor out = empty(shape, dtype);
  if (!is_floating(dtype)) throw std::invalid_argument("random: expected a float tensor, got " + dtype_name(dtype));
  base::check(datamunge_nn_random_fill(detail::GeneratorAccess::get(gen), static_cast<int>(dtype),
                                      distribution, first, second, out.impl()->storage->bytes.host_data(),
                                      static_cast<std::size_t>(out.numel())));
  return out;
}

/// @brief Prepare a packed CPU view while retaining the sampler's transfer diagnostic.
Tensor packed_cpu(const Tensor& input) {
  if (input.device().backend != compute::Backend::CPU)
    throw std::logic_error("to_vector: transfer GPU tensors to an explicit CPU context first");
  return input.contiguous();
}

/// @brief Borrow the first input element, including a contiguous slice's offset.
const void* input_data(const Tensor& packed) {
  if (packed.numel() == 0) return nullptr;
  return packed.impl()->storage->bytes.host_data() +
         static_cast<std::size_t>(packed.offset()) * dtype_size(packed.dtype());
}

}  // namespace

Generator::Generator(std::uint64_t s) { seed(s); }

void Generator::seed(std::uint64_t s) { datamunge_nn_Generator_seed(&native_, s); }

std::uint64_t Generator::next_u64() { return datamunge_random_xoshiro_next_inline(&native_.engine); }

double Generator::uniform01() { return datamunge_nn_uniform_inline(&native_); }

double Generator::normal() { return datamunge_nn_normal_inline(&native_); }

std::uint64_t Generator::below(std::uint64_t n) {
  if (n == 0) throw std::invalid_argument("Generator::below: n must be positive");
  return datamunge_nn_below_inline(&native_, n, datamunge_nn_random_cutoff(n));
}

Generator& default_generator() {
  /// @brief Shared deterministic stream, initialized once; callers serialize concurrent mutation.
  static Generator gen(0x5eed);
  return gen;
}

void manual_seed(std::uint64_t seed) { default_generator().seed(seed); }

Tensor uniform(const Shape& shape, double low, double high, Generator& gen, DType dtype) {
  return fill_float(shape, dtype, gen, DATAMUNGE_NN_UNIFORM, low, high);
}
Tensor uniform(const Shape& shape, double low, double high, DType dtype) {
  return uniform(shape, low, high, default_generator(), dtype);
}

Tensor normal(const Shape& shape, double mean, double stddev, Generator& gen, DType dtype) {
  return fill_float(shape, dtype, gen, DATAMUNGE_NN_NORMAL, mean, stddev);
}
Tensor normal(const Shape& shape, double mean, double stddev, DType dtype) {
  return normal(shape, mean, stddev, default_generator(), dtype);
}

Tensor truncated_normal(const Shape& shape, double mean, double stddev, Generator& gen, DType dtype) {
  return fill_float(shape, dtype, gen, DATAMUNGE_NN_TRUNCATED_NORMAL, mean, stddev);
}
Tensor truncated_normal(const Shape& shape, double mean, double stddev, DType dtype) {
  return truncated_normal(shape, mean, stddev, default_generator(), dtype);
}

Tensor randint(const Shape& shape, std::int64_t low, std::int64_t high, Generator& gen) {
  if (high <= low) throw std::invalid_argument("randint: need low < high");
  Tensor out = empty(shape, DType::Int64);
  base::check(datamunge_nn_randint(detail::GeneratorAccess::get(gen), low, high, out.data_ptr<std::int64_t>(),
                                  static_cast<std::size_t>(out.numel())));
  return out;
}
Tensor randint(const Shape& shape, std::int64_t low, std::int64_t high) {
  return randint(shape, low, high, default_generator());
}

Tensor bernoulli(const Tensor& p, Generator& gen) {
  const Tensor probs = packed_cpu(cast(p.detach(), to_floating(p.dtype())));
  Tensor out = empty(probs.shape(), probs.dtype());
  base::check(datamunge_nn_bernoulli_probabilities(
      detail::GeneratorAccess::get(gen), input_data(probs), static_cast<int>(probs.dtype()),
      out.impl()->storage->bytes.host_data(), static_cast<std::size_t>(out.numel())));
  return out;
}
Tensor bernoulli(const Tensor& p) { return bernoulli(p, default_generator()); }

Tensor bernoulli(const Shape& shape, double p, Generator& gen, DType dtype) {
  return fill_float(shape, dtype, gen, DATAMUNGE_NN_BERNOULLI, p, 0.0);
}
Tensor bernoulli(const Shape& shape, double p, DType dtype) { return bernoulli(shape, p, default_generator(), dtype); }

Tensor categorical(const Tensor& logits, std::int64_t num_samples, Generator& gen) {
  if (logits.dim() != 2) throw std::invalid_argument("categorical: logits must be [batch, classes]");
  const auto batch = logits.shape()[0];
  const auto classes = logits.shape()[1];
  const Tensor packed = packed_cpu(logits.detach());
  Tensor out = empty({batch, num_samples}, DType::Int64);
  base::check(datamunge_nn_categorical(
      detail::GeneratorAccess::get(gen), input_data(packed), static_cast<int>(packed.dtype()),
      static_cast<std::size_t>(batch), static_cast<std::size_t>(classes), static_cast<std::size_t>(num_samples),
      out.data_ptr<std::int64_t>()));
  return out;
}
Tensor categorical(const Tensor& logits, std::int64_t num_samples) {
  return categorical(logits, num_samples, default_generator());
}

Tensor multinomial(const Tensor& probs, std::int64_t num_samples, bool replacement, Generator& gen) {
  if (probs.dim() != 1 && probs.dim() != 2) throw std::invalid_argument("multinomial: probs must be 1-D or 2-D");
  const bool one_d = probs.dim() == 1;
  const auto batch = one_d ? 1 : probs.shape()[0];
  const auto classes = probs.shape().back();
  if (!replacement && num_samples > classes)
    throw std::invalid_argument("multinomial: cannot draw more samples than classes without replacement");
  const Tensor packed = packed_cpu(probs.detach());
  Tensor out = empty(one_d ? Shape{num_samples} : Shape{batch, num_samples}, DType::Int64);
  base::check(datamunge_nn_multinomial(
      detail::GeneratorAccess::get(gen), input_data(packed), static_cast<int>(packed.dtype()),
      static_cast<std::size_t>(batch), static_cast<std::size_t>(classes), static_cast<std::size_t>(num_samples),
      replacement, out.data_ptr<std::int64_t>()));
  return out;
}
Tensor multinomial(const Tensor& probs, std::int64_t num_samples, bool replacement) {
  return multinomial(probs, num_samples, replacement, default_generator());
}

Tensor permutation(std::int64_t n, Generator& gen) {
  if (n < 0) throw std::length_error("permutation: length must be nonnegative");
  Tensor out = empty({n}, DType::Int64);
  base::check(datamunge_nn_permutation(detail::GeneratorAccess::get(gen), out.data_ptr<std::int64_t>(),
                                      static_cast<std::size_t>(n)));
  return out;
}
Tensor permutation(std::int64_t n) { return permutation(n, default_generator()); }

Tensor shuffle(const Tensor& x, Generator& gen) {
  if (x.dim() < 1) throw std::invalid_argument("shuffle: need rank >= 1");
  return gather(x, permutation(x.shape()[0], gen), 0);
}

}  // namespace datamunge::nn
