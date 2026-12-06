/// @file params.cpp
/// @brief Weight initializer factories and name-indexed parameter ownership, updates, and persistence.

#include "datamunge/nn/params.hpp"

#include <datamunge/nn/host_storage.h>

#include <datamunge/base/bridge.hpp>
#include <stdexcept>

#include "datamunge/nn/autograd.hpp"
#include "datamunge/nn/io.hpp"
#include "datamunge/nn/ops.hpp"
#include "params_impl.h"
#include "random_impl.hpp"
#include "tensor_impl.h"

namespace datamunge::nn {

// ---- initializers ---------------------------------------------------------------------

namespace init {

std::pair<double, double> fans(const Shape& shape) {
  std::pair<double, double> result{};
  base::check(
      datamunge_nn_initializer_fans({shape.data(), shape.size()}, &result.first, &result.second));
  return result;
}

Initializer zeros() {
  return [](const Shape& s, DType d, Generator&) { return nn::zeros(s, d); };
}
Initializer ones() {
  return [](const Shape& s, DType d, Generator&) { return nn::ones(s, d); };
}
Initializer constant(double value) {
  return [value](const Shape& s, DType d, Generator&) { return nn::full(s, value, d); };
}

namespace {

/// @brief Allocate a Tensor and sample a native initializer using the caller's stream.
Tensor sample(
    datamunge_nn_InitializerKind kind,
    const Shape&                 shape,
    DType                        dtype,
    Generator&                   generator,
    double                       first,
    double                       second) {
  Tensor out = empty(shape, dtype);
  base::check(datamunge_nn_initializer_fill(
      kind,
      {shape.data(), shape.size()},
      static_cast<int>(dtype),
      first,
      second,
      detail::GeneratorAccess::get(generator),
      out.impl()->storage->bytes.host_data()));
  return out;
}

/// @brief Keep the configurable bounds in the initializer's inline callable storage.
template<datamunge_nn_InitializerKind Kind>
Initializer sampled(double first, double second) {
  return [first, second](const Shape& shape, DType dtype, Generator& generator) {
    return sample(Kind, shape, dtype, generator, first, second);
  };
}

/// @brief Construct a stateless callable for computed fan scaling.
template<datamunge_nn_InitializerKind Kind>
Initializer sampled() {
  return [](const Shape& shape, DType dtype, Generator& generator) {
    return sample(Kind, shape, dtype, generator, 0, 0);
  };
}

} // namespace

Initializer uniform(double low, double high) {
  return sampled<DATAMUNGE_NN_INIT_UNIFORM>(low, high);
}
Initializer uniform(double limit) {
  return uniform(-limit, limit);
}
Initializer normal(double stddev, double mean) {
  return sampled<DATAMUNGE_NN_INIT_NORMAL>(mean, stddev);
}
Initializer truncated_normal(double stddev, double mean) {
  return sampled<DATAMUNGE_NN_INIT_TRUNCATED_NORMAL>(mean, stddev);
}

Initializer glorot_uniform() {
  return sampled<DATAMUNGE_NN_INIT_GLOROT_UNIFORM>();
}
Initializer glorot_normal() {
  return sampled<DATAMUNGE_NN_INIT_GLOROT_NORMAL>();
}
Initializer he_uniform() {
  return sampled<DATAMUNGE_NN_INIT_HE_UNIFORM>();
}
Initializer he_normal() {
  return sampled<DATAMUNGE_NN_INIT_HE_NORMAL>();
}
Initializer lecun_uniform() {
  return sampled<DATAMUNGE_NN_INIT_LECUN_UNIFORM>();
}
Initializer lecun_normal() {
  return sampled<DATAMUNGE_NN_INIT_LECUN_NORMAL>();
}

Initializer orthogonal(double gain) {
  return [gain](const Shape& shape, DType dtype, Generator& generator) {
    const datamunge_nn_ShapeSpan dims{shape.data(), shape.size()};
    std::int64_t                 count;
    base::check(datamunge_nn_initializer_orthogonal_size(dims, &count));
    Tensor out = empty(shape, DType::Float64);
    base::check(datamunge_nn_initializer_orthogonal(
        dims, gain, detail::GeneratorAccess::get(generator), out.data_ptr<double>()));
    return cast(out, dtype);
  };
}

}  // namespace init

// ---- ParameterStore ----------------------------------------------------------------------

namespace {

/// @brief Borrow the bytes of a parameter name by its creation-order index.
datamunge_text parameter_name_at(const void* user, std::size_t index) noexcept {
  const auto& name = (*static_cast<const std::vector<std::string>*>(user))[index];
  return datamunge_text_n(name.data(), name.size());
}

/// @brief View the ordered names and their current native name index.
datamunge_nn_ParameterNames parameter_names(
    const std::vector<std::string>& names,
    const std::vector<std::size_t>& buckets) {
  return {buckets.data(), buckets.size(), names.size(), parameter_name_at, &names};
}

/// @brief Borrow shape dimensions for validation in the C store core.
datamunge_nn_ShapeSpan parameter_shape(const Tensor& value) noexcept {
  const auto* impl = value.impl();
  return impl ? datamunge_nn_ShapeSpan{impl->shape.data(), impl->shape.size()}
              : datamunge_nn_ShapeSpan{nullptr, 1};
}

/// @brief Borrow one shape from the ordered vector of owned Tensor handles.
datamunge_nn_ShapeSpan parameter_shape_at(const void* user, std::size_t index) noexcept {
  return parameter_shape((*static_cast<const std::vector<Tensor>*>(user))[index]);
}

/// @brief Supply native algorithms with the wrapper's live parameter metadata.
datamunge_nn_ParameterView parameter_view(
    const std::vector<std::string>& names,
    const std::vector<std::size_t>& buckets,
    const std::vector<Tensor>&      values) {
  return {parameter_names(names, buckets), parameter_shape_at, &values};
}

/// @brief Expose one loaded archive member's name.
datamunge_text archive_name_at(const void* user, std::size_t index) noexcept {
  const auto& name = (*static_cast<const NamedTensors*>(user))[index].first;
  return datamunge_text_n(name.data(), name.size());
}

/// @brief Expose one loaded archive member's shape.
datamunge_nn_ShapeSpan archive_shape_at(const void* user, std::size_t index) noexcept {
  return parameter_shape((*static_cast<const NamedTensors*>(user))[index].second);
}

/// @brief Validate a matched shape using the native operation's diagnostic.
Tensor checked_parameter(const std::string& name, const Shape& shape, const Tensor& existing) {
  if (existing.shape() != shape)
    base::check(datamunge_nn_parameter_shape_error(
        DATAMUNGE_NN_PARAM_LOOKUP,
        datamunge_text_n(name.data(), name.size()),
        parameter_shape(existing),
        {shape.data(), shape.size()}));
  return existing;
}

/// @brief Validate the store dtype and choose its independent initializer stream.
std::uint64_t parameter_seed(std::uint64_t seed, DType dtype) {
  std::uint64_t derived;
  base::check(datamunge_nn_parameter_seed(seed, static_cast<int>(dtype), &derived));
  return derived;
}

/// @brief Bridge a synchronous parameter-order visitor without unwinding through C.
template<typename Visitor>
void visit_parameters(const datamunge_nn_ParameterNames& names, Visitor visit) {
  base::check(datamunge_nn_parameter_visit(
      &names,
      [](void* user, std::size_t index, datamunge_text) {
        return base::guard([&] { (*static_cast<Visitor*>(user))(index); });
      },
      &visit));
}

/// @brief Borrow a Tensor's native layout for copying a flat block.
datamunge_nn_TensorLayout parameter_layout(const TensorImpl& tensor) {
  return {
      tensor.shape.data(),
      tensor.strides.data(),
      tensor.shape.size(),
      tensor.offset,
      tensor.storage->nbytes,
      static_cast<datamunge_nn_DType>(tensor.dtype)};
}

/// @brief Read or update ordered tensor blocks using the existing native storage primitives.
struct ParameterFlatBuffer {
  /// @brief Convert a host tensor directly to its output interval.
  static void read(const Tensor& tensor, double* output, std::size_t count) {
    if (tensor.device().backend != compute::Backend::CPU)
      throw std::logic_error("to_vector: transfer GPU tensors to an explicit CPU context first");
    const auto& impl = *tensor.impl();
    base::check(datamunge_nn_host_cast(
        impl.storage->bytes.host_data(),
        {impl.storage->nbytes, impl.strides.data(), impl.offset},
        static_cast<int>(impl.dtype),
        output,
        count * sizeof(double),
        DATAMUNGE_NN_FLOAT64,
        impl.shape.data(),
        impl.shape.size()));
  }

  /// @brief Write an exact-shape Float64 slice and advance the shared Tensor version.
  static void write(Tensor& tensor, const double* source, std::size_t count) {
    auto&                           impl = *tensor.impl();
    const datamunge_nn_TensorLayout flat{
        impl.shape.data(),
        nullptr,
        impl.shape.size(),
        0,
        count * sizeof(double),
        DATAMUNGE_NN_FLOAT64};
    base::check(datamunge_nn_tensor_copy_host(
        impl.storage->bytes.host_data(),
        parameter_layout(impl),
        source,
        flat,
        false,
        &impl.storage->version));
  }
};

} // namespace

ParameterStore::ParameterStore(std::uint64_t seed, DType dtype)
    : gen_(parameter_seed(seed, dtype)), dtype_(dtype) {}

Tensor ParameterStore::get(const std::string& name, const Shape& shape, const Initializer& initializer) {
  const auto  names = parameter_names(names_, index_);
  const auto  key   = datamunge_text_n(name.data(), name.size());
  std::size_t found, bucket;
  datamunge_nn_parameter_probe(names, key, &found, &bucket, false);
  if (found != names.size)
    return checked_parameter(name, shape, values_[found]);
  Tensor value;
  {
    NoGradGuard guard;
    value = cast(initializer(shape, dtype_, gen_), dtype_).detach().contiguous().clone();
  }
  if (value.shape() != shape)
    base::check(datamunge_nn_parameter_shape_error(
        DATAMUNGE_NN_PARAM_INITIALIZE, key, parameter_shape(value), {shape.data(), shape.size()}));
  value.requires_grad_(true);
  std::size_t capacity;
  base::check(datamunge_nn_parameter_index_capacity(index_.size(), names_.size() + 1, &capacity));
  if (capacity != index_.size()) {
    std::vector<std::size_t> buckets(capacity);
    base::check(datamunge_nn_parameter_index_rebuild(
        buckets.data(), buckets.size(), names_.size(), parameter_name_at, &names_));
    index_.swap(buckets);
  }
  // Initializer callbacks may create other entries before this one is inserted.
  if (names.size != names_.size() || names.capacity != index_.size()) {
    const auto updated = parameter_names(names_, index_);
    datamunge_nn_parameter_probe(updated, key, &found, &bucket, false);
    if (found != updated.size)
      return checked_parameter(name, shape, values_[found]);
  }
  // Owning strings and tensors stay in creation order, without key copies.
  names_.push_back(name);
  try {
    values_.push_back(value);
  } catch (...) {
    names_.pop_back();
    throw;
  }
  index_[bucket] = names_.size();
  return value;
}

std::size_t ParameterStore::find_index(const std::string& name) const {
  const auto  names = parameter_names(names_, index_);
  std::size_t index;
  datamunge_nn_parameter_probe(
      names, datamunge_text_n(name.data(), name.size()), &index, nullptr, false);
  return index;
}

Tensor ParameterStore::at(const std::string& name) const {
  const auto index = find_index(name);
  if (index == values_.size())
    base::check(datamunge_nn_parameter_missing(datamunge_text_n(name.data(), name.size())));
  return values_[index];
}

bool ParameterStore::contains(const std::string& name) const { return find_index(name) != values_.size(); }

void ParameterStore::set(const std::string& name, const Tensor& value) {
  const auto index = find_index(name);
  if (index == values_.size()) {
    get(name, value.shape(), [value](const Shape&, DType d, Generator&) { return cast(value.detach(), d); });
    return;
  }
  Tensor& existing = values_[index];
  if (existing.shape() != value.shape())
    base::check(datamunge_nn_parameter_shape_error(
        DATAMUNGE_NN_PARAM_SET,
        datamunge_text_n(name.data(), name.size()),
        parameter_shape(existing),
        parameter_shape(value)));
  NoGradGuard guard;
  existing.copy_(value.detach());
}

std::vector<Tensor> ParameterStore::parameters() const { return values_; }

std::int64_t ParameterStore::count() const {
  const auto  view = parameter_view(names_, index_, values_);
  std::size_t count;
  const auto status = datamunge_nn_parameter_count_inline(&view, &count, false);
  if (status != DATAMUNGE_OK)
    base::check(status);
  return static_cast<std::int64_t>(count);
}

void ParameterStore::copy_from(const ParameterStore& src, double tau) {
  const auto target = parameter_view(names_, index_, values_);
  const auto source = parameter_view(src.names_, src.index_, src.values_);
  struct CopyContext {
    std::vector<Tensor>&       destination;
    const std::vector<Tensor>& source;
  } context{values_, src.values_};
  NoGradGuard guard;
  base::check(datamunge_nn_parameter_copy(
      &target,
      &source,
      tau,
      [](void* user, std::size_t dst, std::size_t src, double weight, double remainder) {
        return base::guard([&] {
          auto&       ctx    = *static_cast<CopyContext*>(user);
          auto&       mine   = ctx.destination[dst];
          const auto& theirs = ctx.source[src];
          if (weight == 1.0)
            mine.copy_(theirs);
          else
            mine.copy_(add(mul(theirs.detach(), weight), mul(mine.detach(), remainder)));
        });
      },
      &context));
}

ParameterStore ParameterStore::clone() const {
  ParameterStore out(0, dtype_);
  out.gen_ = gen_;
  visit_parameters(parameter_names(names_, index_), [&](std::size_t index) {
    out.set(names_[index], values_[index]);
  });
  return out;
}

ParameterStore ParameterStore::to(const compute::Context& context) const {
  ParameterStore out(0, dtype_);
  out.gen_ = gen_;
  NoGradGuard guard;
  visit_parameters(parameter_names(names_, index_), [&](std::size_t index) {
    const Tensor moved = values_[index].detach().to(context);
    out.get(
        names_[index], moved.shape(), [moved](const Shape&, DType, Generator&) { return moved; });
  });
  return out;
}

std::vector<double> ParameterStore::flatten() const {
  std::vector<double> out;
  const auto          view = parameter_view(names_, index_, values_);
  struct ReadContext {
    const std::vector<Tensor>& tensors;
    std::vector<double>&       result;
  } context{values_, out};
  base::check(datamunge_nn_parameter_flat(
      &view,
      [](void* user, std::size_t count) {
        return base::guard([&] { static_cast<ReadContext*>(user)->result.resize(count); });
      },
      [](void* user, std::size_t index, std::size_t offset, std::size_t count) {
        return base::guard([&] {
          auto& ctx = *static_cast<ReadContext*>(user);
          ParameterFlatBuffer::read(
              ctx.tensors[index], count ? ctx.result.data() + offset : nullptr, count);
        });
      },
      &context));
  return out;
}

void ParameterStore::unflatten(const std::vector<double>& values) {
  const auto view = parameter_view(names_, index_, values_);
  struct WriteContext {
    std::vector<Tensor>&       tensors;
    const std::vector<double>& input;
  } context{values_, values};
  NoGradGuard guard;
  base::check(datamunge_nn_parameter_flat(
      &view,
      [](void* user, std::size_t count) {
        return datamunge_nn_parameter_check_flat(
            static_cast<WriteContext*>(user)->input.size(), count);
      },
      [](void* user, std::size_t index, std::size_t offset, std::size_t count) {
        return base::guard([&] {
          auto& ctx = *static_cast<WriteContext*>(user);
          ParameterFlatBuffer::write(
              ctx.tensors[index], count ? ctx.input.data() + offset : nullptr, count);
        });
      },
      &context));
}

void ParameterStore::zero_grad() {
  visit_parameters(
      parameter_names(names_, index_), [&](std::size_t index) { values_[index].zero_grad(); });
}

void ParameterStore::save(const std::string& path) const {
  NamedTensors arrays;
  arrays.reserve(names_.size());
  visit_parameters(parameter_names(names_, index_), [&](std::size_t index) {
    arrays.emplace_back(names_[index], values_[index].detach());
  });
  save_npz(path, arrays);
}

void ParameterStore::load(const std::string& path, bool strict) {
  const NamedTensors arrays = load_npz(path);
  const auto                       store  = parameter_view(names_, index_, values_);
  const datamunge_nn_ParameterView archive{
      {nullptr, 0, arrays.size(), archive_name_at, &arrays}, archive_shape_at, &arrays};
  struct LoadContext {
    ParameterStore&     store;
    const NamedTensors& arrays;
  } context{*this, arrays};
  base::check(datamunge_nn_parameter_load(
      &store,
      &archive,
      datamunge_text_n(path.data(), path.size()),
      strict,
      [](void* user, std::size_t index, datamunge_text) {
        return base::guard([&] {
          auto& ctx                 = *static_cast<LoadContext*>(user);
          const auto& [name, value] = ctx.arrays[index];
          ctx.store.set(name, value);
        });
      },
      &context));
}

}  // namespace datamunge::nn
