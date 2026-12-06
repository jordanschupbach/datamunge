/// @file tensor.cpp
/// @brief Tensor allocation, storage access, metadata, in-place updates, and rendering.

#include "datamunge/nn/tensor.hpp"

#include <datamunge/base/bridge.hpp>
#include <datamunge/nn/device_storage.h>
#include <datamunge/nn/host_storage.h>

#include <cstring>
#include <iomanip>
#include <locale>
#include <sstream>

#include "datamunge/nn/autograd.hpp"
#include "datamunge/nn/ops.hpp"
#include "../compute/context_impl.hpp"
#include "detail.hpp"
#include "dtype_impl.h"
#include "shape_impl.h"
#include "device_storage_impl.h"
#include "tensor_impl.h"
#include "device_storage.hpp"

static_assert(sizeof(bool) == 1, "nn stores bool tensors as one byte per element");

namespace datamunge::nn {

std::string dtype_name(DType dtype) { return datamunge_nn_dtype_name(static_cast<int>(dtype)); }

std::size_t dtype_size(DType dtype) { return datamunge_nn_dtype_size_inline(static_cast<int>(dtype)); }

std::int64_t shape_numel(const Shape& shape) {
  std::int64_t count = 0;
  const auto status = datamunge_nn_shape_numel_inline(shape.data(), shape.size(), &count);
  if (status == DATAMUNGE_INVALID_ARGUMENT)
    throw std::invalid_argument("negative dimension in shape " + shape_str(shape));
  if (status != DATAMUNGE_OK)
    base::check(status);
  return count;
}

std::string shape_str(const Shape& shape) {
  std::string out = "[";
  for (std::size_t i = 0; i < shape.size(); ++i) {
    if (i)
      out += ", ";
    out += std::to_string(shape[i]);
  }
  return out + "]";
}

Shape contiguous_strides(const Shape& shape) {
  Shape strides(shape.size());
  const auto status = datamunge_nn_contiguous_strides_inline(shape.data(), shape.size(), strides.data());
  if (status != DATAMUNGE_OK)
    base::check(status);
  return strides;
}

Storage::Storage(std::size_t n) : Storage(n, detail::default_tensor_context()) {}
Storage::Storage(std::size_t n, const compute::Context& owner) : context(owner), nbytes(n) {
  using compute::detail::ContextAccess;
  datamunge_compute_Buffer native{};
  const auto status = datamunge_nn_storage_allocate(ContextAccess::context(context), n, &native);
  if (status != DATAMUNGE_OK)
    base::check(status);
  bytes = ContextAccess::take_buffer(native);
}

namespace {

/// @brief Wrap a native accounted allocation while retaining the public Storage fields.
class TrackedStorage final : public Storage {
 public:
  TrackedStorage(std::size_t size, const compute::Context& context) : Storage(size, context) {
    datamunge_nn_storage_owner_charge(static_cast<std::int64_t>(size), &owner_);
  }

  ~TrackedStorage() { datamunge_nn_storage_owner_release(&owner_); }

 private:
  datamunge_nn_StorageOwner owner_{};
};

/// Borrow CPU storage geometry without changing its ownership.
datamunge_nn_HostLayout host_layout(const Tensor& tensor, const std::int64_t* strides) {
  return {tensor.impl()->storage->bytes.size(), strides, tensor.offset()};
}

/// @brief Borrow the metadata used by native host operations.
datamunge_nn_TensorLayout tensor_layout(const TensorImpl& impl) {
  return {impl.shape.data(), impl.strides.data(), impl.shape.size(), impl.offset,
          impl.storage->bytes.size(), static_cast<datamunge_nn_DType>(impl.dtype)};
}

} // namespace

namespace detail {

void throw_dtype_mismatch(const char* what, DType have, DType want) {
  throw std::invalid_argument(
      std::string(what) + ": tensor is " + dtype_name(have) + ", requested " + dtype_name(want));
}

void throw_undefined(const char* what) {
  throw std::logic_error(std::string(what) + ": use of an undefined tensor");
}

double read_as_double(const TensorImpl& impl, std::int64_t element_offset) {
  const unsigned char* base = impl.storage->bytes.host_data();
  const auto width = dtype_size(impl.dtype);
  if (!width)
    throw std::logic_error("nn: unknown dtype");
  return datamunge_nn_dtype_read_f64_inline(
      base + static_cast<std::size_t>(element_offset) * width, static_cast<int>(impl.dtype));
}

Tensor cast_raw(const Tensor& x, DType dtype) {
  const auto source_dtype = x.dtype();
  if (source_dtype == dtype)
    return x;
  if (static_cast<unsigned int>(source_dtype) > DATAMUNGE_NN_FLOAT64 ||
      static_cast<unsigned int>(dtype) > DATAMUNGE_NN_FLOAT64)
    throw std::logic_error("nn: unknown dtype");

  const auto& shape = x.shape();
  Tensor out = empty(shape, dtype);
  auto* destination = out.impl()->storage->bytes.host_data();
  const auto* source = x.impl()->storage->bytes.host_data();
  const auto status = datamunge_nn_host_cast(
      source, host_layout(x, x.strides().data()), static_cast<int>(source_dtype),
      destination, out.impl()->storage->bytes.size(), static_cast<int>(dtype), shape.data(), shape.size());
  if (status != DATAMUNGE_OK)
    base::check(status);
  return out;
}

} // namespace detail

// ---- Tensor members ----------------------------------------------------------------

std::int64_t Tensor::size(std::int64_t axis) const {
  return shape()[static_cast<std::size_t>(detail::normalize_axis(axis, dim(), "Tensor::size"))];
}

bool Tensor::is_contiguous() const {
  const auto& dimensions = shape();
  return datamunge_nn_shape_is_contiguous_inline(dimensions.data(), strides().data(), dimensions.size(), false);
}

double Tensor::at(const std::vector<std::int64_t>& index) const {
  const auto& impl = checked();
  const auto dtype = static_cast<datamunge_nn_DType>(impl.dtype);
  const auto layout = tensor_layout(impl);
  std::size_t offset = 0;
  const auto status = datamunge_nn_tensor_byte_offset_inline(layout, index.data(), index.size(), &offset);
  if (status != DATAMUNGE_OK)
    base::check(status);
  const auto* data = impl.storage->bytes.host_data();
  return datamunge_nn_dtype_read_f64_inline(data + offset, dtype);
}

namespace {

/// Copy tensor elements into an independent packed allocation.
Tensor pack_tensor(const Tensor& source) {
  if (source.device().backend != compute::Backend::CPU)
    return detail::pack_device(source);
  const auto width = dtype_size(source.dtype());
  if (!width)
    throw std::logic_error("nn: unknown dtype");
  Tensor out = empty(source.shape(), source.dtype());
  const auto& input = source.impl()->storage->bytes;
  auto& output = out.impl()->storage->bytes;
  const auto status = datamunge_nn_host_pack(
      input.host_data(), host_layout(source, source.strides().data()),
      output.host_data(), output.size(), width, source.shape().data(), source.shape().size());
  if (status != DATAMUNGE_OK)
    base::check(status);
  return out;
}

} // namespace

Tensor Tensor::contiguous() const {
  if (is_contiguous())
    return *this;
  Tensor out = pack_tensor(*this);
  record(
      "Contiguous", {*this}, {out}, [](const std::vector<Tensor>& g, const std::vector<Tensor>&) {
        return std::vector<Tensor>{g[0]};
      });
  return out;
}

Tensor Tensor::clone() const {
  Tensor out = pack_tensor(*this);
  record("Clone", {*this}, {out}, [](const std::vector<Tensor>& g, const std::vector<Tensor>&) {
    return std::vector<Tensor>{g[0]};
  });
  return out;
}

Tensor Tensor::to(const compute::Context& destination) const {
  Tensor     out;
  const auto source_context = context();
  {
    NoGradGuard guard;
    if (device().backend != compute::Backend::CPU && source_context.shares_with(destination))
      out = detail::pack_device(*this);
    else {
      using compute::detail::ContextAccess;
      const auto source = contiguous();
      out = empty(shape(), dtype(), destination);
      const auto& target = *out.impl()->storage;
      base::check(datamunge_nn_storage_transfer(
          ContextAccess::context(source_context), ContextAccess::buffer(source.impl()->storage->bytes),
          static_cast<std::size_t>(source.offset()) * dtype_size(dtype()),
          ContextAccess::context(destination), ContextAccess::buffer(target.bytes), target.nbytes));
    }
  }
  record(
      "ToDevice",
      {*this},
      {out},
      [source_context](const std::vector<Tensor>& g, const std::vector<Tensor>&) {
        return std::vector<Tensor>{g[0].to(source_context)};
      });
  return out;
}

Tensor Tensor::to(DType dtype) const {
  return cast(*this, dtype);
}

Tensor Tensor::detach() const {
  const auto& impl = checked();
  return detail::make_view(*this, impl.shape, impl.strides, impl.offset);
}

Tensor& Tensor::requires_grad_(bool value) {
  auto& impl = checked();
  if (value && !is_floating(impl.dtype))
    throw std::invalid_argument(
        "requires_grad_: only float tensors can require gradients, this one is " +
        dtype_name(impl.dtype));
  if (!value && impl.grad_fn)
    throw std::invalid_argument("requires_grad_(false) on a non-leaf tensor; use detach() instead");
  impl.requires_grad = value;
  return *this;
}

Tensor Tensor::grad() const {
  return checked().grad ? Tensor(checked().grad) : Tensor();
}

void Tensor::set_grad(const Tensor& grad) {
  if (grad.defined() && grad.shape() != shape())
    throw std::invalid_argument(
        "set_grad: gradient shape " + shape_str(grad.shape()) + " does not match tensor shape " +
        shape_str(shape()));
  if (grad.defined() &&
      (grad.device().backend != device().backend ||
       (device().backend != compute::Backend::CPU && !grad.context().shares_with(context()))))
    throw std::invalid_argument("set_grad: gradient device differs from tensor device");
  checked().grad = grad.impl_ptr();
}

void Tensor::zero_grad() {
  checked().grad.reset();
}

std::string Tensor::grad_fn_name() const {
  return checked().grad_fn ? checked().grad_fn->name() : std::string();
}

void Tensor::backward(const Tensor& grad_output, bool retain_graph, bool create_graph) const {
  nn::backward(
      {*this},
      grad_output.defined() ? std::vector<Tensor>{grad_output} : std::vector<Tensor>{},
      retain_graph,
      create_graph);
}

namespace {

/// @brief Rejects mutation of a tracked tensor while grad mode is enabled.
/// @throws std::logic_error If callers need to install a NoGradGuard before updating.
void check_inplace(const Tensor& t, const char* what) {
  if (t.requires_grad() && is_grad_enabled())
    throw std::logic_error(
        std::string(what) +
        ": in-place update of a tensor that requires grad while grad mode is on; wrap it in "
        "NoGradGuard");
}

} // namespace

Tensor& Tensor::copy_(const Tensor& src) {
  check_inplace(*this, "copy_");
  const auto source_dtype = src.dtype();
  const auto& source = *src.impl();
  auto& target = checked();
  if (!dtype_size(source_dtype) || !dtype_size(target.dtype))
    throw std::logic_error("nn: unknown dtype");
  if (!datamunge_nn_tensor_broadcasts_into(
          source.shape.data(), source.shape.size(), target.shape.data(), target.shape.size()))
    throw std::invalid_argument(
        "copy_: source shape " + shape_str(source.shape) + " does not broadcast to " + shape_str(target.shape));
  auto* dst = target.storage->bytes.host_data();
  const auto* input = source.storage->bytes.host_data();
  base::check(datamunge_nn_tensor_copy_host(dst, tensor_layout(target), input, tensor_layout(source),
                                           target.storage == source.storage, &target.storage->version));
  return *this;
}

Tensor& Tensor::fill_(double value) {
  check_inplace(*this, "fill_");
  auto& impl = checked();
  auto* output = impl.storage->bytes.host_data();
  base::check(datamunge_nn_tensor_fill_host(output, tensor_layout(impl), value, &impl.storage->version));
  return *this;
}

Tensor& Tensor::add_(const Tensor& other, double alpha) {
  check_inplace(*this, "add_");
  Tensor updated;
  {
    NoGradGuard guard;
    updated = alpha == 1.0 ? add(detach(), other.detach())
                           : add(detach(), mul(other.detach(), scalar_like(alpha, other)));
  }
  return copy_(updated);
}

Tensor& Tensor::mul_(const Tensor& other) {
  check_inplace(*this, "mul_");
  Tensor updated;
  {
    NoGradGuard guard;
    updated = mul(detach(), other.detach());
  }
  return copy_(updated);
}

Tensor& Tensor::mul_(double value) {
  return mul_(scalar_like(value, *this));
}

Tensor Tensor::reshape(const Shape& shape) const {
  return nn::reshape(*this, shape);
}
Tensor Tensor::transpose(const std::vector<std::int64_t>& perm) const {
  return nn::transpose(*this, perm);
}
Tensor Tensor::sum(const std::vector<std::int64_t>& axes, bool keepdims) const {
  return nn::sum(*this, axes, keepdims);
}
Tensor Tensor::mean(const std::vector<std::int64_t>& axes, bool keepdims) const {
  return nn::mean(*this, axes, keepdims);
}

// ---- printing ------------------------------------------------------------------------

namespace {

/// @brief Preserve floating formatting for callers with a custom C++ locale.
datamunge_status format_localized_tensor_value(void*, double value, datamunge_text_buffer* text) noexcept {
  return base::guard([&] {
    std::ostringstream os;
    os << std::setprecision(6) << value;
    const auto rendered = os.str();
    datamunge_text_append(text, datamunge_text_n(rendered.data(), rendered.size()));
  });
}

} // namespace

std::string Tensor::values_str(std::int64_t max_elements) const {
  const auto& impl = checked();
  const auto layout = tensor_layout(impl);
  const auto count = numel();
  if (!count)
    if (const auto* literal = datamunge_nn_tensor_empty_text(layout.shape, layout.rank, max_elements))
      return literal;
  const auto* storage = count ? impl.storage->bytes.host_data() : nullptr;
  const bool localized = is_floating(impl.dtype) && std::locale() != std::locale::classic();
  char* rendered = nullptr;
  std::size_t length = 0;
  base::check(datamunge_nn_tensor_values_string(
      storage, layout, max_elements, localized ? format_localized_tensor_value : nullptr, nullptr, &rendered, &length));
  const base::CBuffer<char> owned(rendered);
  return std::string(owned.get(), length);
}

std::string Tensor::str(std::int64_t max_elements) const {
  if (!defined())
    return "Tensor(undefined)";
  std::string out = dtype_name(dtype()) + shape_str(shape()) + " " + values_str(max_elements);
  if (requires_grad())
    out += grad_fn_name().empty() ? " (requires_grad)" : " (grad_fn=" + grad_fn_name() + ")";
  return out;
}

std::ostream& operator<<(std::ostream& out, const Tensor& tensor) {
  return out << tensor.str();
}

// ---- factories ------------------------------------------------------------------------

Tensor empty(const Shape& shape, DType dtype) {
  return empty(shape, dtype, detail::default_tensor_context());
}
Tensor empty(const Shape& shape, DType dtype, const compute::Context& context) {
  Shape strides(shape.size());
  std::size_t nbytes = 0;
  const auto status = datamunge_nn_tensor_dense_layout(
      shape.data(), shape.size(), static_cast<int>(dtype), strides.data(), &nbytes);
  if (status == DATAMUNGE_INVALID_ARGUMENT && dtype_size(dtype))
    throw std::invalid_argument("negative dimension in shape " + shape_str(shape));
  if (status != DATAMUNGE_OK)
    base::check(status);
  auto impl = std::make_shared<TensorImpl>();
  impl->storage = std::make_shared<TrackedStorage>(nbytes, context);
  impl->shape   = shape;
  impl->strides = std::move(strides);
  impl->dtype   = dtype;
  return Tensor(std::move(impl));
}
Tensor zeros(const Shape& shape, DType dtype) {
  return zeros(shape, dtype, detail::default_tensor_context());
}
Tensor zeros(const Shape& shape, DType dtype, const compute::Context& context) {
  Tensor out = empty(shape, dtype, context);
  context.fill(out.impl()->storage->bytes, 0);
  return out;
}
Tensor full(const Shape& shape, double value, DType dtype) {
  return full(shape, value, dtype, detail::default_tensor_context());
}
Tensor full(const Shape& shape, double value, DType dtype, const compute::Context& context) {
  Tensor out = empty(shape, dtype, context);
  std::uint8_t pattern[8];
  const auto encoded = datamunge_nn_dtype_scalar_pattern_inline(static_cast<int>(dtype), value, true, pattern);
  if (encoded != DATAMUNGE_OK)
    throw std::invalid_argument("full: scalar outside integral dtype range");
  const auto width = dtype_size(dtype);
  if (context.device().backend == compute::Backend::CPU) {
    auto* output = out.impl()->storage->bytes.host_data();
    const auto status = datamunge_nn_host_fill(
        output, host_layout(out, nullptr), pattern, width, shape.data(), shape.size());
    if (status != DATAMUNGE_OK)
      base::check(status);
  } else {
    detail::fill_device(out, pattern, width);
  }
  return out;
}
Tensor ones(const Shape& shape, DType dtype) {
  return full(shape, 1.0, dtype);
}
Tensor zeros_like(const Tensor& like) {
  return zeros(like.shape(), like.dtype(), like.context());
}
Tensor ones_like(const Tensor& like) {
  return full(like.shape(), 1.0, like.dtype(), like.context());
}
Tensor full_like(const Tensor& like, double value) {
  return full(like.shape(), value, like.dtype(), like.context());
}
Tensor scalar(double value, DType dtype) {
  return full({}, value, dtype);
}

Tensor arange(double start, double stop, double step, DType dtype) {
  std::int64_t count = 0;
  base::check(datamunge_nn_tensor_arange_count(start, stop, step, &count));
  Tensor out = empty({count}, dtype);
  auto& storage = *out.impl()->storage;
  base::check(datamunge_nn_tensor_write_arange(
      storage.bytes.host_data(), storage.nbytes, static_cast<int>(dtype), count, start, step));
  return out;
}

Tensor linspace(double start, double stop, std::int64_t count, DType dtype) {
  if (count < 0)
    throw std::invalid_argument("linspace: negative count");
  Tensor out = empty({count}, dtype);
  auto& storage = *out.impl()->storage;
  base::check(datamunge_nn_tensor_write_linspace(
      storage.bytes.host_data(), storage.nbytes, static_cast<int>(dtype), count, start, stop));
  return out;
}

Tensor eye(std::int64_t n, DType dtype) {
  Tensor out = zeros({n, n}, dtype);
  auto& storage = *out.impl()->storage;
  base::check(datamunge_nn_tensor_write_eye_diagonal(
      storage.bytes.host_data(), storage.nbytes, static_cast<int>(dtype), n));
  return out;
}

Tensor tensor(std::initializer_list<double> values, Shape shape, DType dtype) {
  return cast(from_vector(std::vector<double>(values), std::move(shape)), dtype);
}

Tensor tensor(std::initializer_list<std::initializer_list<double>> rows, DType dtype) {
  const std::int64_t  r = static_cast<std::int64_t>(rows.size());
  const std::int64_t  c = r ? static_cast<std::int64_t>(rows.begin()->size()) : 0;
  std::vector<double> values;
  for (const auto& row : rows) {
    if (static_cast<std::int64_t>(row.size()) != c)
      throw std::invalid_argument("tensor: ragged rows");
    values.insert(values.end(), row.begin(), row.end());
  }
  return cast(from_vector(values, {r, c}), dtype);
}

// ---- cast (the op) ---------------------------------------------------------------------

Tensor cast(const Tensor& x, DType dtype) {
  if (x.dtype() == dtype)
    return x;
  Tensor out = detail::cast_raw(x, dtype);
  if (is_floating(dtype) && is_floating(x.dtype())) {
    const DType from = x.dtype();
    record("Cast", {x}, {out}, [from](const std::vector<Tensor>& g, const std::vector<Tensor>&) {
      return std::vector<Tensor>{cast(g[0], from)};
    });
  }
  return out;
}

bool equal_bits(const Tensor& a, const Tensor& b) {
  if (!a.defined() || !b.defined())
    return a.defined() == b.defined();
  if (a.dtype() != b.dtype() || a.shape() != b.shape())
    return false;
  if (a.numel() == 0)
    return true;
  const Tensor      pa = a.contiguous(), pb = b.contiguous();
  const std::size_t width = dtype_size(a.dtype());
  const auto*       da =
      pa.impl()->storage->bytes.host_data() + static_cast<std::size_t>(pa.offset()) * width;
  const auto* db =
      pb.impl()->storage->bytes.host_data() + static_cast<std::size_t>(pb.offset()) * width;
  return std::memcmp(da, db, static_cast<std::size_t>(a.numel()) * width) == 0;
}

} // namespace datamunge::nn
