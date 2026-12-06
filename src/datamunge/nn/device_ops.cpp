/// @file device_ops.cpp
/// @brief Tensor validation and adaptation for the native CUDA inference operations.
#include "device_ops.hpp"

#include <algorithm>
#include <datamunge/nn/autograd.hpp>
#include <datamunge/nn/dtype.hpp>
#include <initializer_list>
#include <span>
#include <stdexcept>
#include <string>

#include "../compute/context_impl.hpp"
#include "device_storage.hpp"

namespace datamunge::nn::detail {
/// @brief Tensor validation, borrowed views, and cache ownership for the C adapter.
namespace {
using compute::detail::ContextAccess;

/// @brief Validate that every operand is a CUDA float tensor on one context, without gradients.
/// @return The shared dtype.
DType check_operands(const char* op, std::span<const Tensor* const> operands) {
  const Tensor& first = *operands.front();
  if (first.device().backend != compute::Backend::CUDA)
    throw std::logic_error(
        std::string(op) + ": native numerical kernels are implemented for CUDA only");
  const DType dt = first.dtype();
  if (dt != DType::Float32 && dt != DType::Float64)
    throw std::logic_error(std::string(op) + ": CUDA kernels need Float32 or Float64 input");
  const bool tracking = is_grad_enabled();
  for (const Tensor* t : operands) {
    if (!t->defined() || !t->context().shares_with(first.context()))
      throw std::invalid_argument(
          std::string(op) + ": all operands must live on the same CUDA context");
    if (t->dtype() != dt)
      throw std::invalid_argument(std::string(op) + ": CUDA operands must share one dtype");
    if (tracking && t->requires_grad())
      throw std::logic_error(
          std::string(op) +
          ": GPU backward is not implemented; run GPU inference under NoGradGuard");
  }
  return dt;
}

/// @brief Check a fixed operand list without allocating a vector.
DType check_operands(const char* op, std::initializer_list<const Tensor*> operands) {
  return check_operands(op, std::span(operands.begin(), operands.size()));
}

/// @brief Borrow the logical byte range of a packed tensor.
datamunge_compute_Buffer bytes(const Tensor& packed) {
  const auto               width   = dtype_size(packed.dtype());
  auto                     storage = ContextAccess::buffer(packed.impl()->storage->bytes);
  datamunge_compute_Buffer view{};
  base::check(datamunge_compute_Buffer_slice(
      storage, std::size_t(packed.offset()) * width, std::size_t(packed.numel()) * width, &view));
  return view;
}

/// @brief Acquire the native cache and share its owner with long-lived operands.
datamunge_nn_DeviceKernels* kernels(Tensor& out, std::initializer_list<const Tensor*> inputs) {
  auto& storage = *out.impl()->storage;
  auto& owner   = storage_program(storage);
  for (const Tensor* input : inputs)
    share_storage_program(*input->impl()->storage, storage);
  std::call_once(owner.initialize_kernels, [&] {
    datamunge_nn_DeviceKernels* native = nullptr;
    base::check(datamunge_nn_DeviceKernels_create(ContextAccess::context(owner.context), &native));
    owner.kernels.reset(native);
  });
  return owner.kernels.get();
}
} // namespace

bool is_native(const Tensor& tensor) {
  return tensor.defined() && tensor.device().backend != compute::Backend::CPU;
}

Tensor device_add(const Tensor& a, const Tensor& b) {
  const DType dt = check_operands("add", {&a, &b});
  // Floating addition commutes exactly, so put the broadcast operand second.
  const bool    swap  = a.numel() < b.numel();
  const Tensor& big   = swap ? b : a;
  const Tensor& small = swap ? a : b;
  const auto&   tail  = small.shape();
  const auto    begin =
      std::find_if(tail.begin(), tail.end(), [](std::int64_t extent) { return extent != 1; });
  const auto  count = std::size_t(tail.end() - begin);
  const auto& full  = big.shape();
  if (count > full.size() || !std::equal(begin, tail.end(), full.end() - count) ||
      small.dim() > big.dim())
    throw std::logic_error(
        "add: CUDA supports equal shapes or broadcasting over trailing axes, got " +
        shape_str(a.shape()) + " and " + shape_str(b.shape()));
  const Tensor x = big.contiguous(), y = small.contiguous();
  Tensor       out = empty(full, dt, big.context());
  if (out.numel())
    base::check(
        datamunge_nn_device_add(kernels(out, {&x, &y}), int(dt), bytes(out), bytes(x), bytes(y)));
  return out;
}

Tensor device_relu(const Tensor& input) {
  const auto   dt  = check_operands("relu", {&input});
  const Tensor x   = input.contiguous();
  Tensor       out = empty(x.shape(), dt, x.context());
  if (out.numel())
    base::check(datamunge_nn_device_relu(kernels(out, {&x}), int(dt), bytes(out), bytes(x)));
  return out;
}

Tensor device_conv2d(const Tensor& input, const Tensor& weights, const DeviceConvGeometry& g) {
  const auto dt = check_operands("conv2d", {&input, &weights});
  if (g.groups != 1)
    throw std::logic_error("conv2d: CUDA path supports ungrouped convolution only");
  if (!input.context().supports_matmul())
    throw std::logic_error("conv2d: this device has no GEMM (Context::matmul)");
  const Tensor x = input.contiguous(), f = weights.contiguous();
  Tensor       out = empty({g.n, g.oh, g.ow, g.o}, dt, x.context());
  if (out.numel()) {
    auto* cache = datamunge_nn_device_conv_pointwise(g) ? nullptr : kernels(out, {&x, &f});
    base::check(datamunge_nn_device_conv2d(
        ContextAccess::context(x.context()), cache, int(dt), bytes(out), bytes(x), bytes(f), g));
  }
  return out;
}

Tensor device_batch_norm_infer(
    const Tensor& input,
    const Tensor& gamma_in,
    const Tensor& beta_in,
    const Tensor& mean_in,
    const Tensor& variance_in,
    double        eps) {
  const auto dt =
      check_operands("batch_norm", {&input, &gamma_in, &beta_in, &mean_in, &variance_in});
  const auto channels = input.dim() ? input.shape().back() : 1;
  for (const Tensor* t : {&gamma_in, &beta_in, &mean_in, &variance_in})
    if (t->numel() != channels)
      throw std::invalid_argument("batch_norm: CUDA statistics must have one value per channel");
  const Tensor x = input.contiguous(), gamma = gamma_in.contiguous(), beta = beta_in.contiguous(),
               mean = mean_in.contiguous(), variance = variance_in.contiguous();
  Tensor out = empty(x.shape(), dt, x.context());
  if (out.numel())
    base::check(datamunge_nn_device_batch_norm(
        kernels(out, {&x, &gamma, &beta, &mean, &variance}),
        int(dt),
        bytes(out),
        bytes(x),
        bytes(gamma),
        bytes(beta),
        bytes(mean),
        bytes(variance),
        channels,
        eps));
  return out;
}

Tensor device_global_avg_pool2d(const Tensor& input, bool keepdims) {
  const auto   dt  = check_operands("global_avg_pool2d", {&input});
  const Tensor x   = input.contiguous();
  const auto&  s   = x.shape();
  Tensor       out = empty(keepdims ? Shape{s[0], 1, 1, s[3]} : Shape{s[0], s[3]}, dt, x.context());
  if (out.numel())
    base::check(datamunge_nn_device_global_average(
        kernels(out, {&x}), int(dt), bytes(out), bytes(x), s[1], s[2], s[3]));
  return out;
}

Tensor device_concat(const std::vector<Tensor>& tensors, std::int64_t axis, const Shape& shape) {
  std::vector<const Tensor*> operands;
  operands.reserve(tensors.size());
  for (const auto& t : tensors)
    operands.push_back(&t);
  const auto                      dt  = check_operands("concat", operands);
  Tensor                          out = empty(shape, dt, tensors.front().context());
  datamunge_nn_DeviceConcatLayout layout{};
  base::check(
      datamunge_nn_device_concat_layout(shape.data(), shape.size(), std::size_t(axis), &layout));
  if (!layout.outer || !layout.out_row)
    return out;
  std::uint64_t offset = 0;
  for (const auto& t : tensors) {
    const Tensor x    = t.contiguous();
    const auto   span = std::uint64_t(x.shape()[std::size_t(axis)]);
    if (span)
      base::check(datamunge_nn_device_concat_copy(
          kernels(out, {&x}), int(dt), bytes(out), bytes(x), layout, span, offset));
    offset += span;
  }
  return out;
}

Tensor device_pad_constant(
    const Tensor&                                             input,
    const std::vector<std::pair<std::int64_t, std::int64_t>>& paddings,
    double                                                    value) {
  const auto dt = check_operands("pad", {&input});
  if (input.dim() > 4)
    throw std::logic_error("pad: CUDA constant padding supports rank <= 4");
  const Tensor x     = input.contiguous();
  Shape        shape = x.shape();
  std::int64_t before[4]{}, after[4]{};
  for (std::size_t d = 0; d < shape.size(); ++d) {
    before[d] = paddings[d].first;
    after[d]  = paddings[d].second;
  }
  base::check(
      datamunge_nn_device_pad_shape(x.shape().data(), shape.size(), before, after, shape.data()));
  Tensor out = empty(shape, dt, x.context());
  if (out.numel())
    base::check(datamunge_nn_device_pad_constant(
        kernels(out, {&x}),
        int(dt),
        bytes(out),
        bytes(x),
        x.shape().data(),
        shape.data(),
        before,
        shape.size(),
        value));
  return out;
}

Tensor device_max_pool2d(const Tensor& input, const DevicePoolGeometry& g) {
  const auto   dt  = check_operands("max_pool2d", {&input});
  const Tensor x   = input.contiguous();
  Tensor       out = empty({g.n, g.oh, g.ow, g.c}, dt, x.context());
  if (out.numel())
    base::check(datamunge_nn_device_max_pool(kernels(out, {&x}), int(dt), bytes(out), bytes(x), g));
  return out;
}
} // namespace datamunge::nn::detail
