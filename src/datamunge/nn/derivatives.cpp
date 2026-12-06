/// @file derivatives.cpp
/// @brief C++ tensor and callback adapters for the native derivative operations.

#include <datamunge/base/bridge.hpp>
#include <datamunge/nn/autograd.hpp>
#include <datamunge/nn/derivatives.hpp>
#include <datamunge/nn/ops.hpp>
#include <memory>

namespace datamunge::nn {
/// @brief Adapts C++ tensor operations and exceptions to the native backend contract.
namespace {

/// @brief Opaque value passed while executing the derivative plan.
using Value = datamunge_nn_DerivativeValue;

/// @brief Borrow a C++ tensor from its backend value.
const Tensor& tensor(Value value) noexcept {
  return *static_cast<const Tensor*>(value);
}

/// @brief Call a tensor primitive, transferring the new handle only on success.
template<class F>
datamunge_status make_value(Value* out, F&& fn) {
  return base::guard([&] { *out = new Tensor(fn()); });
}

/// @brief Delete the handle owned by the native derivative code.
void release(void*, Value value) noexcept {
  delete static_cast<Tensor*>(value);
}

/// @brief Define the numerical primitives used by the C implementation.
datamunge_nn_DerivativeBackend backend(const UnaryTensorFunction& f) {
  return {
      .user = const_cast<UnaryTensorFunction*>(&f),
      .leaf =
          [](void*, Value x, Value* out) {
            return make_value(out, [&] { return tensor(x).detach().clone().requires_grad_(); });
          },
      .eval =
          [](void* user, Value x, Value* out) {
            return make_value(
                out, [&] { return (*static_cast<const UnaryTensorFunction*>(user))(tensor(x)); });
          },
      .shape =
          [](void*, Value x, datamunge_nn_DerivativeShape* out) {
            return base::guard([&] {
              const auto& shape = tensor(x).shape();
              *out              = {shape.data(), shape.size()};
            });
          },
      .count   = [](void*,
                  Value    x,
                  int64_t* out) { return base::guard([&] { *out = tensor(x).numel(); }); },
      .tracked = [](void*,
                    Value x,
                    bool* out) { return base::guard([&] { *out = tensor(x).requires_grad(); }); },
      .detach  = [](void*,
                   Value  x,
                   Value* out) { return make_value(out, [&] { return tensor(x).detach(); }); },
      .zeros =
          [](void*, Value x, datamunge_nn_DerivativeZeros kind, Value* out) {
            return make_value(out, [&] {
              if (kind == DATAMUNGE_NN_DERIVATIVE_FLAT_ZEROS)
                return zeros({tensor(x).numel()}, tensor(x).dtype());
              Tensor result = zeros_like(tensor(x));
              if (kind == DATAMUNGE_NN_DERIVATIVE_ZERO_LEAF)
                result.requires_grad_();
              return result;
            });
          },
      .reshape =
          [](void*, Value x, const int64_t* axes, std::size_t rank, Value* out) {
            return make_value(
                out, [&] { return reshape(tensor(x), rank ? Shape(axes, axes + rank) : Shape{}); });
          },
      .basis =
          [](void*, Value x, int64_t index, Value* out) {
            return make_value(out, [&] {
              const Tensor& y    = tensor(x);
              Tensor        seed = empty(y.shape(), y.dtype());
              base::check(datamunge_nn_derivative_seed(
                  int(seed.dtype()), seed.numel(), index, seed.impl()->storage->bytes.host_data()));
              return seed;
            });
          },
      .gradient =
          [](void*, Value y, Value x, Value seed, bool create, bool retain, Value* out) {
            return base::guard([&] {
              const GradOptions options{
                  .retain_graph = retain, .create_graph = create, .allow_unused = true};
              auto result = seed ? grad({tensor(y)}, {tensor(x)}, {tensor(seed)}, options)
                                 : grad({tensor(y)}, {tensor(x)}, {}, options);
              *out        = result[0].defined() ? new Tensor(std::move(result[0])) : nullptr;
            });
          },
      .inner =
          [](void*, Value a, Value b, Value* out) {
            return make_value(out, [&] { return sum(mul(tensor(a), tensor(b))); });
          },
      .stack =
          [](void*, const Value* rows, std::size_t count, Value* out) {
            return make_value(out, [&] {
              std::vector<Tensor> values;
              values.reserve(count);
              for (std::size_t i = 0; i < count; ++i)
                values.push_back(tensor(rows[i]));
              return stack(values, 0);
            });
          },
      .release = release};
}

/// @brief Execute the native derivative operation and take its result.
Tensor derivative(
    datamunge_nn_DerivativeKind kind,
    const UnaryTensorFunction&  f,
    const Tensor&               x,
    const Tensor*               direction = nullptr) {
  const auto ops = backend(f);
  Value      out = nullptr;
  base::check(datamunge_nn_derivative(
      kind, &ops, const_cast<Tensor*>(&x), const_cast<Tensor*>(direction), &out));
  const std::unique_ptr<Tensor> owned(static_cast<Tensor*>(out));
  return std::move(*owned);
}
} // namespace

Tensor vjp(const UnaryTensorFunction& f, const Tensor& x, const Tensor& v) {
  return derivative(DATAMUNGE_NN_VJP, f, x, &v);
}

Tensor jvp(const UnaryTensorFunction& f, const Tensor& x, const Tensor& u) {
  return derivative(DATAMUNGE_NN_JVP, f, x, &u);
}

Tensor jacobian(const UnaryTensorFunction& f, const Tensor& x) {
  return derivative(DATAMUNGE_NN_JACOBIAN, f, x);
}

Tensor hessian(const UnaryTensorFunction& f, const Tensor& x) {
  return derivative(DATAMUNGE_NN_HESSIAN, f, x);
}

Tensor hvp(const UnaryTensorFunction& f, const Tensor& x, const Tensor& v) {
  return derivative(DATAMUNGE_NN_HVP, f, x, &v);
}

} // namespace datamunge::nn
