// Elementwise ops: arithmetic, unary math, activations, comparisons, where.

#include <datamunge/base/bridge.hpp>
#include <datamunge/nn/elementwise.h>

#include <algorithm>
#include <cmath>
#include <vector>

#include "detail.hpp"
#include "device_ops.hpp"

namespace datamunge::nn {

using detail::as_dtype;

namespace {

using Grads = std::vector<Tensor>;

constexpr double kPi = 3.14159265358979323846;

/// Arithmetic on bool promotes to int64.
DType arithmetic_dtype(DType a, DType b) {
  DType t = promote_types(a, b);
  return t == DType::Bool ? DType::Int64 : t;
}

/// @brief Whether one address supplies every value of a nonempty input.
bool scalar_storage(const Tensor& tensor) {
  return tensor.numel() == 1 ||
      std::all_of(tensor.strides().begin(), tensor.strides().end(), [](auto stride) { return stride == 0; });
}

/// @brief Borrow the geometry needed to broadcast a host operand.
datamunge_nn_TensorLayout operand_layout(const Tensor& tensor) {
  return {tensor.shape().data(), tensor.strides().data(), tensor.shape().size(),
          tensor.offset(), tensor.impl()->storage->bytes.size(),
          static_cast<datamunge_nn_DType>(tensor.dtype())};
}

/// @brief Allocate the result and dispatch arithmetic over its broadcast shape.
Tensor binary_kernel(const Tensor& a, const Tensor& b, DType dtype, datamunge_nn_BinaryOp operation) {
  NoGradGuard guard;
  const Shape shape = broadcast_shapes(a.shape(), b.shape());
  Tensor out = empty(shape, operation >= DATAMUNGE_NN_EQUAL ? DType::Bool : dtype);
  const auto* left = a.impl()->storage->bytes.host_data();
  const auto* right = b.impl()->storage->bytes.host_data();
  auto& storage = *out.impl()->storage;
  auto* target = storage.bytes.host_data();
  const auto count = out.numel();
  if (!count)
    return out;
  const bool dense_a = a.shape() == shape && a.is_contiguous();
  const bool dense_b = b.shape() == shape && b.is_contiguous();
  if ((dense_a && (dense_b || scalar_storage(b))) || (dense_b && scalar_storage(a))) {
    const auto width = dtype_size(dtype);
    const auto status = datamunge_nn_binary_packed(
        left + a.offset() * width, right + b.offset() * width, target, count, static_cast<int>(dtype),
        !dense_a, !dense_b, operation);
    if (status != DATAMUNGE_OK)
      base::check(status);
  } else {
    const auto status = datamunge_nn_binary_view(
        left, operand_layout(a), right, operand_layout(b), target, storage.nbytes,
        shape.data(), shape.size(), operation);
    if (status != DATAMUNGE_OK)
      base::check(status);
  }
  return out;
}

/// @brief Allocate a result and dispatch a native unary kernel.
Tensor unary_kernel(const Tensor& x, DType dtype, datamunge_nn_UnaryOp operation) {
  NoGradGuard guard;
  Tensor out = empty(x.shape(), operation >= DATAMUNGE_NN_LOGICAL_NOT ? DType::Bool : dtype);
  const auto* input = x.impl()->storage->bytes.host_data();
  auto& storage = *out.impl()->storage;
  auto* target = storage.bytes.host_data();
  const auto count = x.numel();
  if (!count)
    return out;
  if (x.is_contiguous()) {
    const auto status = datamunge_nn_unary_packed(
        input + x.offset() * dtype_size(dtype), target, count, static_cast<int>(dtype), operation);
    if (status != DATAMUNGE_OK)
      base::check(status);
  } else {
    const auto status = datamunge_nn_unary_view(input, operand_layout(x), target, storage.nbytes, operation);
    if (status != DATAMUNGE_OK)
      base::check(status);
  }
  return out;
}

/// @brief Borrow the first logical element of a nonempty host tensor.
const unsigned char* host_origin(const Tensor& tensor) {
  return tensor.impl()->storage->bytes.host_data() + tensor.offset() * dtype_size(tensor.dtype());
}

/// @brief Allocate a result and forward a scalar-parameterized or fused activation to C.
Tensor activation_kernel(const Tensor& x, datamunge_nn_ActivationOp operation,
                         double first = 0.0, double second = 0.0, const Tensor* seed = nullptr) {
  NoGradGuard guard;
  Tensor out = empty(x.shape(), x.dtype());
  auto& storage = *out.impl()->storage;
  const auto* input = x.impl()->storage->bytes.host_data();
  const auto* seed_storage = seed ? seed->impl()->storage->bytes.host_data() : nullptr;
  const auto count = out.numel();
  if (!count)
    return out;
  auto* target = storage.bytes.host_data();
  if (x.is_contiguous() && (!seed || seed->is_contiguous())) {
    const auto width = dtype_size(x.dtype());
    base::check(datamunge_nn_activation_packed(
        input + x.offset() * width, seed ? seed_storage + seed->offset() * width : nullptr,
        target, count, static_cast<int>(x.dtype()), operation, first, second));
  } else {
    base::check(datamunge_nn_activation_view(
        input, operand_layout(x), seed_storage, seed ? operand_layout(*seed) : datamunge_nn_TensorLayout{},
        target, storage.nbytes, operation, first, second));
  }
  return out;
}

/// @brief Convert the operand under autograd and dispatch its native float kernel.
std::pair<Tensor, Tensor> float_unary(const Tensor& x, datamunge_nn_UnaryOp operation) {
  Tensor converted = as_dtype(x, to_floating(x.dtype()));
  return {converted, unary_kernel(converted, converted.dtype(), operation)};
}

}  // namespace

// ---- scalars -------------------------------------------------------------------------

Tensor scalar_like(double value, const Tensor& like) {
  DType dt = like.dtype();
  if (!is_floating(dt)) {
    if (std::floor(value) == value && std::isfinite(value))
      dt = dt == DType::Bool ? DType::Int64 : dt;
    else
      dt = DType::Float32;
  }
  return scalar(value, dt);
}

// ---- binary arithmetic -----------------------------------------------------------------

Tensor add(const Tensor& a, const Tensor& b) {
  if (detail::is_native(a) || detail::is_native(b))
    return detail::device_add(a, b);
  const DType dt  = arithmetic_dtype(a.dtype(), b.dtype());
  Tensor      ac  = as_dtype(a, dt), bc = as_dtype(b, dt);
  Tensor      out = binary_kernel(ac, bc, dt, DATAMUNGE_NN_ADD);
  const Shape sa = a.shape(), sb = b.shape();
  record("Add", {ac, bc}, {out}, [sa, sb](const Grads& g, const Grads&) {
    return Grads{sum_to(g[0], sa), sum_to(g[0], sb)};
  });
  return out;
}

Tensor sub(const Tensor& a, const Tensor& b) {
  const DType dt  = arithmetic_dtype(a.dtype(), b.dtype());
  Tensor      ac  = as_dtype(a, dt), bc = as_dtype(b, dt);
  Tensor      out = binary_kernel(ac, bc, dt, DATAMUNGE_NN_SUBTRACT);
  const Shape sa = a.shape(), sb = b.shape();
  record("Sub", {ac, bc}, {out}, [sa, sb](const Grads& g, const Grads&) {
    return Grads{sum_to(g[0], sa), sum_to(neg(g[0]), sb)};
  });
  return out;
}

Tensor mul(const Tensor& a, const Tensor& b) {
  const DType dt  = arithmetic_dtype(a.dtype(), b.dtype());
  Tensor      ac = as_dtype(a, dt), bc = as_dtype(b, dt);
  Tensor      out = binary_kernel(ac, bc, dt, DATAMUNGE_NN_MULTIPLY);
  if (ac.is_same(bc)) {
    SavedTensor sx(ac);
    // One edge and one contribution instead of two identical gradient buffers
    // followed by accumulation. Scale after g*x to retain overflow behaviour.
    record("Mul", {ac}, {out}, [sx](const Grads& g, const Grads&) {
      const Tensor& value = sx.get();
      if (!is_grad_enabled() && g[0].dtype() == value.dtype())
        return Grads{binary_kernel(g[0], value, value.dtype(), DATAMUNGE_NN_MUL_ADD_SELF)};
      return Grads{mul(mul(g[0], sx.get()), 2.0)};
    });
    return out;
  }
  SavedTensor sa(ac), sb(bc);
  const bool  need_a = ac.requires_grad(), need_b = bc.requires_grad();
  record("Mul", {ac, bc}, {out}, [sa, sb, need_a, need_b](const Grads& g, const Grads&) {
    const Tensor& x = sa.get();
    const Tensor& y = sb.get();
    return Grads{need_a ? sum_to(mul(g[0], y), x.shape()) : Tensor(),
                 need_b ? sum_to(mul(g[0], x), y.shape()) : Tensor()};
  });
  return out;
}

Tensor div(const Tensor& a, const Tensor& b) {
  const DType dt  = to_floating(promote_types(a.dtype(), b.dtype()));
  Tensor      ac  = as_dtype(a, dt), bc = as_dtype(b, dt);
  Tensor      out = binary_kernel(ac, bc, dt, DATAMUNGE_NN_DIVIDE);
  SavedTensor sb(bc);
  const Shape sa     = a.shape();
  const bool  need_b = bc.requires_grad();
  record(
      "Div", {ac, bc}, {out},
      [sb, sa, need_b](const Grads& g, const Grads& outs) {
        const Tensor& y = sb.get();
        return Grads{sum_to(div(g[0], y), sa), need_b ? sum_to(neg(div(mul(g[0], outs[0]), y)), y.shape()) : Tensor()};
      },
      need_b);
  return out;
}

Tensor pow(const Tensor& a, const Tensor& b) {
  const DType dt  = to_floating(promote_types(a.dtype(), b.dtype()));
  Tensor      ac  = as_dtype(a, dt), bc = as_dtype(b, dt);
  Tensor      out = binary_kernel(ac, bc, dt, DATAMUNGE_NN_POWER);
  SavedTensor sa(ac), sb(bc);
  const bool  need_a = ac.requires_grad(), need_b = bc.requires_grad();
  record(
      "Pow", {ac, bc}, {out},
      [sa, sb, need_a, need_b](const Grads& g, const Grads& outs) {
        const Tensor& x = sa.get();
        const Tensor& y = sb.get();
        Tensor        ga, gb;
        if (need_a) ga = sum_to(mul(g[0], mul(y, pow(x, sub(y, scalar_like(1.0, y))))), x.shape());
        if (need_b) {
          const Tensor positive = greater(x, 0.0);
          const Tensor safe_log = log(where(positive, x, 1.0));
          gb = sum_to(where(positive, mul(mul(g[0], outs[0]), safe_log), 0.0), y.shape());
        }
        return Grads{ga, gb};
      },
      true);
  return out;
}

Tensor pow(const Tensor& a, double exponent) {
  Tensor      ac  = as_dtype(a, to_floating(a.dtype()));
  Tensor      out = activation_kernel(ac, DATAMUNGE_NN_POWER_SCALAR, exponent);
  SavedTensor sa(ac);
  record("PowScalar", {ac}, {out}, [sa, exponent](const Grads& g, const Grads&) {
    const Tensor& x = sa.get();
    if (exponent == 0) return Grads{zeros_like(x)};
    if (exponent == 1) return Grads{g[0]};
    if (exponent == 2) return Grads{mul(g[0], mul(x, 2.0))};
    return Grads{mul(g[0], mul(pow(x, exponent - 1), exponent))};
  });
  return out;
}

Tensor maximum(const Tensor& a, const Tensor& b) {
  const DType dt  = arithmetic_dtype(a.dtype(), b.dtype());
  Tensor      ac  = as_dtype(a, dt), bc = as_dtype(b, dt);
  Tensor      out = binary_kernel(ac, bc, dt, DATAMUNGE_NN_ELEMENT_MAX);
  SavedTensor sa(ac), sb(bc);
  record("Maximum", {ac, bc}, {out}, [sa, sb](const Grads& g, const Grads&) {
    const Tensor mask = greater_equal(sa.get(), sb.get());  // ties go to a, as in TF
    const Tensor gb   = where(mask, 0.0, g[0]);
    return Grads{sum_to(where(mask, g[0], 0.0), sa.get().shape()), sum_to(gb, sb.get().shape())};
  });
  return out;
}

Tensor minimum(const Tensor& a, const Tensor& b) {
  const DType dt  = arithmetic_dtype(a.dtype(), b.dtype());
  Tensor      ac  = as_dtype(a, dt), bc = as_dtype(b, dt);
  Tensor      out = binary_kernel(ac, bc, dt, DATAMUNGE_NN_ELEMENT_MIN);
  SavedTensor sa(ac), sb(bc);
  record("Minimum", {ac, bc}, {out}, [sa, sb](const Grads& g, const Grads&) {
    const Tensor mask = less_equal(sa.get(), sb.get());
    return Grads{sum_to(where(mask, g[0], 0.0), sa.get().shape()), sum_to(where(mask, 0.0, g[0]), sb.get().shape())};
  });
  return out;
}

Tensor squared_difference(const Tensor& a, const Tensor& b) {
  const DType dt  = arithmetic_dtype(a.dtype(), b.dtype());
  Tensor      ac  = as_dtype(a, dt), bc = as_dtype(b, dt);
  Tensor      out = binary_kernel(ac, bc, dt, DATAMUNGE_NN_SQUARED_DIFFERENCE);
  SavedTensor sa(ac), sb(bc);
  record("SquaredDifference", {ac, bc}, {out}, [sa, sb](const Grads& g, const Grads&) {
    const Tensor d = mul(mul(g[0], sub(sa.get(), sb.get())), 2.0);
    return Grads{sum_to(d, sa.get().shape()), sum_to(neg(d), sb.get().shape())};
  });
  return out;
}

Tensor atan2(const Tensor& a, const Tensor& b) {
  const DType dt  = to_floating(promote_types(a.dtype(), b.dtype()));
  Tensor      ac  = as_dtype(a, dt), bc = as_dtype(b, dt);
  Tensor      out = binary_kernel(ac, bc, dt, DATAMUNGE_NN_ATAN2);
  SavedTensor sa(ac), sb(bc);
  record("Atan2", {ac, bc}, {out}, [sa, sb](const Grads& g, const Grads&) {
    const Tensor& x  = sa.get();
    const Tensor& y  = sb.get();
    const Tensor  r2 = add(square(x), square(y));
    return Grads{sum_to(div(mul(g[0], y), r2), x.shape()), sum_to(neg(div(mul(g[0], x), r2)), y.shape())};
  });
  return out;
}

Tensor add(const Tensor& a, double b) { return add(a, scalar_like(b, a)); }
Tensor sub(const Tensor& a, double b) { return sub(a, scalar_like(b, a)); }
Tensor sub(double a, const Tensor& b) { return sub(scalar_like(a, b), b); }
Tensor mul(const Tensor& a, double b) { return mul(a, scalar_like(b, a)); }
Tensor div(const Tensor& a, double b) { return div(a, scalar_like(b, a)); }
Tensor div(double a, const Tensor& b) { return div(scalar_like(a, b), b); }

Tensor operator+(const Tensor& a, const Tensor& b) { return add(a, b); }
Tensor operator-(const Tensor& a, const Tensor& b) { return sub(a, b); }
Tensor operator*(const Tensor& a, const Tensor& b) { return mul(a, b); }
Tensor operator/(const Tensor& a, const Tensor& b) { return div(a, b); }
Tensor operator+(const Tensor& a, double b) { return add(a, scalar_like(b, a)); }
Tensor operator-(const Tensor& a, double b) { return sub(a, scalar_like(b, a)); }
Tensor operator*(const Tensor& a, double b) { return mul(a, scalar_like(b, a)); }
Tensor operator/(const Tensor& a, double b) { return div(a, scalar_like(b, a)); }
Tensor operator+(double a, const Tensor& b) { return add(scalar_like(a, b), b); }
Tensor operator-(double a, const Tensor& b) { return sub(scalar_like(a, b), b); }
Tensor operator*(double a, const Tensor& b) { return mul(scalar_like(a, b), b); }
Tensor operator/(double a, const Tensor& b) { return div(scalar_like(a, b), b); }
Tensor operator-(const Tensor& x) { return neg(x); }

// ---- unary math ---------------------------------------------------------------------------

Tensor neg(const Tensor& x) {
  Tensor xc  = as_dtype(x, x.dtype() == DType::Bool ? DType::Int64 : x.dtype());
  Tensor out = unary_kernel(xc, xc.dtype(), DATAMUNGE_NN_NEGATE);
  record("Neg", {xc}, {out}, [](const Grads& g, const Grads&) { return Grads{neg(g[0])}; });
  return out;
}

Tensor square(const Tensor& x) {
  Tensor      xc  = as_dtype(x, x.dtype() == DType::Bool ? DType::Int64 : x.dtype());
  Tensor      out = unary_kernel(xc, xc.dtype(), DATAMUNGE_NN_SQUARE);
  SavedTensor sx(xc);
  record("Square", {xc}, {out}, [sx](const Grads& g, const Grads&) {
    const Tensor& value = sx.get();
    // Retain Square's order: scale the saved value before multiplying by the seed.
    if (!is_grad_enabled() && g[0].dtype() == value.dtype())
      return Grads{binary_kernel(g[0], value, value.dtype(), DATAMUNGE_NN_MUL_BY_DOUBLED)};
    return Grads{mul(g[0], mul(value, 2.0))};
  });
  return out;
}

Tensor sqrt(const Tensor& x) {
  auto [xf, out] = float_unary(x, DATAMUNGE_NN_SQRT);
  record(
      "Sqrt", {xf}, {out}, [](const Grads& g, const Grads& o) { return Grads{div(mul(g[0], 0.5), o[0])}; }, true);
  return out;
}

Tensor rsqrt(const Tensor& x) {
  auto [xf, out] = float_unary(x, DATAMUNGE_NN_RSQRT);
  record(
      "Rsqrt", {xf}, {out},
      [](const Grads& g, const Grads& o) { return Grads{mul(g[0], mul(pow(o[0], 3.0), -0.5))}; }, true);
  return out;
}

Tensor reciprocal(const Tensor& x) {
  auto [xf, out] = float_unary(x, DATAMUNGE_NN_RECIPROCAL);
  record(
      "Reciprocal", {xf}, {out}, [](const Grads& g, const Grads& o) { return Grads{neg(mul(g[0], square(o[0])))}; },
      true);
  return out;
}

Tensor exp(const Tensor& x) {
  auto [xf, out] = float_unary(x, DATAMUNGE_NN_EXP);
  record(
      "Exp",
      {xf},
      {out},
      [](const Grads& g, const Grads& o) { return Grads{mul(g[0], o[0])}; },
      true);
  return out;
}

Tensor log(const Tensor& x) {
  auto [xf, out] = float_unary(x, DATAMUNGE_NN_LOG);
  SavedTensor sx(xf);
  record("Log", {xf}, {out}, [sx](const Grads& g, const Grads&) { return Grads{div(g[0], sx.get())}; });
  return out;
}

Tensor log1p(const Tensor& x) {
  auto [xf, out] = float_unary(x, DATAMUNGE_NN_LOG1P);
  SavedTensor sx(xf);
  record("Log1p", {xf}, {out}, [sx](const Grads& g, const Grads&) { return Grads{div(g[0], add(sx.get(), 1.0))}; });
  return out;
}

Tensor expm1(const Tensor& x) {
  auto [xf, out] = float_unary(x, DATAMUNGE_NN_EXPM1);
  record(
      "Expm1", {xf}, {out}, [](const Grads& g, const Grads& o) { return Grads{mul(g[0], add(o[0], 1.0))}; }, true);
  return out;
}

Tensor abs(const Tensor& x) {
  if (x.dtype() == DType::Bool) return x;
  Tensor      out = unary_kernel(x, x.dtype(), DATAMUNGE_NN_ABSOLUTE);
  SavedTensor sx(x);
  record("Abs", {x}, {out}, [sx](const Grads& g, const Grads&) { return Grads{mul(g[0], sign(sx.get()))}; });
  return out;
}

Tensor sign(const Tensor& x) {
  if (x.dtype() == DType::Bool) return x;
  return unary_kernel(x, x.dtype(), DATAMUNGE_NN_SIGN);
}

Tensor floor(const Tensor& x) {
  if (!is_floating(x.dtype())) return x;
  return unary_kernel(x, x.dtype(), DATAMUNGE_NN_FLOOR);
}

Tensor ceil(const Tensor& x) {
  if (!is_floating(x.dtype())) return x;
  return unary_kernel(x, x.dtype(), DATAMUNGE_NN_CEIL);
}

Tensor round(const Tensor& x) {
  if (!is_floating(x.dtype())) return x;
  return unary_kernel(x, x.dtype(), DATAMUNGE_NN_ROUND);
}

Tensor sin(const Tensor& x) {
  auto [xf, out] = float_unary(x, DATAMUNGE_NN_SIN);
  SavedTensor sx(xf);
  record("Sin", {xf}, {out}, [sx](const Grads& g, const Grads&) { return Grads{mul(g[0], cos(sx.get()))}; });
  return out;
}

Tensor cos(const Tensor& x) {
  auto [xf, out] = float_unary(x, DATAMUNGE_NN_COS);
  SavedTensor sx(xf);
  record("Cos", {xf}, {out}, [sx](const Grads& g, const Grads&) { return Grads{neg(mul(g[0], sin(sx.get())))}; });
  return out;
}

Tensor tan(const Tensor& x) {
  auto [xf, out] = float_unary(x, DATAMUNGE_NN_TAN);
  record(
      "Tan", {xf}, {out}, [](const Grads& g, const Grads& o) { return Grads{mul(g[0], add(square(o[0]), 1.0))}; },
      true);
  return out;
}

Tensor asin(const Tensor& x) {
  auto [xf, out] = float_unary(x, DATAMUNGE_NN_ASIN);
  SavedTensor sx(xf);
  record("Asin", {xf}, {out}, [sx](const Grads& g, const Grads&) {
    return Grads{mul(g[0], rsqrt(sub(1.0, square(sx.get()))))};
  });
  return out;
}

Tensor acos(const Tensor& x) {
  auto [xf, out] = float_unary(x, DATAMUNGE_NN_ACOS);
  SavedTensor sx(xf);
  record("Acos", {xf}, {out}, [sx](const Grads& g, const Grads&) {
    return Grads{neg(mul(g[0], rsqrt(sub(1.0, square(sx.get())))))};
  });
  return out;
}

Tensor atan(const Tensor& x) {
  auto [xf, out] = float_unary(x, DATAMUNGE_NN_ATAN);
  SavedTensor sx(xf);
  record("Atan", {xf}, {out}, [sx](const Grads& g, const Grads&) {
    return Grads{div(g[0], add(square(sx.get()), 1.0))};
  });
  return out;
}

Tensor sinh(const Tensor& x) {
  auto [xf, out] = float_unary(x, DATAMUNGE_NN_SINH);
  SavedTensor sx(xf);
  record("Sinh", {xf}, {out}, [sx](const Grads& g, const Grads&) { return Grads{mul(g[0], cosh(sx.get()))}; });
  return out;
}

Tensor cosh(const Tensor& x) {
  auto [xf, out] = float_unary(x, DATAMUNGE_NN_COSH);
  SavedTensor sx(xf);
  record("Cosh", {xf}, {out}, [sx](const Grads& g, const Grads&) { return Grads{mul(g[0], sinh(sx.get()))}; });
  return out;
}

Tensor erf(const Tensor& x) {
  auto [xf, out] = float_unary(x, DATAMUNGE_NN_ERF);
  SavedTensor sx(xf);
  record("Erf", {xf}, {out}, [sx](const Grads& g, const Grads&) {
    return Grads{mul(g[0], mul(exp(neg(square(sx.get()))), 2.0 / std::sqrt(kPi)))};
  });
  return out;
}

Tensor erfc(const Tensor& x) {
  auto [xf, out] = float_unary(x, DATAMUNGE_NN_ERFC);
  SavedTensor sx(xf);
  record("Erfc", {xf}, {out}, [sx](const Grads& g, const Grads&) {
    return Grads{mul(g[0], mul(exp(neg(square(sx.get()))), -2.0 / std::sqrt(kPi)))};
  });
  return out;
}

Tensor lgamma(const Tensor& x) {
  auto [xf, out] = float_unary(x, DATAMUNGE_NN_LGAMMA);
  SavedTensor sx(xf);
  record("Lgamma", {xf}, {out}, [sx](const Grads& g, const Grads&) { return Grads{mul(g[0], digamma(sx.get()))}; });
  return out;
}

Tensor digamma(const Tensor& x) {
  auto [xf, out] = float_unary(x, DATAMUNGE_NN_DIGAMMA);
  SavedTensor sx(xf);
  record("Digamma", {xf}, {out}, [sx](const Grads& g, const Grads&) { return Grads{mul(g[0], trigamma(sx.get()))}; });
  return out;
}

Tensor trigamma(const Tensor& x) {
  NoGradGuard guard;
  return float_unary(x, DATAMUNGE_NN_TRIGAMMA).second;
}

Tensor clip(const Tensor& x, double low, double high) {
  if (low > high) throw std::invalid_argument("clip: low > high");
  Tensor out = activation_kernel(x, DATAMUNGE_NN_CLIP, low, high);
  SavedTensor sx(x);
  record("ClipByValue", {x}, {out}, [sx, low, high](const Grads& g, const Grads&) {
    const Tensor inside = logical_and(greater_equal(sx.get(), low), less_equal(sx.get(), high));
    return Grads{where(inside, g[0], 0.0)};
  });
  return out;
}

Tensor clip(const Tensor& x, const Tensor& low, const Tensor& high) { return minimum(maximum(x, low), high); }

// ---- activations ----------------------------------------------------------------------------

/// g where x > 0, alpha * g elsewhere, in one pass. Linear in g (and its
/// own gradient), so second-order gradients still flow; constant in x a.e.
Tensor leaky_relu_backward(const Tensor& x, const Tensor& g, double alpha) {
  if (x.dtype() != g.dtype() || g.shape() != x.shape())
    return where(greater(x, 0.0), g, alpha == 0.0 ? zeros({}, g.dtype()) : mul(g, alpha));
  if (g.dtype() == DType::Bool)
    throw std::logic_error("leaky_relu_backward: bool");
  Tensor out = activation_kernel(x, DATAMUNGE_NN_LEAKY_RELU_GRAD, alpha, 0.0, &g);
  SavedTensor sx(x);
  record("LeakyReluGrad", {g}, {out}, [sx, alpha](const Grads& gg, const Grads&) {
    return Grads{leaky_relu_backward(sx.get(), gg[0], alpha)};
  });
  return out;
}


// ---- fused bias + ReLU ----------------------------------------------------------------------
//
// A convolution or dense layer's bias and ReLU are one memory-bound pass each
// way instead of two forward passes and two backward passes (ReLU backward
// plus the bias reduction). The kernels are plain loops over restrict
// pointers, so they vectorise.

namespace {

/// (dx, db) for the fused op with output y and seed g; recorded so that
/// second-order gradients flow (both outputs are linear in g).
std::vector<Tensor> bias_add_relu_backward(const Tensor& y, const Tensor& g) {
  if (g.shape() != y.shape())
    throw std::invalid_argument("bias_add_relu: gradient shape " + shape_str(g.shape()) + " does not match " +
                                shape_str(y.shape()));
  const std::int64_t c = y.shape().back(), rows = c ? y.numel() / c : 0;
  Tensor             dx = empty(y.shape(), y.dtype()), db = empty({c}, y.dtype());
  {
    NoGradGuard  guard;
    Tensor       gk = detail::cast_raw(detail::nograd(g), y.dtype());
    std::int64_t ld = detail::uniform_row_stride(gk);
    if (ld < 0) {
      gk = gk.contiguous();
      ld = c;
    }
    base::check(datamunge_nn_bias_relu_backward(
        host_origin(y), host_origin(gk), ld, dx.impl()->storage->bytes.host_data(),
        db.impl()->storage->bytes.host_data(), rows, c, static_cast<int>(y.dtype())));
  }
  const SavedTensor sy(y);
  record("BiasAddReluGrad", {g}, {dx, db}, [sy](const Grads& gg, const Grads&) {
    // d<sx, dx> + d<sb, db> with respect to g is (sx + sb) masked by y > 0.
    return Grads{leaky_relu_backward(sy.get(), add(gg[0], gg[1]), 0.0)};
  });
  return {dx, db};
}

}  // namespace

Tensor bias_add_relu(const Tensor& x, const Tensor& bias) {
  if (bias.dim() != 1 || x.dim() < 1 || bias.shape()[0] != x.shape().back())
    throw std::invalid_argument("bias_add_relu: bias " + shape_str(bias.shape()) +
                                " must be 1-D and match the last axis of " + shape_str(x.shape()));
  const DType dt = arithmetic_dtype(x.dtype(), bias.dtype());
  if (detail::is_native(x) || detail::is_native(bias) || !is_floating(dt)) return relu(bias_add(x, bias));
  const Tensor xc = as_dtype(x, dt), bc = as_dtype(bias, dt);
  if (!xc.is_contiguous() || !bc.is_contiguous() || xc.numel() == 0) return relu(bias_add(xc, bc));
  const std::int64_t c = xc.shape().back(), rows = xc.numel() / c;
  Tensor             out = empty(xc.shape(), dt);
  {
    NoGradGuard guard;
    base::check(datamunge_nn_bias_relu_forward(
        host_origin(xc), host_origin(bc), out.impl()->storage->bytes.host_data(), rows, c,
        static_cast<int>(dt)));
  }
  // The mask out > 0 equals x + bias > 0, so only the output is kept.
  record(
      "BiasAddRelu", {xc, bc}, {out},
      [](const Grads& g, const Grads& outs) { return bias_add_relu_backward(outs[0].detach(), g[0]); },
      /*save_outputs=*/true);
  return out;
}

Tensor relu(const Tensor& x) {
  if (detail::is_native(x))
    return detail::device_relu(x);
  Tensor      out = unary_kernel(x, x.dtype(), DATAMUNGE_NN_RELU);
  // The mask out > 0 equals x > 0, so keep the output (often kept alive by
  // the next op anyway) instead of the input.
  record(
      "Relu", {x}, {out}, [](const Grads& g, const Grads& outs) { return Grads{leaky_relu_backward(outs[0].detach(), g[0], 0.0)}; },
      /*save_outputs=*/true);
  return out;
}

Tensor relu6(const Tensor& x) {
  Tensor out = unary_kernel(x, x.dtype(), DATAMUNGE_NN_RELU6);
  // 0 < out < 6 exactly where 0 < x < 6, so the output is enough.
  record(
      "Relu6", {x}, {out},
      [](const Grads& g, const Grads& outs) {
        const Tensor y = outs[0].detach();
        return Grads{where(logical_and(greater(y, 0.0), less(y, 6.0)), g[0], 0.0)};
      },
      /*save_outputs=*/true);
  return out;
}

Tensor leaky_relu(const Tensor& x, double alpha) {
  Tensor xf  = as_dtype(x, to_floating(x.dtype()));
  Tensor out = activation_kernel(xf, DATAMUNGE_NN_LEAKY_RELU, alpha);
  SavedTensor sx(xf);
  record("LeakyRelu", {xf}, {out}, [sx, alpha](const Grads& g, const Grads&) {
    return Grads{leaky_relu_backward(sx.get(), g[0], alpha)};
  });
  return out;
}

Tensor elu(const Tensor& x, double alpha) {
  Tensor xf  = as_dtype(x, to_floating(x.dtype()));
  Tensor out = activation_kernel(xf, DATAMUNGE_NN_ELU, alpha);
  SavedTensor sx(xf);
  record(
      "Elu", {xf}, {out},
      [sx, alpha](const Grads& g, const Grads& o) {
        // x >= 0 takes the linear branch, as TF EluGrad does at x = 0.
        return Grads{where(greater_equal(sx.get(), 0.0), g[0], mul(g[0], add(o[0], alpha)))};
      },
      true);
  return out;
}

Tensor selu(const Tensor& x) {
  constexpr double scale = 1.0507009873554804934193349852946;
  constexpr double alpha = 1.6732632423543772848170429916717;
  Tensor           xf    = as_dtype(x, to_floating(x.dtype()));
  Tensor           out   = activation_kernel(xf, DATAMUNGE_NN_SELU);
  SavedTensor sx(xf);
  record(
      "Selu", {xf}, {out},
      [sx](const Grads& g, const Grads& o) {
        // x >= 0 takes the linear branch, as TF SeluGrad does at x = 0.
        return Grads{where(greater_equal(sx.get(), 0.0), mul(g[0], scale), mul(g[0], add(o[0], scale * alpha)))};
      },
      true);
  return out;
}

Tensor sigmoid(const Tensor& x) {
  auto [xf, out] = float_unary(x, DATAMUNGE_NN_SIGMOID);
  record(
      "Sigmoid",
      {xf},
      {out},
      [](const Grads& g, const Grads& o) { return Grads{mul(g[0], mul(o[0], sub(1.0, o[0])))}; },
      true);
  return out;
}

Tensor tanh(const Tensor& x) {
  auto [xf, out] = float_unary(x, DATAMUNGE_NN_TANH);
  record(
      "Tanh",
      {xf},
      {out},
      [](const Grads& g, const Grads& o) { return Grads{mul(g[0], sub(1.0, square(o[0])))}; },
      true);
  return out;
}

Tensor softplus(const Tensor& x) {
  auto [xf, out] = float_unary(x, DATAMUNGE_NN_SOFTPLUS);
  SavedTensor sx(xf);
  record("Softplus", {xf}, {out}, [sx](const Grads& g, const Grads&) { return Grads{mul(g[0], sigmoid(sx.get()))}; });
  return out;
}

Tensor softsign(const Tensor& x) {
  auto [xf, out] = float_unary(x, DATAMUNGE_NN_SOFTSIGN);
  SavedTensor sx(xf);
  record("Softsign", {xf}, {out}, [sx](const Grads& g, const Grads&) {
    return Grads{div(g[0], square(add(abs(sx.get()), 1.0)))};
  });
  return out;
}

Tensor silu(const Tensor& x) { return mul(x, sigmoid(x)); }

Tensor gelu(const Tensor& x, bool approximate) {
  Tensor xf = as_dtype(x, to_floating(x.dtype()));
  if (approximate) {
    const double c     = std::sqrt(2.0 / kPi);
    Tensor       inner = mul(add(xf, mul(pow(xf, 3.0), 0.044715)), c);
    return mul(mul(xf, 0.5), add(tanh(inner), 1.0));
  }
  if (!is_grad_enabled() || !xf.requires_grad())
    return activation_kernel(xf, DATAMUNGE_NN_GELU_ERF);
  return mul(mul(xf, 0.5), add(erf(mul(xf, 1.0 / std::sqrt(2.0))), 1.0));
}

Tensor mish(const Tensor& x) { return mul(x, tanh(softplus(x))); }

Tensor log_sigmoid(const Tensor& x) { return neg(softplus(neg(x))); }

// ---- comparisons -----------------------------------------------------------------------------

namespace {

Tensor compare(const Tensor& a, const Tensor& b, datamunge_nn_BinaryOp operation) {
  const DType dtype = promote_types(a.dtype(), b.dtype());
  return binary_kernel(detail::cast_raw(a, dtype), detail::cast_raw(b, dtype), dtype, operation);
}

Tensor as_bool(const Tensor& x) {
  return detail::cast_raw(x, DType::Bool);
}

}  // namespace

Tensor equal(const Tensor& a, const Tensor& b) { return compare(a, b, DATAMUNGE_NN_EQUAL); }
Tensor not_equal(const Tensor& a, const Tensor& b) { return compare(a, b, DATAMUNGE_NN_NOT_EQUAL); }
Tensor less(const Tensor& a, const Tensor& b) { return compare(a, b, DATAMUNGE_NN_LESS); }
Tensor less_equal(const Tensor& a, const Tensor& b) { return compare(a, b, DATAMUNGE_NN_LESS_EQUAL); }
Tensor greater(const Tensor& a, const Tensor& b) { return compare(a, b, DATAMUNGE_NN_GREATER); }
Tensor greater_equal(const Tensor& a, const Tensor& b) { return compare(a, b, DATAMUNGE_NN_GREATER_EQUAL); }

namespace {
/// A scalar for comparing against `like` without losing precision: a float
/// dtype for non-integral values so `int_tensor < 2.5` behaves.
Tensor compare_scalar(double v, const Tensor& like) {
  if (is_floating(like.dtype())) return scalar(v, like.dtype());
  if (std::floor(v) == v) return scalar(v, like.dtype() == DType::Bool ? DType::Int64 : like.dtype());
  return scalar(v, DType::Float64);
}
}  // namespace

Tensor equal(const Tensor& a, double b) { return equal(a, compare_scalar(b, a)); }
Tensor not_equal(const Tensor& a, double b) { return not_equal(a, compare_scalar(b, a)); }
Tensor less(const Tensor& a, double b) { return less(a, compare_scalar(b, a)); }
Tensor less_equal(const Tensor& a, double b) { return less_equal(a, compare_scalar(b, a)); }
Tensor greater(const Tensor& a, double b) { return greater(a, compare_scalar(b, a)); }
Tensor greater_equal(const Tensor& a, double b) { return greater_equal(a, compare_scalar(b, a)); }

Tensor logical_and(const Tensor& a, const Tensor& b) {
  return compare(as_bool(a), as_bool(b), DATAMUNGE_NN_LOGICAL_AND);
}
Tensor logical_or(const Tensor& a, const Tensor& b) {
  return compare(as_bool(a), as_bool(b), DATAMUNGE_NN_LOGICAL_OR);
}
Tensor logical_xor(const Tensor& a, const Tensor& b) {
  return compare(as_bool(a), as_bool(b), DATAMUNGE_NN_NOT_EQUAL);
}
Tensor logical_not(const Tensor& x) {
  return unary_kernel(as_bool(x), DType::Bool, DATAMUNGE_NN_LOGICAL_NOT);
}

Tensor is_finite(const Tensor& x) {
  detail::require_cpu(x,"is_finite");
  if (!is_floating(x.dtype())) return full(x.shape(), 1.0, DType::Bool);
  return unary_kernel(x, x.dtype(), DATAMUNGE_NN_IS_FINITE);
}

Tensor is_nan(const Tensor& x) {
  detail::require_cpu(x,"is_nan");
  if (!is_floating(x.dtype())) return zeros(x.shape(), DType::Bool);
  return unary_kernel(x, x.dtype(), DATAMUNGE_NN_IS_NAN);
}

// ---- where ---------------------------------------------------------------------------------------

Tensor where(const Tensor& condition, const Tensor& a, const Tensor& b) {
  const DType dt   = promote_types(a.dtype(), b.dtype());
  Tensor      ac   = as_dtype(a, dt), bc = as_dtype(b, dt);
  Tensor      cond = as_bool(condition);
  const Shape shape = broadcast_shapes(broadcast_shapes(cond.shape(), ac.shape()), bc.shape());
  Tensor      out;
  {
    NoGradGuard guard;
    out = empty(shape, dt);
    const auto* mask = cond.impl()->storage->bytes.host_data();
    const auto* left = ac.impl()->storage->bytes.host_data();
    const auto* right = bc.impl()->storage->bytes.host_data();
    auto& storage = *out.impl()->storage;
    const auto status = datamunge_nn_where_view(
        mask, operand_layout(cond), left, operand_layout(ac), right, operand_layout(b),
        storage.bytes.host_data(), storage.nbytes, shape.data(), shape.size());
    if (status != DATAMUNGE_OK)
      base::check(status);
  }
  const Shape sa = a.shape(), sb = b.shape();
  record("SelectV2", {ac, bc}, {out}, [cond, sa, sb](const Grads& g, const Grads&) {
    const Tensor zero = zeros({}, g[0].dtype());
    return Grads{sum_to(where(cond, g[0], zero), sa), sum_to(where(cond, zero, g[0]), sb)};
  });
  return out;
}

Tensor where(const Tensor& condition, const Tensor& a, double b) { return where(condition, a, scalar_like(b, a)); }
Tensor where(const Tensor& condition, double a, const Tensor& b) { return where(condition, scalar_like(a, b), b); }

}  // namespace datamunge::nn
