/// @file tensor.cpp
/// @brief C++ wrapper over the C tensor (tensor.c); matmul runs on the nn GEMM.

#include <datamunge/linalg/tensor.hpp>

#include "../nn/gemm.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <utility>

namespace datamunge::linalg {

namespace {

using CTensor = datamunge_linalg_Tensor;

/// @brief Takes ownership of a C tensor produced by a status-returning call.
/// @param status The call's status (checked first).
/// @param t The tensor it produced, by reference: it is read only after the call
///          (the arguments of take(call(&t), t) are evaluated in unspecified order).
/// @return The wrapped tensor.
Tensor take(datamunge_status status, CTensor* const& t) {
    base::check(status);
    return Tensor(t);
}

/// @brief The C dtype of a C++ dtype (the enumerators share values).
datamunge_linalg_TensorDType c_dtype(TensorDType d) { return static_cast<datamunge_linalg_TensorDType>(d); }

/// @brief A new C tensor of a shape and dtype.
CTensor* create(const std::vector<std::size_t>& shape, TensorDType dtype) {
    CTensor* t = nullptr;
    base::check(datamunge_linalg_Tensor_create(shape.data(), shape.size(), c_dtype(dtype), &t));
    return t;
}

/// @brief Trampoline for Tensor::apply.
datamunge_status apply_fn(double x, double* result, void* userdata) {
    return base::guard([&] { *result = (*static_cast<const std::function<double(double)>*>(userdata))(x); });
}

} // namespace

Tensor::Tensor() : Tensor(std::vector<std::size_t>{}, TensorDType::Float64) {}

Tensor::Tensor(std::vector<std::size_t> shape, TensorDType dtype) : Tensor(create(shape, dtype)) {}

Tensor::Tensor(datamunge_linalg_Tensor* handle) : handle_(handle) {
    const std::size_t* s = datamunge_linalg_Tensor_shape(handle_);
    shape_.assign(s, s + datamunge_linalg_Tensor_ndim(handle_));
}

Tensor::Tensor(const Tensor& other) {
    base::check(datamunge_linalg_Tensor_clone(other.handle_, &handle_));
    shape_ = other.shape_;
}

Tensor& Tensor::operator=(const Tensor& other) {
    if (this != &other) {
        Tensor copy(other);
        *this = std::move(copy);
    }
    return *this;
}

Tensor::Tensor(Tensor&& other) noexcept : handle_(other.handle_), shape_(std::move(other.shape_)) {
    // Leave other as a valid 0-d float64 zero; if even that allocation fails, it shares nothing.
    other.handle_ = nullptr;
    other.shape_.clear();
    if (datamunge_linalg_Tensor_create(nullptr, 0, DATAMUNGE_LINALG_TENSOR_FLOAT64, &other.handle_) != DATAMUNGE_OK)
        other.handle_ = nullptr;
}

Tensor& Tensor::operator=(Tensor&& other) noexcept {
    std::swap(handle_, other.handle_);
    std::swap(shape_, other.shape_);
    return *this;
}

Tensor::~Tensor() { datamunge_linalg_Tensor_free(handle_); }

Tensor Tensor::zeros(std::vector<std::size_t> shape) { return Tensor(std::move(shape), TensorDType::Float64); }

Tensor Tensor::ones(std::vector<std::size_t> shape) { return full(std::move(shape), 1.0); }

Tensor Tensor::full(std::vector<std::size_t> shape, double value) {
    CTensor* t = nullptr;
    return take(datamunge_linalg_Tensor_full(shape.data(), shape.size(), value, &t), t);
}

Tensor Tensor::from_values(std::vector<std::size_t> shape, std::vector<double> values) {
    CTensor* t = nullptr;
    return take(datamunge_linalg_Tensor_from_values(shape.data(), shape.size(), values.data(), values.size(), &t), t);
}

Tensor Tensor::from_bool_values(std::vector<std::size_t> shape, std::vector<int> values) {
    CTensor* t = nullptr;
    return take(datamunge_linalg_Tensor_from_bool_values(shape.data(), shape.size(), values.data(), values.size(), &t),
                t);
}

Tensor Tensor::from_string_values(std::vector<std::size_t> shape, std::vector<std::string> values) {
    std::vector<datamunge_text> texts;
    texts.reserve(values.size());
    for (const auto& v : values) texts.push_back(base::text(v));
    CTensor* t = nullptr;
    return take(datamunge_linalg_Tensor_from_string_values(shape.data(), shape.size(), texts.data(), texts.size(), &t),
                t);
}

Tensor Tensor::arange(double start, double stop, double step) {
    CTensor* t = nullptr;
    return take(datamunge_linalg_Tensor_arange(start, stop, step, &t), t);
}

Tensor Tensor::eye(std::size_t n) {
    CTensor* t = nullptr;
    return take(datamunge_linalg_Tensor_eye(n, &t), t);
}

std::size_t Tensor::ndim() const noexcept { return shape_.size(); }

const std::vector<std::size_t>& Tensor::shape() const noexcept { return shape_; }

std::size_t Tensor::size() const noexcept { return handle_ ? datamunge_linalg_Tensor_size(handle_) : 0; }

TensorDType Tensor::dtype() const noexcept {
    return handle_ ? static_cast<TensorDType>(datamunge_linalg_Tensor_dtype(handle_)) : TensorDType::Float64;
}

std::string Tensor::dtype_name() const { return datamunge_linalg_Tensor_dtype_name(handle_); }

double Tensor::at(const std::vector<std::size_t>& index) const {
    double v = 0;
    base::check(datamunge_linalg_Tensor_at(handle_, index.data(), index.size(), &v));
    return v;
}

void Tensor::set(const std::vector<std::size_t>& index, double value) {
    base::check(datamunge_linalg_Tensor_set(handle_, index.data(), index.size(), value));
}

std::string Tensor::string_at(const std::vector<std::size_t>& index) const {
    datamunge_text v{};
    base::check(datamunge_linalg_Tensor_string_at(handle_, index.data(), index.size(), &v));
    return std::string(v.data, v.size);
}

void Tensor::set_string(const std::vector<std::size_t>& index, const std::string& value) {
    base::check(datamunge_linalg_Tensor_set_string(handle_, index.data(), index.size(), base::text(value)));
}

double Tensor::at_flat(std::size_t i) const {
    double v = 0;
    base::check(datamunge_linalg_Tensor_at_flat(handle_, i, &v));
    return v;
}

void Tensor::set_flat(std::size_t i, double value) { base::check(datamunge_linalg_Tensor_set_flat(handle_, i, value)); }

std::string Tensor::string_at_flat(std::size_t i) const {
    datamunge_text v{};
    base::check(datamunge_linalg_Tensor_string_at_flat(handle_, i, &v));
    return std::string(v.data, v.size);
}

void Tensor::set_string_flat(std::size_t i, const std::string& value) {
    base::check(datamunge_linalg_Tensor_set_string_flat(handle_, i, base::text(value)));
}

Tensor Tensor::reshape(std::vector<std::size_t> new_shape) const {
    CTensor* t = nullptr;
    return take(datamunge_linalg_Tensor_reshape(handle_, new_shape.data(), new_shape.size(), &t), t);
}

Tensor Tensor::flatten() const {
    CTensor* t = nullptr;
    return take(datamunge_linalg_Tensor_flatten(handle_, &t), t);
}

Tensor Tensor::transpose(std::vector<std::size_t> permutation) const {
    CTensor* t = nullptr;
    return take(datamunge_linalg_Tensor_transpose(handle_, permutation.data(), permutation.size(), &t), t);
}

Tensor Tensor::squeeze() const {
    CTensor* t = nullptr;
    return take(datamunge_linalg_Tensor_squeeze(handle_, &t), t);
}

Tensor Tensor::squeeze_axis(std::size_t axis) const {
    CTensor* t = nullptr;
    return take(datamunge_linalg_Tensor_squeeze_axis(handle_, axis, &t), t);
}

Tensor Tensor::expand_dims(std::size_t axis) const {
    CTensor* t = nullptr;
    return take(datamunge_linalg_Tensor_expand_dims(handle_, axis, &t), t);
}

Tensor Tensor::slice(std::size_t axis, std::size_t start, std::size_t stop, std::size_t step) const {
    CTensor* t = nullptr;
    return take(datamunge_linalg_Tensor_slice(handle_, axis, start, stop, step, &t), t);
}

Tensor Tensor::index_select(std::size_t axis, const std::vector<std::size_t>& indices) const {
    CTensor* t = nullptr;
    return take(datamunge_linalg_Tensor_index_select(handle_, axis, indices.data(), indices.size(), &t), t);
}

Tensor Tensor::concatenate(const std::vector<Tensor>& tensors, std::size_t axis) {
    std::vector<const CTensor*> handles;
    handles.reserve(tensors.size());
    for (const auto& x : tensors) handles.push_back(x.handle_);
    CTensor* t = nullptr;
    return take(datamunge_linalg_Tensor_concatenate(handles.data(), handles.size(), axis, &t), t);
}

Tensor Tensor::stack(const std::vector<Tensor>& tensors, std::size_t axis) {
    std::vector<const CTensor*> handles;
    handles.reserve(tensors.size());
    for (const auto& x : tensors) handles.push_back(x.handle_);
    CTensor* t = nullptr;
    return take(datamunge_linalg_Tensor_stack(handles.data(), handles.size(), axis, &t), t);
}

/// @brief Defines a broadcasting binary method.
#define DATAMUNGE_TENSOR_BINARY(name, op)                                                    \
    Tensor Tensor::name(const Tensor& other) const {                                         \
        CTensor* t = nullptr;                                                                \
        return take(datamunge_linalg_Tensor_binary(handle_, other.handle_, op, &t), t);      \
    }
DATAMUNGE_TENSOR_BINARY(add, DATAMUNGE_LINALG_TENSOR_ADD)
DATAMUNGE_TENSOR_BINARY(subtract, DATAMUNGE_LINALG_TENSOR_SUBTRACT)
DATAMUNGE_TENSOR_BINARY(multiply, DATAMUNGE_LINALG_TENSOR_MULTIPLY)
DATAMUNGE_TENSOR_BINARY(divide, DATAMUNGE_LINALG_TENSOR_DIVIDE)
DATAMUNGE_TENSOR_BINARY(power, DATAMUNGE_LINALG_TENSOR_POWER)
DATAMUNGE_TENSOR_BINARY(equal, DATAMUNGE_LINALG_TENSOR_EQUAL)
DATAMUNGE_TENSOR_BINARY(not_equal, DATAMUNGE_LINALG_TENSOR_NOT_EQUAL)
DATAMUNGE_TENSOR_BINARY(less, DATAMUNGE_LINALG_TENSOR_LESS)
DATAMUNGE_TENSOR_BINARY(less_equal, DATAMUNGE_LINALG_TENSOR_LESS_EQUAL)
DATAMUNGE_TENSOR_BINARY(greater, DATAMUNGE_LINALG_TENSOR_GREATER)
DATAMUNGE_TENSOR_BINARY(greater_equal, DATAMUNGE_LINALG_TENSOR_GREATER_EQUAL)
#undef DATAMUNGE_TENSOR_BINARY

/// @brief Defines a unary method (with or without a scalar argument).
#define DATAMUNGE_TENSOR_UNARY(name, op, param, arg)                                    \
    Tensor Tensor::name(param) const {                                                  \
        CTensor* t = nullptr;                                                           \
        return take(datamunge_linalg_Tensor_unary(handle_, op, arg, &t), t);            \
    }
DATAMUNGE_TENSOR_UNARY(add_scalar, DATAMUNGE_LINALG_TENSOR_ADD_SCALAR, double scalar, scalar)
DATAMUNGE_TENSOR_UNARY(subtract_scalar, DATAMUNGE_LINALG_TENSOR_SUBTRACT_SCALAR, double scalar, scalar)
DATAMUNGE_TENSOR_UNARY(multiply_scalar, DATAMUNGE_LINALG_TENSOR_MULTIPLY_SCALAR, double scalar, scalar)
DATAMUNGE_TENSOR_UNARY(divide_scalar, DATAMUNGE_LINALG_TENSOR_DIVIDE_SCALAR, double scalar, scalar)
DATAMUNGE_TENSOR_UNARY(power_scalar, DATAMUNGE_LINALG_TENSOR_POWER_SCALAR, double exponent, exponent)
DATAMUNGE_TENSOR_UNARY(negate, DATAMUNGE_LINALG_TENSOR_NEGATE, , 0.0)
DATAMUNGE_TENSOR_UNARY(abs, DATAMUNGE_LINALG_TENSOR_ABS, , 0.0)
DATAMUNGE_TENSOR_UNARY(sqrt, DATAMUNGE_LINALG_TENSOR_SQRT, , 0.0)
DATAMUNGE_TENSOR_UNARY(exp, DATAMUNGE_LINALG_TENSOR_EXP, , 0.0)
DATAMUNGE_TENSOR_UNARY(log, DATAMUNGE_LINALG_TENSOR_LOG, , 0.0)
#undef DATAMUNGE_TENSOR_UNARY

Tensor Tensor::apply(const std::function<double(double)>& fn) const {
    CTensor* t = nullptr;
    return take(datamunge_linalg_Tensor_apply(handle_, apply_fn, const_cast<std::function<double(double)>*>(&fn), &t),
                t);
}

/// @brief Defines a whole-tensor reduction returning double.
#define DATAMUNGE_TENSOR_REDUCE(name, op, type)                                         \
    type Tensor::name() const {                                                         \
        double r = 0;                                                                   \
        base::check(datamunge_linalg_Tensor_reduce(handle_, op, &r));                   \
        return static_cast<type>(r);                                                    \
    }
DATAMUNGE_TENSOR_REDUCE(sum, DATAMUNGE_LINALG_TENSOR_SUM, double)
DATAMUNGE_TENSOR_REDUCE(mean, DATAMUNGE_LINALG_TENSOR_MEAN, double)
DATAMUNGE_TENSOR_REDUCE(max, DATAMUNGE_LINALG_TENSOR_MAX, double)
DATAMUNGE_TENSOR_REDUCE(min, DATAMUNGE_LINALG_TENSOR_MIN, double)
DATAMUNGE_TENSOR_REDUCE(prod, DATAMUNGE_LINALG_TENSOR_PROD, double)
DATAMUNGE_TENSOR_REDUCE(argmax, DATAMUNGE_LINALG_TENSOR_ARGMAX, std::size_t)
DATAMUNGE_TENSOR_REDUCE(argmin, DATAMUNGE_LINALG_TENSOR_ARGMIN, std::size_t)
#undef DATAMUNGE_TENSOR_REDUCE

bool Tensor::all() const {
    double r = 0;
    base::check(datamunge_linalg_Tensor_reduce(handle_, DATAMUNGE_LINALG_TENSOR_ALL, &r));
    return r != 0;
}

bool Tensor::any() const {
    double r = 0;
    base::check(datamunge_linalg_Tensor_reduce(handle_, DATAMUNGE_LINALG_TENSOR_ANY, &r));
    return r != 0;
}

/// @brief Defines a per-axis reduction.
#define DATAMUNGE_TENSOR_REDUCE_AXIS(name, op)                                                   \
    Tensor Tensor::name(std::size_t axis, bool keepdims) const {                                 \
        CTensor* t = nullptr;                                                                    \
        return take(datamunge_linalg_Tensor_reduce_axis(handle_, op, axis, keepdims, &t), t);    \
    }
DATAMUNGE_TENSOR_REDUCE_AXIS(sum_axis, DATAMUNGE_LINALG_TENSOR_SUM)
DATAMUNGE_TENSOR_REDUCE_AXIS(mean_axis, DATAMUNGE_LINALG_TENSOR_MEAN)
DATAMUNGE_TENSOR_REDUCE_AXIS(max_axis, DATAMUNGE_LINALG_TENSOR_MAX)
DATAMUNGE_TENSOR_REDUCE_AXIS(min_axis, DATAMUNGE_LINALG_TENSOR_MIN)
DATAMUNGE_TENSOR_REDUCE_AXIS(prod_axis, DATAMUNGE_LINALG_TENSOR_PROD)
DATAMUNGE_TENSOR_REDUCE_AXIS(argmax_axis, DATAMUNGE_LINALG_TENSOR_ARGMAX)
DATAMUNGE_TENSOR_REDUCE_AXIS(argmin_axis, DATAMUNGE_LINALG_TENSOR_ARGMIN)
#undef DATAMUNGE_TENSOR_REDUCE_AXIS

Tensor Tensor::matmul(const Tensor& other) const {
    // TODO(c-port): move to C with the nn GEMM (plans/c-port.md, Phase 3 nn/blas).
    for (const Tensor* t : {this, &other})
        if (t->dtype() == TensorDType::String)
            throw std::invalid_argument("Tensor::matmul: operation requires a numeric (float64/bool) dtype, got 'string'");
    if (ndim() != 2 || other.ndim() != 2)
        throw std::invalid_argument("Tensor::matmul: both tensors must be 2-D (use dot/outer for 1-D)");
    if (shape_[1] != other.shape_[0]) throw std::invalid_argument("Tensor::matmul: inner dimensions do not match");
    const std::size_t m = shape_[0], k = shape_[1], n = other.shape_[1];
    Tensor result({m, n}, TensorDType::Float64);
    if (m == 0 || n == 0 || k == 0) return result;
    // Bool operands are read as 0/1 doubles.
    const auto numeric = [](const Tensor& t, std::vector<double>& converted) -> const double* {
        if (const double* d = datamunge_linalg_Tensor_f64_data(t.handle_)) return d;
        const std::uint8_t* bits = datamunge_linalg_Tensor_bool_data(t.handle_);
        converted.assign(bits, bits + t.size());
        return converted.data();
    };
    std::vector<double> left_conversion, right_conversion;
    const double* left = numeric(*this, left_conversion);
    const double* right = numeric(other, right_conversion);
    double* output = datamunge_linalg_Tensor_f64_data(result.handle_);
    // The shared GEMM's CBLAS interface uses int dimensions. Keep a raw-buffer
    // fallback for larger shapes instead of silently narrowing their dimensions.
    if (std::max({m, n, k}) <= static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        datamunge::nn::detail::gemm(false, false, static_cast<std::int64_t>(m), static_cast<std::int64_t>(n),
                                    static_cast<std::int64_t>(k), 1.0, left, static_cast<std::int64_t>(k), right,
                                    static_cast<std::int64_t>(n), 0.0, output, static_cast<std::int64_t>(n));
    } else {
        for (std::size_t i = 0; i < m; ++i)
            for (std::size_t p = 0; p < k; ++p)
                for (std::size_t j = 0; j < n; ++j) output[i * n + j] += left[i * k + p] * right[p * n + j];
    }
    return result;
}

double Tensor::dot(const Tensor& other) const {
    double r = 0;
    base::check(datamunge_linalg_Tensor_dot(handle_, other.handle_, &r));
    return r;
}

Tensor Tensor::outer(const Tensor& other) const {
    CTensor* t = nullptr;
    return take(datamunge_linalg_Tensor_outer(handle_, other.handle_, &t), t);
}

std::string Tensor::to_string(std::size_t max_elements) const {
    char* text = nullptr;
    base::check(datamunge_linalg_Tensor_to_string(handle_, max_elements, &text));
    return base::take_string(text);
}

} // namespace datamunge::linalg
