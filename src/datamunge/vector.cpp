/// @file vector.cpp
/// @brief Legacy eager vector ABI entry points, scalar kernels, reductions and random sampling.

#include <datamunge/vector.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/vector.h>

#include <vector>

#include <ostream>
#include <stdexcept>
#include <string>

namespace datamunge {

std::string vector_detail::scalar_text(double value) {
  char buffer[64];
  const std::size_t n = datamunge_vector_scalar_text(value, buffer, sizeof buffer);
  return std::string(buffer, n);
}

Vector<> c(std::initializer_list<double> values) { return Vector<>(values); }

Vector<int> factor(const Vector<std::string>& values) {
  std::vector<datamunge_text> texts;
  texts.reserve(values.size());
  for (const auto& value : values) texts.push_back({value.data(), value.size()});
  std::vector<int> result(values.size());
  base::check(datamunge_vector_factor(texts.data(), texts.size(), result.data()));
  return result;
}

namespace {

/// Mutable contiguous storage of @p v (null when empty).
double* data(Vector<>& v) { return v.empty() ? nullptr : &v[0]; }

Vector<> unary(Vector<> v, datamunge_vector_UnaryOp op) {
  datamunge_vector_unary_f64(op, data(v), v.size());
  return v;
}

Vector<> scalar(Vector<> v, datamunge_vector_BinaryOp op, double s, bool scalar_first) {
  datamunge_vector_scalar_f64(op, data(v), v.size(), s, scalar_first);
  return v;
}

} // namespace

Vector<> operator-(Vector<> v) { return unary(std::move(v), DATAMUNGE_VECTOR_NEGATE); }
Vector<> operator+(Vector<> lhs, const Vector<>& rhs) { return lhs += rhs; }
Vector<> operator-(Vector<> lhs, const Vector<>& rhs) { return lhs -= rhs; }
Vector<> operator*(Vector<> lhs, const Vector<>& rhs) { return lhs *= rhs; }
Vector<> operator/(Vector<> lhs, const Vector<>& rhs) { return lhs /= rhs; }
Vector<> operator+(Vector<> lhs, double rhs) { return scalar(std::move(lhs), DATAMUNGE_VECTOR_ADD, rhs, false); }
Vector<> operator-(Vector<> lhs, double rhs) { return scalar(std::move(lhs), DATAMUNGE_VECTOR_SUBTRACT, rhs, false); }
Vector<> operator*(Vector<> lhs, double rhs) { return scalar(std::move(lhs), DATAMUNGE_VECTOR_MULTIPLY, rhs, false); }
Vector<> operator/(Vector<> lhs, double rhs) { return scalar(std::move(lhs), DATAMUNGE_VECTOR_DIVIDE, rhs, false); }
Vector<> operator+(double lhs, Vector<> rhs) { return scalar(std::move(rhs), DATAMUNGE_VECTOR_ADD, lhs, false); }
Vector<> operator-(double lhs, Vector<> rhs) { return scalar(std::move(rhs), DATAMUNGE_VECTOR_SUBTRACT, lhs, true); }
Vector<> operator*(double lhs, Vector<> rhs) { return scalar(std::move(rhs), DATAMUNGE_VECTOR_MULTIPLY, lhs, false); }
Vector<> operator/(double lhs, Vector<> rhs) { return scalar(std::move(rhs), DATAMUNGE_VECTOR_DIVIDE, lhs, true); }
Vector<> sin(Vector<> v) { return unary(std::move(v), DATAMUNGE_VECTOR_SIN); }
Vector<> cos(Vector<> v) { return unary(std::move(v), DATAMUNGE_VECTOR_COS); }
Vector<> tan(Vector<> v) { return unary(std::move(v), DATAMUNGE_VECTOR_TAN); }
Vector<> exp(Vector<> v) { return unary(std::move(v), DATAMUNGE_VECTOR_EXP); }
Vector<> log(Vector<> v) { return unary(std::move(v), DATAMUNGE_VECTOR_LOG); }
Vector<> sqrt(Vector<> v) { return unary(std::move(v), DATAMUNGE_VECTOR_SQRT); }
Vector<> abs(Vector<> v) { return unary(std::move(v), DATAMUNGE_VECTOR_ABS); }

Vector<> pow(Vector<> v, double exponent) {
  datamunge_vector_pow_f64(data(v), v.size(), exponent);
  return v;
}

double round(double value, int digits) { return datamunge_vector_round(value, digits); }

Vector<> round(Vector<> v, int digits) {
  datamunge_vector_round_f64(data(v), v.size(), digits);
  return v;
}

Vector<> seql(double from, double to, std::size_t n) {
  Vector<> v(n);
  datamunge_vector_seql(from, to, n, data(v));
  return v;
}

double sum(const Vector<>& v) { return datamunge_vector_sum(v.values().data(), v.size()); }

double mean(const Vector<>& v) { return datamunge_vector_mean(v.values().data(), v.size()); }

double median(const Vector<>& v) {
  double out = 0;
  base::check(datamunge_vector_median(v.values().data(), v.size(), &out));
  return out;
}

double sd(const Vector<>& v) { return datamunge_vector_sd(v.values().data(), v.size()); }

void set_seed(std::uint64_t seed) { datamunge_vector_set_seed(seed); }

Vector<> unif(double lower, double upper, std::size_t n) {
  Vector<> v(n);
  base::check(datamunge_vector_runif(lower, upper, n, data(v)));
  return v;
}

Vector<> runif(double lower, double upper, std::size_t n) { return unif(lower, upper, n); }

linalg::Tensor runif(std::vector<std::size_t> shape, double lower, double upper) {
  std::size_t size = 0;
  base::check(datamunge_vector_shape_size(shape.data(), shape.size(), &size));
  linalg::Tensor result(std::move(shape));
  std::vector<double> draws(result.size());
  base::check(datamunge_vector_runif(lower, upper, draws.size(), draws.data()));
  for (std::size_t i = 0; i < draws.size(); ++i) result.set_flat(i, draws[i]);
  return result;
}

linalg::Tensor runif(std::initializer_list<std::size_t> shape, double lower, double upper) {
  return runif(std::vector<std::size_t>(shape), lower, upper);
}

Vector<> rnorm(double mean, double sd, std::size_t n) {
  Vector<> v(n);
  base::check(datamunge_vector_rnorm(mean, sd, n, data(v)));
  return v;
}

} // namespace datamunge
