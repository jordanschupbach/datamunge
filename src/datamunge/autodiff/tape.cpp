/// @file tape.cpp
/// @brief C++ ownership and operator adapters for the C reverse-mode tape.
#include <datamunge/autodiff/tape.hpp>
#include <stdexcept>
#include <utility>

namespace datamunge::autodiff {

Tape::Tape(const Tape& other) {
  if (!other.size())
    return;
  datamunge_autodiff_Tape* copy = nullptr;
  base::check(datamunge_autodiff_Tape_clone(other.tape_.get(), &copy));
  tape_.reset(copy);
}

Tape& Tape::operator=(const Tape& other) {
  if (this != &other) {
    Tape copy(other);
    tape_ = std::move(copy.tape_);
  }
  return *this;
}

datamunge_autodiff_Tape* Tape::writable() {
  if (!tape_) {
    datamunge_autodiff_Tape* tape = nullptr;
    base::check(datamunge_autodiff_Tape_create(&tape));
    tape_.reset(tape);
  }
  return tape_.get();
}

std::size_t Tape::size() const noexcept {
  return datamunge_autodiff_Tape_size(tape_.get());
}

double Tape::value_at(std::size_t index) const {
  double value = 0;
  base::check(datamunge_autodiff_Tape_value_at(tape_.get(), index, &value));
  return value;
}

std::size_t Tape::new_leaf(double value) {
  std::size_t index = 0;
  base::check(datamunge_autodiff_Tape_new_leaf(writable(), value, &index));
  return index;
}

std::size_t Tape::record_unary(double value, std::size_t a, double grad_a) {
  std::size_t index = 0;
  base::check(datamunge_autodiff_Tape_record_unary(writable(), value, a, grad_a, &index));
  return index;
}

std::size_t
Tape::record_binary(double value, std::size_t a, double grad_a, std::size_t b, double grad_b) {
  std::size_t index = 0;
  base::check(
      datamunge_autodiff_Tape_record_binary(writable(), value, a, grad_a, b, grad_b, &index));
  return index;
}

std::vector<double> Tape::backward(std::size_t output) const {
  if (output >= size())
    throw std::out_of_range("Tape::backward: output index out of range");
  std::vector<double> adjoints(size());
  base::check(
      datamunge_autodiff_Tape_backward(tape_.get(), output, adjoints.data(), adjoints.size()));
  return adjoints;
}

Var::Var(Tape& tape, double value) : tape_(&tape), index_(tape.new_leaf(value)), value_(value) {}

Var::Var(Tape& tape, std::size_t index, double value) noexcept
    : tape_(&tape), index_(index), value_(value) {}

namespace detail {
const datamunge_autodiff_Tape* TapeAccess::native(const Tape& tape) noexcept {
  return tape.tape_.get();
}

datamunge_autodiff_Var TapeAccess::native(const Var& x) {
  return {x.tape().writable(), x.index(), x.value()};
}

datamunge_autodiff_Tape* TapeAccess::writable(Tape& tape) {
  return tape.writable();
}
} // namespace detail

namespace {

/// @brief Record one native operation and wrap its node index and primal value.
template<class Op, class... Args>
Var apply(Tape& tape, Op operation, Args... args) {
  datamunge_autodiff_Var result{};
  base::check(operation(args..., &result));
  return Var(tape, result.index, result.value);
}

/// @brief Check C++ tape identity before any lazy allocation on either tape.
template<class Op>
Var apply_binary(Op operation, const Var& a, const Var& b) {
  if (&a.tape() != &b.tape())
    throw std::invalid_argument("autodiff::Var: operands belong to different Tapes");
  return apply(a.tape(), operation, detail::TapeAccess::native(a), detail::TapeAccess::native(b));
}

} // namespace

Var operator+(const Var& a, const Var& b) {
  return apply_binary(datamunge_autodiff_Var_add, a, b);
}

Var operator-(const Var& a, const Var& b) {
  return apply_binary(datamunge_autodiff_Var_sub, a, b);
}

Var operator*(const Var& a, const Var& b) {
  return apply_binary(datamunge_autodiff_Var_mul, a, b);
}

Var operator/(const Var& a, const Var& b) {
  return apply_binary(datamunge_autodiff_Var_div, a, b);
}

Var operator-(const Var& a) {
  return apply(a.tape(), datamunge_autodiff_Var_neg, detail::TapeAccess::native(a));
}

Var operator+(const Var& a, const double b) {
  return apply(a.tape(), datamunge_autodiff_Var_add_scalar, detail::TapeAccess::native(a), b);
}

Var operator+(const double a, const Var& b) {
  return b + a;
}

Var operator-(const Var& a, const double b) {
  return apply(a.tape(), datamunge_autodiff_Var_sub_scalar, detail::TapeAccess::native(a), b);
}

Var operator-(const double a, const Var& b) {
  return apply(b.tape(), datamunge_autodiff_Var_scalar_sub, a, detail::TapeAccess::native(b));
}

Var operator*(const Var& a, const double b) {
  return apply(a.tape(), datamunge_autodiff_Var_mul_scalar, detail::TapeAccess::native(a), b);
}

Var operator*(const double a, const Var& b) {
  return b * a;
}

Var operator/(const Var& a, const double b) {
  return apply(a.tape(), datamunge_autodiff_Var_div_scalar, detail::TapeAccess::native(a), b);
}

Var operator/(const double a, const Var& b) {
  return apply(b.tape(), datamunge_autodiff_Var_scalar_div, a, detail::TapeAccess::native(b));
}

Var pow(const Var& x, const double p) {
  return apply(x.tape(), datamunge_autodiff_Var_pow, detail::TapeAccess::native(x), p);
}

Var exp(const Var& x) {
  return apply(x.tape(), datamunge_autodiff_Var_exp, detail::TapeAccess::native(x));
}

Var log(const Var& x) {
  return apply(x.tape(), datamunge_autodiff_Var_log, detail::TapeAccess::native(x));
}

Var sqrt(const Var& x) {
  return apply(x.tape(), datamunge_autodiff_Var_sqrt, detail::TapeAccess::native(x));
}

Var sin(const Var& x) {
  return apply(x.tape(), datamunge_autodiff_Var_sin, detail::TapeAccess::native(x));
}

Var cos(const Var& x) {
  return apply(x.tape(), datamunge_autodiff_Var_cos, detail::TapeAccess::native(x));
}

Var tan(const Var& x) {
  return apply(x.tape(), datamunge_autodiff_Var_tan, detail::TapeAccess::native(x));
}

Var tanh(const Var& x) {
  return apply(x.tape(), datamunge_autodiff_Var_tanh, detail::TapeAccess::native(x));
}

Var abs(const Var& x) {
  return apply(x.tape(), datamunge_autodiff_Var_abs, detail::TapeAccess::native(x));
}

} // namespace datamunge::autodiff
