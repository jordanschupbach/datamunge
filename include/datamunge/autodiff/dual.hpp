#pragma once

#include <cmath>
#include <datamunge/autodiff/dual.h>

namespace datamunge::autodiff {

/// @brief A first-order forward-mode dual number: tracks a value together with its
///        derivative with respect to a single seed variable through every operation.
///        Evaluating a function on a Dual seeded with derivative=1 computes both the
///        function's value and its exact derivative in one forward pass.
class Dual {
public:
    Dual() = default;
    explicit Dual(double value, double derivative = 0.0) : number_{value, derivative} {}

    [[nodiscard]] double value() const noexcept { return number_.value; }
    [[nodiscard]] double derivative() const noexcept { return number_.derivative; }

    Dual operator+(const Dual& o) const { return from_c(datamunge_autodiff_Dual_add(number_, o.number_)); }
    Dual operator-(const Dual& o) const { return from_c(datamunge_autodiff_Dual_sub(number_, o.number_)); }
    Dual operator-() const { return from_c(datamunge_autodiff_Dual_neg(number_)); }
    Dual operator*(const Dual& o) const { return from_c(datamunge_autodiff_Dual_mul(number_, o.number_)); }
    Dual operator/(const Dual& o) const { return from_c(datamunge_autodiff_Dual_div(number_, o.number_)); }

    Dual operator+(double s) const { return from_c(datamunge_autodiff_Dual_add_scalar(number_, s)); }
    Dual operator-(double s) const { return from_c(datamunge_autodiff_Dual_sub_scalar(number_, s)); }
    Dual operator*(double s) const { return from_c(datamunge_autodiff_Dual_mul_scalar(number_, s)); }
    Dual operator/(double s) const { return from_c(datamunge_autodiff_Dual_div_scalar(number_, s)); }

    friend Dual operator+(double s, const Dual& d) { return d + s; }
    friend Dual operator-(double s, const Dual& d) { return from_c(datamunge_autodiff_Dual_scalar_sub(s, d.number_)); }
    friend Dual operator*(double s, const Dual& d) { return d * s; }
    friend Dual operator/(double s, const Dual& d) { return Dual(s, 0.0) / d; }

private:
    datamunge_autodiff_Dual number_{};

    /// @brief Wrap the value returned by the C arithmetic.
    static Dual from_c(datamunge_autodiff_Dual result) {
        return Dual(result.value, result.derivative);
    }
};

inline Dual pow(const Dual& x, double p) {
    const auto result = datamunge_autodiff_Dual_pow({x.value(), x.derivative()}, p);
    return Dual(result.value, result.derivative);
}
inline Dual exp(const Dual& x) {
    const auto result = datamunge_autodiff_Dual_exp({x.value(), x.derivative()});
    return Dual(result.value, result.derivative);
}
inline Dual log(const Dual& x) {
    const auto result = datamunge_autodiff_Dual_log({x.value(), x.derivative()});
    return Dual(result.value, result.derivative);
}
inline Dual sqrt(const Dual& x) {
    const auto result = datamunge_autodiff_Dual_sqrt({x.value(), x.derivative()});
    return Dual(result.value, result.derivative);
}
inline Dual sin(const Dual& x) {
    const auto result = datamunge_autodiff_Dual_sin({x.value(), x.derivative()});
    return Dual(result.value, result.derivative);
}
inline Dual cos(const Dual& x) {
    const auto result = datamunge_autodiff_Dual_cos({x.value(), x.derivative()});
    return Dual(result.value, result.derivative);
}
inline Dual tan(const Dual& x) {
    const auto result = datamunge_autodiff_Dual_tan({x.value(), x.derivative()});
    return Dual(result.value, result.derivative);
}
inline Dual tanh(const Dual& x) {
    const auto result = datamunge_autodiff_Dual_tanh({x.value(), x.derivative()});
    return Dual(result.value, result.derivative);
}
inline Dual abs(const Dual& x) {
    const auto result = datamunge_autodiff_Dual_abs({x.value(), x.derivative()});
    return Dual(result.value, result.derivative);
}

} // namespace datamunge::autodiff
