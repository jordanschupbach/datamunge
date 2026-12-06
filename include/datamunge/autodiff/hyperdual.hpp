#pragma once

#include <cmath>
#include <datamunge/autodiff/hyperdual.h>

namespace datamunge::autodiff {

/// @brief A second-order forward-mode dual number carrying a value along with derivatives
///        along two independent seed directions and their exact mixed second partial --
///        i.e. x = x0 + eps1*dx1 + eps2*dx2 + eps1*eps2*dx12 with eps1^2 = eps2^2 = 0.
///        Seeding eps1 along e_i and eps2 along e_j and evaluating f yields
///        d^2f/dx_i dx_j exactly (to machine precision, unlike finite differences).
class HyperDual {
public:
    HyperDual() = default;
    explicit HyperDual(double value, double eps1 = 0.0, double eps2 = 0.0, double eps1eps2 = 0.0)
        : number_{value, eps1, eps2, eps1eps2} {}

    [[nodiscard]] double value() const noexcept { return number_.value; }
    [[nodiscard]] double eps1() const noexcept { return number_.eps1; }
    [[nodiscard]] double eps2() const noexcept { return number_.eps2; }
    [[nodiscard]] double eps1eps2() const noexcept { return number_.eps1eps2; }

    HyperDual operator+(const HyperDual& o) const { return from_c(datamunge_autodiff_HyperDual_add(number_, o.number_)); }
    HyperDual operator-(const HyperDual& o) const { return from_c(datamunge_autodiff_HyperDual_sub(number_, o.number_)); }
    HyperDual operator-() const { return from_c(datamunge_autodiff_HyperDual_neg(number_)); }
    HyperDual operator*(const HyperDual& o) const { return from_c(datamunge_autodiff_HyperDual_mul(number_, o.number_)); }
    HyperDual operator/(const HyperDual& o) const;

    HyperDual operator+(double s) const { return from_c(datamunge_autodiff_HyperDual_add_scalar(number_, s)); }
    HyperDual operator-(double s) const { return from_c(datamunge_autodiff_HyperDual_sub_scalar(number_, s)); }
    HyperDual operator*(double s) const { return from_c(datamunge_autodiff_HyperDual_mul_scalar(number_, s)); }
    HyperDual operator/(double s) const { return from_c(datamunge_autodiff_HyperDual_div_scalar(number_, s)); }

    friend HyperDual operator+(double s, const HyperDual& d) { return d + s; }
    friend HyperDual operator-(double s, const HyperDual& d) {
        return from_c(datamunge_autodiff_HyperDual_scalar_sub(s, d.number_));
    }
    friend HyperDual operator*(double s, const HyperDual& d) { return d * s; }
    friend HyperDual operator/(double s, const HyperDual& d) { return HyperDual(s) / d; }

private:
    datamunge_autodiff_HyperDual number_{};

    /// @brief Wrap the value returned by the C arithmetic.
    static HyperDual from_c(datamunge_autodiff_HyperDual result) {
        return HyperDual(result.value, result.eps1, result.eps2, result.eps1eps2);
    }
};

/// @brief Composes a scalar function f, given f(u0), f'(u0), f''(u0), with a HyperDual
///        argument via the (second-order) chain rule -- the shared machinery behind every
///        unary math function below.
inline HyperDual hyperdual_chain(double f0, double f1, double f2, const HyperDual& x) {
    const auto result = datamunge_autodiff_HyperDual_hyperdual_chain(f0, f1, f2, {x.value(), x.eps1(), x.eps2(), x.eps1eps2()});
    return HyperDual(result.value, result.eps1, result.eps2, result.eps1eps2);
}

inline HyperDual reciprocal(const HyperDual& x) {
    const auto result = datamunge_autodiff_HyperDual_reciprocal({x.value(), x.eps1(), x.eps2(), x.eps1eps2()});
    return HyperDual(result.value, result.eps1, result.eps2, result.eps1eps2);
}

inline HyperDual HyperDual::operator/(const HyperDual& o) const { return from_c(datamunge_autodiff_HyperDual_div(number_, o.number_)); }

inline HyperDual pow(const HyperDual& x, double p) {
    const auto result = datamunge_autodiff_HyperDual_pow({x.value(), x.eps1(), x.eps2(), x.eps1eps2()}, p);
    return HyperDual(result.value, result.eps1, result.eps2, result.eps1eps2);
}
inline HyperDual exp(const HyperDual& x) {
    const auto result = datamunge_autodiff_HyperDual_exp({x.value(), x.eps1(), x.eps2(), x.eps1eps2()});
    return HyperDual(result.value, result.eps1, result.eps2, result.eps1eps2);
}
inline HyperDual log(const HyperDual& x) {
    const auto result = datamunge_autodiff_HyperDual_log({x.value(), x.eps1(), x.eps2(), x.eps1eps2()});
    return HyperDual(result.value, result.eps1, result.eps2, result.eps1eps2);
}
inline HyperDual sqrt(const HyperDual& x) {
    const auto result = datamunge_autodiff_HyperDual_sqrt({x.value(), x.eps1(), x.eps2(), x.eps1eps2()});
    return HyperDual(result.value, result.eps1, result.eps2, result.eps1eps2);
}
inline HyperDual sin(const HyperDual& x) {
    const auto result = datamunge_autodiff_HyperDual_sin({x.value(), x.eps1(), x.eps2(), x.eps1eps2()});
    return HyperDual(result.value, result.eps1, result.eps2, result.eps1eps2);
}
inline HyperDual cos(const HyperDual& x) {
    const auto result = datamunge_autodiff_HyperDual_cos({x.value(), x.eps1(), x.eps2(), x.eps1eps2()});
    return HyperDual(result.value, result.eps1, result.eps2, result.eps1eps2);
}
inline HyperDual tan(const HyperDual& x) {
    const auto result = datamunge_autodiff_HyperDual_tan({x.value(), x.eps1(), x.eps2(), x.eps1eps2()});
    return HyperDual(result.value, result.eps1, result.eps2, result.eps1eps2);
}
inline HyperDual tanh(const HyperDual& x) {
    const auto result = datamunge_autodiff_HyperDual_tanh({x.value(), x.eps1(), x.eps2(), x.eps1eps2()});
    return HyperDual(result.value, result.eps1, result.eps2, result.eps1eps2);
}

} // namespace datamunge::autodiff
