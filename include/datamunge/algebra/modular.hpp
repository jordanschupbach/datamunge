#pragma once

#include <datamunge/algebra/modular.h>
#include <datamunge/base/bridge.hpp>

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace datamunge::algebra {

namespace detail {
[[nodiscard]] inline std::int64_t to_integer(double v) { return datamunge_algebra_to_integer(v); }
} // namespace detail

/// @brief (base^exponent) mod modulus via binary exponentiation. All three arguments and the
///        result are doubles holding exact integer values -- this module avoids std::size_t
///        and other unsigned fixed-width types in binding-facing signatures, so plain `double`
///        (exact up to 2^53) is used for modular-integer arithmetic throughout.
/// @throws std::invalid_argument if modulus <= 0 or exponent < 0.
[[nodiscard]] inline double mod_pow(double base, double exponent, double modulus) {
    double out = 0;
    datamunge::base::check(datamunge_algebra_mod_pow(base, exponent, modulus, &out));
    return out;
}

/// @brief Modular multiplicative inverse of a mod m, via the extended Euclidean algorithm.
/// @throws std::invalid_argument if gcd(a, m) != 1 (no inverse exists) or m <= 0.
[[nodiscard]] inline double mod_inverse(double a, double m) {
    double out = 0;
    base::check(datamunge_algebra_mod_inverse(a, m, &out));
    return out;
}

/// @brief Chinese Remainder Theorem: the unique x in [0, product(moduli)) such that
///        `x == remainders[i] (mod moduli[i])` for every i, given pairwise-coprime positive
///        moduli.
/// @throws std::invalid_argument if sizes disagree, are empty, a modulus is non-positive, the
///         moduli aren't pairwise coprime, or the combined modulus would exceed 2^53 (past the
///         point a double can represent every integer exactly).
[[nodiscard]] inline double crt(const std::vector<double>& remainders, const std::vector<double>& moduli) {
    double out = 0;
    base::check(datamunge_algebra_crt(remainders.data(), remainders.size(), moduli.data(), moduli.size(), &out));
    return out;
}

} // namespace datamunge::algebra
