#pragma once

#include <datamunge/algebra/factorization.h>
#include <datamunge/algebra/polynomial.hpp>
#include <datamunge/algebra/polynomial_roots.hpp>
#include <datamunge/algebra/square_free.hpp>

#include <datamunge/base/bridge.hpp>

#include <cmath>
#include <vector>

namespace datamunge::algebra {

/// @brief One irreducible-over-R factor of a real factorization: `factor` is either linear
///        (x - r) for a real root r, or an irreducible real quadratic (x^2 + bx + c, for a
///        complex-conjugate root pair), appearing with `multiplicity` in the original
///        polynomial.
struct RealFactor {
    Polynomial factor;
    int multiplicity = 0;
};

/// @brief Factors p over the reals into irreducible linear/quadratic pieces plus the overall
///        scale needed to reconstruct p exactly:
///        p == leading_coefficient * prod(factors[i].factor ^ factors[i].multiplicity).
struct RealFactorization {
    std::vector<RealFactor> factors;
    double leading_coefficient = 1.0;

    [[nodiscard]] std::size_t num_factors() const { return factors.size(); }
    [[nodiscard]] const RealFactor& factor_at(std::size_t index) const { return factors.at(index); }
};

/// @brief Factors p over the reals: splits it into square-free pieces via
///        square_free_factorization() (each with its own multiplicity), then finds every root
///        of each piece via complex_roots() -- safe here since a square-free piece has, by
///        construction, only distinct roots, exactly the case complex_roots() converges best
///        on -- and pairs up complex-conjugate roots into real quadratic factors, leaving real
///        roots as linear factors. This is the numeric analog of "factor()" in an exact CAS:
///        for a floating-point polynomial with no assumed rational structure, linear and
///        quadratic real factors are as far as factoring over R can go (see rational_roots()
///        for an exact search restricted to genuinely rational roots instead).
/// @param conjugate_tolerance Two roots are treated as a real root (imaginary part ~ 0) or a
///        conjugate pair (matching real parts, opposite imaginary parts) when within this
///        tolerance of the corresponding exact relationship.
[[nodiscard]] inline RealFactorization factor_over_reals(const Polynomial& p, double conjugate_tolerance = 1e-6) {
    datamunge_algebra_RealFactor* factors = nullptr;
    std::size_t count = 0;
    double lead = 0.0;
    base::check(datamunge_algebra_factor_over_reals(p.coefficients().data(), p.coefficients().size(),
                                                    conjugate_tolerance, &factors, &count, &lead));
    base::CBuffer<datamunge_algebra_RealFactor> owned(factors);
    RealFactorization result;
    result.leading_coefficient = lead;
    result.factors.reserve(count);
    for (std::size_t k = 0; k < count; ++k)
        result.factors.push_back({Polynomial(std::vector<double>(factors[k].factor, factors[k].factor + factors[k].factor_size)),
                                  factors[k].multiplicity});
    return result;
}

} // namespace datamunge::algebra
