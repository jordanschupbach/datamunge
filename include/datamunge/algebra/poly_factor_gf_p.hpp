#pragma once

/// @file poly_factor_gf_p.hpp
/// @brief Factoring polynomials over the prime field GF(p): Berlekamp's algorithm for square-free
///        polynomials, square-free factorization, complete factorization with multiplicities,
///        and counts of irreducible polynomials.

#include <datamunge/algebra/poly_factor_gf_p.h>
#include <datamunge/base/bridge.hpp>

#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <utility>
#include <vector>

namespace datamunge::algebra {

namespace detail {

/// Polynomial over GF(p): ascending-degree coefficients, each reduced mod p.
using GfPoly = std::vector<long long>;

/// @brief Moves a library-allocated C polynomial into a GfPoly (releasing the C storage).
/// @param c The C polynomial, left empty.
/// @return Its coefficients.
template <class CPoly>
[[nodiscard]] GfPoly gf_take(CPoly& c) {
    GfPoly out(c.coeffs, c.coeffs + c.size);
    datamunge_algebra_GfPoly_free(&c);
    return out;
}

/// @brief Moves the polynomials of a library-allocated C list into a vector (releasing the list).
/// @param c The C list, left empty.
/// @return Its polynomials, in order.
template <class CList>
[[nodiscard]] std::vector<GfPoly> gf_take_list(CList& c) {
    std::vector<GfPoly> out;
    try {
        out.reserve(c.count);
        for (std::size_t i = 0; i < c.count; ++i) out.emplace_back(c.polys[i].coeffs, c.polys[i].coeffs + c.polys[i].size);
    } catch (...) {
        datamunge_algebra_GfPolyList_free(&c);
        throw;
    }
    datamunge_algebra_GfPolyList_free(&c);
    return out;
}

/// Least non-negative residue of a modulo p.
[[nodiscard]] inline long long gf_mod(long long a, long long p) {
    return datamunge_algebra_gf_mod(a, p);
}

/// Drops trailing zero coefficients, leaving at least the constant term.
[[nodiscard]] inline GfPoly gf_trim(GfPoly a) {
    datamunge_algebra_GfPoly out;
    base::check(datamunge_algebra_gf_trim(a.data(), a.size(), &out));
    return gf_take(out);
}

/// Degree of a trimmed polynomial (0 for constants, including zero).
[[nodiscard]] inline int gf_degree(const GfPoly& a) { return datamunge_algebra_gf_degree(a.size()); }

/// True when a trimmed polynomial is the zero polynomial.
[[nodiscard]] inline bool gf_is_zero(const GfPoly& a) { return datamunge_algebra_gf_is_zero(a.data(), a.size()) != 0; }

/// Inverse of a modulo p by the extended Euclidean algorithm; throws if none exists.
[[nodiscard]] inline long long gf_mod_inverse(long long a, long long p) {
    long long out;
    base::check(datamunge_algebra_gf_mod_inverse(a, p, &out));
    return out;
}

/// Quotient and remainder of a divided by divisor over GF(p); throws on a zero divisor.
[[nodiscard]] inline std::pair<GfPoly, GfPoly> gf_divmod(GfPoly a, const GfPoly& divisor, long long p) {
    datamunge_algebra_GfPoly q, r;
    base::check(datamunge_algebra_gf_divmod(a.data(), a.size(), divisor.data(), divisor.size(), p, &q, &r));
    GfPoly quotient;
    try {
        quotient = gf_take(q);
    } catch (...) {
        datamunge_algebra_GfPoly_free(&r);
        throw;
    }
    return {std::move(quotient), gf_take(r)};
}

/// Monic greatest common divisor of a and b over GF(p).
[[nodiscard]] inline GfPoly gf_gcd(GfPoly a, GfPoly b, long long p) {
    datamunge_algebra_GfPoly out;
    base::check(datamunge_algebra_gf_gcd(a.data(), a.size(), b.data(), b.size(), p, &out));
    return gf_take(out);
}

/// @brief Multiplies `poly` by x mod `modulus` (i.e. shift-then-reduce), used to build up
///        x^(i*p) mod f one multiplication-by-x at a time in berlekamp_factor().
[[nodiscard]] inline GfPoly gf_mul_x_mod(const GfPoly& poly, const GfPoly& modulus, long long p) {
    datamunge_algebra_GfPoly out;
    base::check(datamunge_algebra_gf_mul_x_mod(poly.data(), poly.size(), modulus.data(), modulus.size(), p, &out));
    return gf_take(out);
}

/// @brief Product of two polynomials over GF(p).
[[nodiscard]] inline GfPoly gf_mul(const GfPoly& a, const GfPoly& b, long long p) {
    datamunge_algebra_GfPoly out;
    base::check(datamunge_algebra_gf_mul(a.data(), a.size(), b.data(), b.size(), p, &out));
    return gf_take(out);
}

/// @brief Formal derivative over GF(p); it vanishes for p-th powers \f$g(x^p)\f$.
[[nodiscard]] inline GfPoly gf_derivative(const GfPoly& a, long long p) {
    datamunge_algebra_GfPoly out;
    base::check(datamunge_algebra_gf_derivative(a.data(), a.size(), p, &out));
    return gf_take(out);
}

/// @brief Square-free decomposition of a monic polynomial over GF(p) (Yun's algorithm, with the
///        p-th-root step needed in characteristic p): pairs (g, m) with f = prod g^m, every g
///        monic and square-free and the g pairwise coprime.
[[nodiscard]] inline std::vector<std::pair<GfPoly, int>> gf_square_free(const GfPoly& f, long long p) {
    datamunge_algebra_GfPolyList list;
    base::check(datamunge_algebra_gf_square_free(f.data(), f.size(), p, &list));
    std::vector<int> multiplicities(list.multiplicities, list.multiplicities + (list.multiplicities ? list.count : 0));
    std::vector<GfPoly> polys = gf_take_list(list);
    std::vector<std::pair<GfPoly, int>> out;
    out.reserve(polys.size());
    for (std::size_t i = 0; i < polys.size(); ++i) out.emplace_back(std::move(polys[i]), multiplicities[i]);
    return out;
}

/// @brief Basis of the Berlekamp subalgebra of a monic polynomial @p f of degree n >= 1: the
///        polynomials v of degree < n with \f$v^p\equiv v \pmod f\f$, as the null space of
///        \f$Q-I\f$, where row i of Q holds the coefficients of \f$x^{ip}\bmod f\f$. For square-free
///        f its dimension is the number of irreducible factors. The first vector is the constant 1.
[[nodiscard]] inline std::vector<GfPoly> berlekamp_null_space(const GfPoly& f, long long p) {
    datamunge_algebra_GfPolyList list;
    base::check(datamunge_algebra_berlekamp_null_space(f.data(), f.size(), p, &list));
    return gf_take_list(list);
}

} // namespace detail

/// @brief Factors `poly` (integer coefficients in ascending-degree order) over GF(p), for a
///        small prime p, via Berlekamp's algorithm: builds the Berlekamp matrix Q (row i is
///        x^(i*p) mod poly), finds a basis for the null space of Q - I over GF(p) by Gaussian
///        elimination, then splits `poly` using gcd(current_factor, basis_vector - c) for each
///        residue c in 0..p-1. Deterministic and exact for any prime p; less efficient than a
///        randomized Cantor-Zassenhaus equal-degree split for large p, but simpler and complete
///        on its own (matches this module's "simple, correct" scoping used elsewhere).
///
/// @param poly Must be monic and SQUARE-FREE mod p (repeated factors should first be removed,
///        e.g. by dividing out gcd(poly, poly') mod p) -- Berlekamp's null-space construction
///        assumes distinct irreducible factors.
/// @return The monic irreducible factors of poly mod p (ascending-degree coefficient vectors,
///         each entry in [0, p)), one per distinct irreducible factor.
/// @throws std::invalid_argument if p is not prime (surfaces as a failed modular inverse) or
///         poly is the zero/a constant polynomial.
[[nodiscard]] inline std::vector<std::vector<long long>> berlekamp_factor(std::vector<long long> poly, long long p) {
    datamunge_algebra_GfPolyList list;
    base::check(datamunge_algebra_berlekamp_factor(poly.data(), poly.size(), p, &list));
    return detail::gf_take_list(list);
}

/// @brief Binding-friendly wrapper around berlekamp_factor() using doubles (exact up to 2^53)
///        for both the input polynomial and the prime, matching this module's
///        std::size_t/fixed-width-integer-avoidance convention for SWIG-facing signatures
///        (`std::vector<long long>` has no proven binding template in this codebase, while
///        `std::vector<double>` already does). See berlekamp_factor() for the algorithm and
///        preconditions.
[[nodiscard]] inline std::vector<std::vector<double>> berlekamp_factor_mod(const std::vector<double>& poly, double prime) {
    std::vector<long long> int_poly;
    int_poly.reserve(poly.size());
    for (double c : poly) int_poly.push_back(static_cast<long long>(std::llround(c)));

    const auto factors = berlekamp_factor(int_poly, static_cast<long long>(std::llround(prime)));

    std::vector<std::vector<double>> result;
    result.reserve(factors.size());
    for (const auto& factor : factors) {
        std::vector<double> factor_d;
        factor_d.reserve(factor.size());
        for (long long c : factor) factor_d.push_back(static_cast<double>(c));
        result.push_back(std::move(factor_d));
    }
    return result;
}

/// Complete factorization over GF(p) from factor_gf_p().
struct GfFactorization {
    long long                           leading = 0;     ///< Leading coefficient, in [1, p).
    std::vector<std::vector<long long>> factors;         ///< Distinct monic irreducible factors, by degree then coefficients.
    std::vector<int>                    multiplicities;  ///< Multiplicity of each factor.
};

/// @brief Number of irreducible factors of a monic square-free polynomial over GF(p), by
///        Berlekamp's theorem: the dimension of the null space of \f$(Q-I)^{\mathsf T}\f$, that is
///        \f$n-\operatorname{rank}(Q-I)\f$. A square-free polynomial is irreducible exactly when it is 1.
/// @param poly ascending coefficients (made monic and reduced mod p first).
/// @param p a prime.
/// @return the number of distinct irreducible factors (for square-free input).
/// @throws std::invalid_argument if poly is constant.
[[nodiscard]] inline int berlekamp_factor_count(std::vector<long long> poly, long long p) {
    int out;
    base::check(datamunge_algebra_berlekamp_factor_count(poly.data(), poly.size(), p, &out));
    return out;
}

/// @brief Complete factorization of a polynomial over GF(p): leading coefficient times monic
///        irreducible factors with multiplicities. The square-free decomposition separates
///        repeated factors (taking p-th roots where the derivative vanishes), and Berlekamp's
///        algorithm splits each square-free part.
/// @param poly ascending coefficients; reduced mod p first.
/// @param p a prime.
/// @return the leading coefficient, the factors and their multiplicities.
/// @throws std::invalid_argument for the zero polynomial.
[[nodiscard]] inline GfFactorization factor_gf_p(std::vector<long long> poly, long long p) {
    datamunge_algebra_GfFactorization c;
    base::check(datamunge_algebra_factor_gf_p(poly.data(), poly.size(), p, &c));
    GfFactorization out;
    out.leading = c.leading;
    try {
        out.multiplicities.assign(c.factors.multiplicities, c.factors.multiplicities + (c.factors.multiplicities ? c.factors.count : 0));
    } catch (...) {
        datamunge_algebra_GfFactorization_free(&c);
        throw;
    }
    out.factors = detail::gf_take_list(c.factors);
    return out;
}

/// @brief Number of monic irreducible polynomials of degree @p d over GF(p), by Gauss's formula
///        \f$I_d=\frac1d\sum_{e\mid d}\mu(d/e)\,p^{e}\f$, as a double (exact while below 2^53).
/// @param p a prime.
/// @param d degree, at least 1.
/// @return \f$I_d\f$.
[[nodiscard]] inline double count_monic_irreducibles(long long p, int d) {
    double out;
    base::check(datamunge_algebra_count_monic_irreducibles(p, d, &out));
    return out;
}

/// @brief Expected number of distinct monic irreducible factors of a uniformly random monic
///        polynomial of degree @p n over GF(p): each irreducible g of degree d <= n divides it with
///        probability \f$p^{-d}\f$, so the expectation is \f$\sum_{d=1}^{n}I_d\,p^{-d}\approx H_n\f$.
/// @param p a prime.
/// @param n degree, at least 1.
/// @return the expected count.
[[nodiscard]] inline double expected_distinct_irreducible_factors(long long p, int n) {
    return datamunge_algebra_expected_distinct_irreducible_factors(p, n);
}

} // namespace datamunge::algebra
