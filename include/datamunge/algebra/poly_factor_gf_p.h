/** @file poly_factor_gf_p.h
 *  @brief Factoring polynomials over the prime field GF(p): Berlekamp's algorithm for square-free
 *         polynomials, square-free factorization, complete factorization with multiplicities,
 *         and counts of irreducible polynomials.
 *
 *  A polynomial is an array of @c long @c long coefficients in ascending-degree order. Results
 *  are library-allocated and "trimmed": trailing zero coefficients are dropped, but at least the
 *  constant term is kept, so the zero polynomial is {0}. Coefficient arithmetic uses 64-bit
 *  products, so p should stay below about 3e9 to avoid overflow. Every function that reduces
 *  modulo p rejects p == 0 with DATAMUNGE_INVALID_ARGUMENT ("p must be nonzero").
 *
 *  C++: datamunge/algebra/poly_factor_gf_p.hpp wraps this API (datamunge::algebra::berlekamp_factor,
 *  factor_gf_p, ..., and the datamunge::algebra::detail::gf_* helpers).
 */
#ifndef DATAMUNGE_ALGEBRA_POLY_FACTOR_GF_P_H
#define DATAMUNGE_ALGEBRA_POLY_FACTOR_GF_P_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief A library-allocated polynomial over GF(p): ascending-degree coefficients. */
typedef struct datamunge_algebra_GfPoly {
  long long* coeffs; /**< Coefficients (released with datamunge_algebra_GfPoly_free()). */
  size_t size;       /**< Number of coefficients (at least 1 for results). */
} datamunge_algebra_GfPoly;

/** @brief A library-allocated list of polynomials, with an optional multiplicity per entry. */
typedef struct datamunge_algebra_GfPolyList {
  datamunge_algebra_GfPoly* polys; /**< The polynomials. */
  int* multiplicities;             /**< One multiplicity per polynomial, or NULL when not applicable. */
  size_t count;                    /**< Number of polynomials. */
} datamunge_algebra_GfPolyList;

/** @brief Complete factorization over GF(p) from datamunge_algebra_factor_gf_p(). */
typedef struct datamunge_algebra_GfFactorization {
  long long leading;                   /**< Leading coefficient, in [1, p). */
  datamunge_algebra_GfPolyList factors; /**< Distinct monic irreducible factors (by degree then
                                             coefficients) and their multiplicities. */
} datamunge_algebra_GfFactorization;

/** @brief Releases the coefficients of @p poly and resets it to empty (accepts NULL). */
DATAMUNGE_C_API void datamunge_algebra_GfPoly_free(datamunge_algebra_GfPoly* poly);

/** @brief Releases every polynomial and the multiplicities of @p list and resets it to empty
 *         (accepts NULL). */
DATAMUNGE_C_API void datamunge_algebra_GfPolyList_free(datamunge_algebra_GfPolyList* list);

/** @brief Releases the factors of @p factorization and resets it (accepts NULL). */
DATAMUNGE_C_API void datamunge_algebra_GfFactorization_free(datamunge_algebra_GfFactorization* factorization);

/** @brief Least non-negative residue of @p a modulo a positive @p p (p must be nonzero). */
DATAMUNGE_C_INLINE long long datamunge_algebra_gf_mod(long long a, long long p) {
  const long long r = a % p;
  return r < 0 ? r + p : r;
}

/** @brief Degree of a trimmed polynomial of @p size coefficients: size - 1 (0 for constants). */
DATAMUNGE_C_INLINE int datamunge_algebra_gf_degree(size_t size) { return (int)size - 1; }

/** @brief True when a trimmed polynomial is the zero polynomial (exactly one zero coefficient). */
DATAMUNGE_C_INLINE int datamunge_algebra_gf_is_zero(const long long* a, size_t size) {
  return size == 1 && a[0] == 0;
}

/** @brief Copies @p a without its trailing zero coefficients, keeping at least the constant term
 *         ({0} for an empty input).
 *  @param out Receives the trimmed copy, released with datamunge_algebra_GfPoly_free().
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algebra_gf_trim(const long long* a, size_t size,
                                                           datamunge_algebra_GfPoly* out);

/** @brief Inverse of @p a modulo @p p by the extended Euclidean algorithm, in [0, p).
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("no inverse mod p (p is not prime, or the
 *          value is a multiple of p)", "p must be nonzero"). */
DATAMUNGE_C_API datamunge_status datamunge_algebra_gf_mod_inverse(long long a, long long p, long long* out);

/** @brief Quotient and remainder of @p a divided by @p divisor over GF(p), both trimmed.
 *  @param quotient Receives the quotient ({0} when deg a < deg divisor).
 *  @param remainder Receives the remainder.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("division by the zero polynomial", the
 *          gf_mod_inverse message, "p must be nonzero") or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algebra_gf_divmod(const long long* a, size_t a_size,
                                                             const long long* divisor, size_t divisor_size,
                                                             long long p, datamunge_algebra_GfPoly* quotient,
                                                             datamunge_algebra_GfPoly* remainder);

/** @brief Monic greatest common divisor of @p a and @p b over GF(p) ({0} when both are zero).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT (gf_mod_inverse message, "p must be nonzero")
 *          or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algebra_gf_gcd(const long long* a, size_t a_size, const long long* b,
                                                          size_t b_size, long long p, datamunge_algebra_GfPoly* out);

/** @brief @p poly times x, reduced modulo @p modulus over GF(p).
 *  @return As datamunge_algebra_gf_divmod(). */
DATAMUNGE_C_API datamunge_status datamunge_algebra_gf_mul_x_mod(const long long* poly, size_t poly_size,
                                                                const long long* modulus, size_t modulus_size,
                                                                long long p, datamunge_algebra_GfPoly* out);

/** @brief Product of two polynomials over GF(p) (inputs are taken as trimmed; result trimmed).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("p must be nonzero") or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algebra_gf_mul(const long long* a, size_t a_size, const long long* b,
                                                          size_t b_size, long long p, datamunge_algebra_GfPoly* out);

/** @brief Formal derivative over GF(p); it vanishes for p-th powers g(x^p).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("p must be nonzero") or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algebra_gf_derivative(const long long* a, size_t size, long long p,
                                                                 datamunge_algebra_GfPoly* out);

/** @brief Square-free decomposition of a monic polynomial over GF(p) (Yun's algorithm with the
 *         p-th-root step): pairs (g, m) with f = prod g^m, every g monic and square-free and the g
 *         pairwise coprime. Empty for constant @p f.
 *  @param out Receives the factors with their multiplicities (multiplicities is non-NULL when
 *         count > 0), released with datamunge_algebra_GfPolyList_free().
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT (gf_mod_inverse message, "p must be nonzero")
 *          or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algebra_gf_square_free(const long long* f, size_t size, long long p,
                                                                  datamunge_algebra_GfPolyList* out);

/** @brief Basis of the Berlekamp subalgebra of a monic polynomial @p f of degree n >= 1: the
 *         polynomials v of degree < n with v^p = v (mod f), the null space of (Q - I)^T where row i
 *         of Q holds x^(ip) mod f. For square-free f its dimension is the number of irreducible
 *         factors; the first vector is the constant 1.
 *  @param out Receives the basis (multiplicities NULL), released with datamunge_algebra_GfPolyList_free().
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT (gf_mod_inverse message, "p must be nonzero")
 *          or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algebra_berlekamp_null_space(const long long* f, size_t size, long long p,
                                                                        datamunge_algebra_GfPolyList* out);

/** @brief Factors a monic square-free polynomial over GF(p) by Berlekamp's algorithm.
 *
 *  The input is reduced mod p, trimmed and made monic first.
 *  @param out Receives the monic irreducible factors (multiplicities NULL), released with
 *         datamunge_algebra_GfPolyList_free().
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("poly must have degree >= 1", the
 *          gf_mod_inverse message when p is not prime, "p must be nonzero") or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algebra_berlekamp_factor(const long long* poly, size_t size, long long p,
                                                                    datamunge_algebra_GfPolyList* out);

/** @brief Number of irreducible factors of a square-free polynomial over GF(p) (Berlekamp's
 *         theorem: n - rank(Q - I)), after reducing mod p and making it monic.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("berlekamp_factor_count: degree must be >= 1",
 *          gf_mod_inverse message, "p must be nonzero") or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algebra_berlekamp_factor_count(const long long* poly, size_t size,
                                                                          long long p, int* out);

/** @brief Complete factorization over GF(p): leading coefficient times monic irreducible factors
 *         with multiplicities (square-free decomposition, then Berlekamp on each part).
 *  @param out Receives the factorization, released with datamunge_algebra_GfFactorization_free().
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("factor_gf_p: zero polynomial",
 *          gf_mod_inverse message, "p must be nonzero") or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algebra_factor_gf_p(const long long* poly, size_t size, long long p,
                                                               datamunge_algebra_GfFactorization* out);

/** @brief Number of monic irreducible polynomials of degree @p d over GF(p) by Gauss's formula,
 *         as a double (exact while below 2^53).
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("count_monic_irreducibles: degree must be >= 1"). */
DATAMUNGE_C_API datamunge_status datamunge_algebra_count_monic_irreducibles(long long p, int d, double* out);

/** @brief Expected number of distinct monic irreducible factors of a uniformly random monic
 *         polynomial of degree @p n over GF(p): sum over d = 1..n of I_d p^-d (0 for n < 1). */
DATAMUNGE_C_API double datamunge_algebra_expected_distinct_irreducible_factors(long long p, int n);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGEBRA_POLY_FACTOR_GF_P_H */
