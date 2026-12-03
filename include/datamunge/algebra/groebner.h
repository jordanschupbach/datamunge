/** @file groebner.h
 *  @brief Buchberger's algorithm over sparse real multivariate polynomials: S-polynomials,
 *         multivariate division remainders and (non-reduced) Groebner bases.
 *
 *  C++: datamunge/algebra/groebner.hpp (groebner_basis, multivariate_reduce,
 *  detail::s_polynomial, detail::reduce) wraps this API.
 *
 *  Reference: B. Buchberger (1965), An algorithm for finding the basis elements of the residue
 *  class ring of a zero dimensional polynomial ideal (PhD thesis, Innsbruck).
 */
#ifndef DATAMUNGE_ALGEBRA_GROEBNER_H
#define DATAMUNGE_ALGEBRA_GROEBNER_H

#include <datamunge/algebra/monomial_order.h>
#include <datamunge/algebra/multivariate_polynomial.h>
#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief S-polynomial (lcm/LT(f)) f - (lcm/LT(g)) g with monic leading-term scaling.
 *  @param f First nonzero polynomial.  @param g Second nonzero polynomial.
 *  @param order Monomial order.
 *  @param out Receives the result; release with datamunge_algebra_MultivariatePolynomial_free().
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("the zero polynomial has no leading term",
 *          "polynomials must have the same number of variables"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algebra_groebner_s_polynomial(
    const datamunge_algebra_MultivariatePolynomial* f, const datamunge_algebra_MultivariatePolynomial* g,
    datamunge_algebra_MonomialOrder order, datamunge_algebra_MultivariatePolynomial* out);

/** @brief Remainder of multivariate division of @p p by @p basis (first divisible element wins;
 *         zero basis elements are skipped).
 *  @param p Dividend.  @param basis Divisors.  @param count Their number.  @param order Monomial order.
 *  @param out Receives the remainder; release with datamunge_algebra_MultivariatePolynomial_free().
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("polynomials must have the same number of
 *          variables" for a nonzero divisor of another arity); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algebra_multivariate_reduce(
    const datamunge_algebra_MultivariatePolynomial* p, const datamunge_algebra_MultivariatePolynomial* basis,
    size_t count, datamunge_algebra_MonomialOrder order, datamunge_algebra_MultivariatePolynomial* out);

/** @brief Groebner basis by Buchberger's algorithm (pairs processed last-in first-out; the
 *         nonzero generators come first, then each nonzero reduced S-polynomial).
 *  @param generators Generators.  @param count Their number.  @param order Monomial order.
 *  @param out Receives a library-allocated array of polynomials; release with
 *         datamunge_algebra_groebner_basis_free().
 *  @param out_count Receives its length.
 *  @return As datamunge_algebra_groebner_s_polynomial(). */
DATAMUNGE_C_API datamunge_status datamunge_algebra_groebner_basis(
    const datamunge_algebra_MultivariatePolynomial* generators, size_t count, datamunge_algebra_MonomialOrder order,
    datamunge_algebra_MultivariatePolynomial** out, size_t* out_count);

/** @brief Releases a basis from datamunge_algebra_groebner_basis() (NULL is allowed).
 *  @param basis The array.  @param count Its length. */
DATAMUNGE_C_API void datamunge_algebra_groebner_basis_free(datamunge_algebra_MultivariatePolynomial* basis,
                                                          size_t count);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGEBRA_GROEBNER_H */
