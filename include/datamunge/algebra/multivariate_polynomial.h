/** @file multivariate_polynomial.h
 *  @brief Sparse real multivariate polynomials in a fixed number of variables, stored as terms
 *         sorted by exponent vector (lexicographic ascending), with arithmetic, evaluation,
 *         leading terms and text output.
 *
 *  Terms are combined in input order per exponent vector: a term is created by its first nonzero
 *  contribution, accumulated by later ones and dropped as soon as its coefficient becomes zero.
 *
 *  C++: datamunge/algebra/multivariate_polynomial.hpp (MultivariatePolynomial) wraps this API.
 */
#ifndef DATAMUNGE_ALGEBRA_MULTIVARIATE_POLYNOMIAL_H
#define DATAMUNGE_ALGEBRA_MULTIVARIATE_POLYNOMIAL_H

#include <datamunge/algebra/monomial_order.h>
#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief A polynomial. Library-produced values are released with
 *         datamunge_algebra_MultivariatePolynomial_free(). */
typedef struct datamunge_algebra_MultivariatePolynomial {
  int num_variables;    /**< Exponent-vector length. */
  size_t num_terms;     /**< Number of nonzero terms. */
  int* exponents;       /**< num_terms rows of num_variables exponents, strictly increasing lexicographically. */
  double* coefficients; /**< Nonzero coefficient per term. */
} datamunge_algebra_MultivariatePolynomial;

/** @brief Releases @p p's arrays and zeroes it (NULL is allowed).
 *  @param p The polynomial. */
DATAMUNGE_C_API void datamunge_algebra_MultivariatePolynomial_free(datamunge_algebra_MultivariatePolynomial* p);

/** @brief Builds a polynomial by summing terms in order.
 *  @param num_variables Nonnegative variable count.
 *  @param exponents count rows of num_variables exponents; may be NULL when count is 0.
 *  @param coefficients count coefficients.
 *  @param count Number of terms.
 *  @param out Receives the polynomial.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT "num_variables must be nonnegative"; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algebra_multivariate_polynomial_from_terms(
    int num_variables, const int* exponents, const double* coefficients, size_t count,
    datamunge_algebra_MultivariatePolynomial* out);

/** @brief Sum over terms (in stored order) of coefficient * prod pow(point[v], e[v]).
 *  @param p The polynomial.
 *  @param point Coordinates.
 *  @param point_size Number of coordinates (must equal num_variables).
 *  @param out Receives the value.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT "point must have num_variables entries". */
DATAMUNGE_C_API datamunge_status datamunge_algebra_multivariate_polynomial_evaluate(
    const datamunge_algebra_MultivariatePolynomial* p, const double* point, size_t point_size, double* out);

/** @brief a + b (b's terms added to a's in order).
 *  @param a Left operand.
 *  @param b Right operand.
 *  @param out Receives the sum.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT for different variable counts; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algebra_multivariate_polynomial_add(
    const datamunge_algebra_MultivariatePolynomial* a, const datamunge_algebra_MultivariatePolynomial* b,
    datamunge_algebra_MultivariatePolynomial* out);

/** @brief a - b.
 *  @param a Left operand.
 *  @param b Right operand.
 *  @param out Receives the difference.
 *  @return As datamunge_algebra_multivariate_polynomial_add(). */
DATAMUNGE_C_API datamunge_status datamunge_algebra_multivariate_polynomial_subtract(
    const datamunge_algebra_MultivariatePolynomial* a, const datamunge_algebra_MultivariatePolynomial* b,
    datamunge_algebra_MultivariatePolynomial* out);

/** @brief a * b (products accumulated for a's terms, then b's, in stored order).
 *  @param a Left operand.
 *  @param b Right operand.
 *  @param out Receives the product.
 *  @return As datamunge_algebra_multivariate_polynomial_add(). */
DATAMUNGE_C_API datamunge_status datamunge_algebra_multivariate_polynomial_multiply(
    const datamunge_algebra_MultivariatePolynomial* a, const datamunge_algebra_MultivariatePolynomial* b,
    datamunge_algebra_MultivariatePolynomial* out);

/** @brief factor * p (terms whose product is zero are dropped).
 *  @param p The polynomial.
 *  @param factor Scale.
 *  @param out Receives the result.
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algebra_multivariate_polynomial_scale(
    const datamunge_algebra_MultivariatePolynomial* p, double factor, datamunge_algebra_MultivariatePolynomial* out);

/** @brief Index of the leading term under @p order (the first maximal term in stored order).
 *  @param p The polynomial.
 *  @param order Monomial order.
 *  @param index Receives the term index.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT "the zero polynomial has no leading term". */
DATAMUNGE_C_API datamunge_status datamunge_algebra_multivariate_polynomial_leading_term(
    const datamunge_algebra_MultivariatePolynomial* p, datamunge_algebra_MonomialOrder order, size_t* index);

/** @brief Text such as "2x0^2 - x1 + 3", terms in descending grevlex order, magnitudes with "%g"
 *         ("0" for the zero polynomial).
 *  @param p The polynomial.
 *  @param out Receives a library-allocated NUL-terminated string; release with datamunge_free().
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algebra_multivariate_polynomial_to_string(
    const datamunge_algebra_MultivariatePolynomial* p, char** out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGEBRA_MULTIVARIATE_POLYNOMIAL_H */
