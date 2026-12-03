/** @file bspline.h
 *  @brief B-spline bases on knot vectors (Cox-de Boor recursion) and tensor-product B-splines:
 *         knot validation, open uniform knots, span search and local evaluation.
 *
 *  C++: datamunge/fda/bspline.hpp wraps this API (datamunge::fda::BSplineBasis, BSpline); the
 *  sparse/dense design matrices are assembled by the C++ wrappers from the local evaluations.
 *
 *  Reference: C. de Boor (1978), A Practical Guide to Splines, Springer; L. Piegl and W. Tiller
 *  (1997), The NURBS Book, 2nd ed., algorithms A2.1 and A2.2.
 */
#ifndef DATAMUNGE_FDA_BSPLINE_H
#define DATAMUNGE_FDA_BSPLINE_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief A borrowed, validated basis (see datamunge_fda_bspline_basis_check()). */
typedef struct datamunge_fda_BSplineBasisView {
  size_t degree;        /**< Polynomial degree p. */
  const double* knots;  /**< Nondecreasing knots. */
  size_t knot_count;    /**< Number of knots (basis_size + degree + 1). */
  size_t basis_size;    /**< Number of basis functions. */
} datamunge_fda_BSplineBasisView;

/** @brief Validates a knot vector and returns the basis size knot_count - degree - 1.
 *  @param degree Degree.
 *  @param knots Knots.
 *  @param knot_count Number of knots.
 *  @param[out] basis_size The basis size.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("BSplineBasis: knot vector must not be empty",
 *          "BSplineBasis: knot vector is too short for the degree", "BSplineBasis: knot vector must be
 *          nondecreasing", "BSplineBasis: basis size must be positive", "BSplineBasis: support interval
 *          must have positive width"). */
DATAMUNGE_C_API datamunge_status datamunge_fda_bspline_basis_check(size_t degree, const double* knots,
                                                                   size_t knot_count, size_t* basis_size);

/** @brief Open uniform (clamped) knots: degree + 1 copies of each end and equally spaced interior knots.
 *  @param degree Degree.
 *  @param basis_size Basis size (at least degree + 1).
 *  @param min_x Domain start.
 *  @param max_x Domain end (greater than @p min_x).
 *  @param[out] knots Library-allocated basis_size + degree + 1 knots (release with datamunge_free()).
 *  @param[out] knot_count Number of knots.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("BSplineBasis::open_uniform: basis size must be positive",
 *          "BSplineBasis::open_uniform: basis size must be at least degree + 1",
 *          "BSplineBasis::open_uniform: require min_x < max_x"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_fda_bspline_open_uniform_knots(size_t degree, size_t basis_size,
                                                                          double min_x, double max_x, double** knots,
                                                                          size_t* knot_count);

/** @brief Knot span index of @p x (the last span for x at or beyond the domain end).
 *  @param basis The basis.
 *  @param x Abscissa.
 *  @return The span index in [degree, basis_size - 1]. */
DATAMUNGE_C_API size_t datamunge_fda_bspline_basis_find_span(const datamunge_fda_BSplineBasisView* basis, double x);

/** @brief The nonzero basis functions at @p x (none outside the domain).
 *  @param basis The basis.
 *  @param x Abscissa.
 *  @param[out] indices Caller buffer of degree + 1 basis indices (ascending).
 *  @param[out] values Caller buffer of degree + 1 values.
 *  @param[out] count Number of nonzero values written.
 *  @return DATAMUNGE_OK; DATAMUNGE_NO_MEMORY (scratch for large degrees). */
DATAMUNGE_C_API datamunge_status datamunge_fda_bspline_basis_evaluate_point(const datamunge_fda_BSplineBasisView* basis,
                                                                            double x, size_t* indices, double* values,
                                                                            size_t* count);

/** @brief Row-major tensor-product strides (last dimension fastest) and total basis size.
 *  @param basis_sizes Basis size per dimension.
 *  @param dims Number of dimensions.
 *  @param[out] strides Caller buffer of @p dims strides.
 *  @param[out] total Product of the basis sizes.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("BSpline: at least one basis is required");
 *          DATAMUNGE_OVERFLOW ("BSpline: tensor-product basis is too large"). */
DATAMUNGE_C_API datamunge_status datamunge_fda_bspline_strides(const size_t* basis_sizes, size_t dims, size_t* strides,
                                                               size_t* total);

/** @brief Nonzero tensor-product basis functions at @p point (none when any coordinate is outside its
 *         domain), dimension 0 outermost.
 *  @param bases One basis per dimension.
 *  @param strides Strides from datamunge_fda_bspline_strides().
 *  @param dims Number of dimensions.
 *  @param point Coordinates.
 *  @param point_dim Number of coordinates (must equal @p dims).
 *  @param[out] indices Library-allocated indices (release with datamunge_free(); NULL when none).
 *  @param[out] values Library-allocated values (release with datamunge_free(); NULL when none).
 *  @param[out] count Number of entries.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("BSpline::evaluate_point: point dimension does not
 *          match basis dimension"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_fda_bspline_evaluate_point(const datamunge_fda_BSplineBasisView* bases,
                                                                      const size_t* strides, size_t dims,
                                                                      const double* point, size_t point_dim,
                                                                      size_t** indices, double** values, size_t* count);

DATAMUNGE_C_END

#endif /* DATAMUNGE_FDA_BSPLINE_H */
