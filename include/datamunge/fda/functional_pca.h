/** @file functional_pca.h
 *  @brief Functional principal components of curves on a common grid (trapezoidal quadrature, weighted SVD).
 *
 *  C++: datamunge/fda/functional_pca.hpp (FunctionalPCAFit, functional_pca) wraps this API.
 */
#ifndef DATAMUNGE_FDA_FUNCTIONAL_PCA_H
#define DATAMUNGE_FDA_FUNCTIONAL_PCA_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/view.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief A library-allocated fit (C++ FunctionalPCAFit), released by datamunge_fda_FunctionalPCAFit_clear(). */
typedef struct datamunge_fda_FunctionalPCAFit {
  size_t grid_size;           /**< Grid points m. */
  size_t curve_count;         /**< Curves n. */
  size_t components;          /**< Components c. */
  double* mean;               /**< m pointwise means. */
  double* weights;            /**< m trapezoidal weights. */
  double* eigenfunctions;     /**< m x c row-major, orthonormal under the weights. */
  double* scores;             /**< n x c row-major scores. */
  double* eigenvalues;        /**< c integrated variances, descending. */
  double* explained_fraction; /**< c fractions of the total variance. */
  size_t rank;                /**< Positive-variance directions. */
} datamunge_fda_FunctionalPCAFit;

/** @brief Releases the fit and zeroes it (accepts NULL). */
DATAMUNGE_C_API void datamunge_fda_FunctionalPCAFit_clear(datamunge_fda_FunctionalPCAFit* fit);

/** @brief Fits @p components functional principal components to the n x m @p curves on @p grid.
 *  @param out Receives the fit (left empty on failure).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("functional PCA: invalid grid, curve dimensions or component
 *          count", "functional PCA: curves must be finite", a grid error), DATAMUNGE_LENGTH_ERROR,
 *          DATAMUNGE_DOMAIN_ERROR ("functional PCA: centered curves have zero variance", "functional PCA: too few
 *          positive-variance directions"), DATAMUNGE_RUNTIME_ERROR ("functional PCA: weighted SVD did not
 *          converge"), DATAMUNGE_OVERFLOW (reporting range) or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_fda_functional_pca(const double* grid, size_t grid_size,
                                                              datamunge_cmat_f64 curves, size_t components,
                                                              datamunge_fda_FunctionalPCAFit* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_FDA_FUNCTIONAL_PCA_H */
