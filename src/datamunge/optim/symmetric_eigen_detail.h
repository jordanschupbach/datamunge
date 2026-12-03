/** @file symmetric_eigen_detail.h
 *  @brief Private: largest-off-diagonal Jacobi eigensolver for small symmetric matrices, shared by
 *         the covariance (CMA-ES) and exponential (natural evolution) updates.
 *
 *  C++: symmetric_eigen_detail.hpp (datamunge::optim::detail::symmetric_eigensystem) wraps this
 *  API. Not installed; include with a path relative to src/datamunge/optim/.
 */
#ifndef DATAMUNGE_OPTIM_SYMMETRIC_EIGEN_DETAIL_H
#define DATAMUNGE_OPTIM_SYMMETRIC_EIGEN_DETAIL_H

#include <datamunge/base/export.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Eigenpairs of a real symmetric matrix by classical Jacobi rotations.
 *
 *  Uses at most 20 n^2 + 1 rotations and stops when every off-diagonal magnitude is at most
 *  1e-14. Results are unsorted.
 *  @param matrix Row-major n x n symmetric matrix; overwritten (it ends nearly diagonal).
 *  @param n Dimension.
 *  @param floor Smallest returned eigenvalue (values below are raised to it).
 *  @param values Receives n eigenvalues (caller buffer).
 *  @param vectors Receives the row-major n x n matrix whose columns are the eigenvectors (caller
 *         buffer). */
void datamunge_optim_detail_symmetric_eigensystem(double* matrix, size_t n, double floor, double* values,
                                                  double* vectors);

DATAMUNGE_C_END

#endif /* DATAMUNGE_OPTIM_SYMMETRIC_EIGEN_DETAIL_H */
