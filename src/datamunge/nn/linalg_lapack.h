/** @file linalg_lapack.h
 *  @brief Private C entry points for the optional LAPACK and BLAS providers. */
#ifndef DATAMUNGE_NN_LINALG_LAPACK_H
#define DATAMUNGE_NN_LINALG_LAPACK_H

#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Backend values shared with the C++ tensor API. */
typedef enum datamunge_nn_LinalgBackend {
  DATAMUNGE_NN_LINALG_AUTO,
  DATAMUNGE_NN_LINALG_BUILTIN,
  DATAMUNGE_NN_LINALG_LAPACK
} datamunge_nn_LinalgBackend;

/** @brief Operations with size-dependent provider dispatch. */
typedef enum datamunge_nn_LapackOperation {
  DATAMUNGE_NN_LAPACK_SVD,
  DATAMUNGE_NN_LAPACK_SVD_VALUES,
  DATAMUNGE_NN_LAPACK_EIGH,
  DATAMUNGE_NN_LAPACK_EIGH_VALUES,
  DATAMUNGE_NN_LAPACK_QR,
  DATAMUNGE_NN_LAPACK_CHOLESKY,
  DATAMUNGE_NN_LAPACK_LU,
  DATAMUNGE_NN_LAPACK_TRSM,
  DATAMUNGE_NN_LAPACK_EIG,
} datamunge_nn_LapackOperation;

/** @brief Select the process-wide backend for subsequent tensor calls.
 *  @param backend A datamunge_nn_LinalgBackend value. */
DATAMUNGE_C_API void datamunge_nn_linalg_backend_set(int backend);

/** @brief Read the current backend setting.
 *  @return Current datamunge_nn_LinalgBackend value. */
DATAMUNGE_C_API int datamunge_nn_linalg_backend_get(void);

/** @brief Report whether the library was compiled with LAPACK.
 *  @return True when the decomposition provider is available. */
DATAMUNGE_C_API bool datamunge_nn_lapack_available(void);

/** @brief Choose the optional provider for a positive matrix dimension.
 *  @param op Operation being considered.
 *  @param size Matrix order or smaller dimension.
 *  @return True if the current settings and size select a provider. */
DATAMUNGE_C_API bool datamunge_nn_use_lapack(datamunge_nn_LapackOperation op, int64_t size);

#if defined(DATAMUNGE_HAVE_LAPACK)
/* All matrices are packed row-major. On success, done is false if the provider failed.
 * QR, SVD and eig callers can then use the built-in solver. Allocation failures
 * return a status instead. The caller checks positive dimensions before dispatch. */

/** @brief Compute singular values and optional singular-vector bases with GESDD/GESVD.
 *  @param a Input of m by n entries.
 *  @param s Output of min(m, n) singular values.
 *  @param u Left basis with m rows, or null along with v.
 *  @param v Right basis with n rows, or null along with u.
 *  @param m Positive row count.
 *  @param n Positive column count.
 *  @param full Whether to write complete bases.
 *  @param done Whether the provider produced a result.
 *  @return DATAMUNGE_OK or a workspace or extent error. */
DATAMUNGE_C_API datamunge_status datamunge_nn_lapack_svd(
    const double* a,
    double*       s,
    double*       u,
    double*       v,
    int64_t       m,
    int64_t       n,
    bool          full,
    bool*         done);

/** @brief Compute a symmetric eigensystem using the lower triangle of a.
 *  @param a Input of n by n entries.
 *  @param e Output of n ascending eigenvalues.
 *  @param v Optional n by n basis with eigenvectors as columns.
 *  @param n Positive matrix order.
 *  @param done Whether the provider produced a result.
 *  @return DATAMUNGE_OK or a workspace or extent error. */
DATAMUNGE_C_API datamunge_status
datamunge_nn_lapack_eigh(const double* a, double* e, double* v, int64_t n, bool* done);

/** @brief Compute the full or reduced QR factorization of a.
 *  @param a Input of m by n entries.
 *  @param q Orthogonal factor with m rows.
 *  @param r Upper triangular factor with n columns.
 *  @param m Positive row count.
 *  @param n Positive column count.
 *  @param full Whether Q has m columns instead of min(m, n).
 *  @param done Whether the provider produced a result.
 *  @return DATAMUNGE_OK or a workspace or extent error. */
DATAMUNGE_C_API datamunge_status datamunge_nn_lapack_qr(
    const double* a,
    double*       q,
    double*       r,
    int64_t       m,
    int64_t       n,
    bool          full,
    bool*         done);

/** @brief Write a lower Cholesky factor, or return false for a nonpositive pivot.
 *  @param a Input of n by n entries, using only the lower triangle.
 *  @param l Disjoint factor of n by n entries.
 *  @param n Positive matrix order.
 *  @return True if the matrix is positive definite and the result was written. */
DATAMUNGE_C_API bool datamunge_nn_lapack_cholesky(const double* a, double* l, int64_t n);

/** @brief Compute an unsorted real eigensystem in the provider's GEEV layout.
 *  @param a Input of n by n entries.
 *  @param wr Output of n real eigenvalue parts.
 *  @param wi Output of n imaginary eigenvalue parts.
 *  @param v Optional n by n matrix of GEEV-layout columns.
 *  @param n Positive matrix order.
 *  @param done Whether the provider produced a result.
 *  @return DATAMUNGE_OK or a workspace or extent error. */
DATAMUNGE_C_API datamunge_status
datamunge_nn_lapack_eig(const double* a, double* wr, double* wi, double* v, int64_t n, bool* done);

/** @brief LU factors of a row-major matrix interpreted as a column-major transpose. */
typedef struct datamunge_nn_LapackLu datamunge_nn_LapackLu;

/** @brief Factor a matrix once. Singular input succeeds and returns a null handle.
 *  @param a Input of n by n entries.
 *  @param n Positive matrix order.
 *  @param factors Owned output handle, released with datamunge_nn_lapack_lu_free().
 *  @return DATAMUNGE_OK or a workspace or extent error. */
DATAMUNGE_C_API datamunge_status
datamunge_nn_lapack_lu(const double* a, int64_t n, datamunge_nn_LapackLu** factors);

/** @brief Release factors obtained from datamunge_nn_lapack_lu(), or accept null.
 *  @param factors Handle to release, or null. */
DATAMUNGE_C_API void datamunge_nn_lapack_lu_free(datamunge_nn_LapackLu* factors);

/** @brief Solve for a packed right-hand side with n times k entries of caller scratch.
 *  @param factors Borrowed factors, sharable across workers with disjoint right-hand sides and
 * scratch.
 *  @param b Input right-hand sides with k columns.
 *  @param x Output solution with k columns.
 *  @param scratch Disjoint borrowed workspace.
 *  @param k Nonnegative right-hand side count.
 *  @param adjoint Whether to solve the transposed system.
 *  @return True if the provider produced the solution. */
DATAMUNGE_C_API bool datamunge_nn_lapack_lu_apply(
    const datamunge_nn_LapackLu* factors,
    const double*                b,
    double*                      x,
    double*                      scratch,
    int64_t                      k,
    bool                         adjoint);

/** @brief Solve a packed system, factoring a and allocating its scratch for this call.
 *  @param a Input of n by n entries.
 *  @param b Input right-hand sides with k columns.
 *  @param x Output solution with k columns.
 *  @param n Positive matrix order.
 *  @param k Nonnegative right-hand side count.
 *  @param adjoint Whether to solve the transposed system.
 *  @param done Whether the provider produced the solution.
 *  @return DATAMUNGE_OK or a workspace or extent error. */
DATAMUNGE_C_API datamunge_status datamunge_nn_lapack_solve(
    const double* a,
    const double* b,
    double*       x,
    int64_t       n,
    int64_t       k,
    bool          adjoint,
    bool*         done);

/** @brief Summarize the determinant; singular input yields zero, negative infinity, zero.
 *  @param a Input of n by n entries.
 *  @param n Positive matrix order.
 *  @param sign Output sign.
 *  @param logabs Output log absolute determinant.
 *  @param det Output determinant.
 *  @return DATAMUNGE_OK or a workspace or extent error. */
DATAMUNGE_C_API datamunge_status datamunge_nn_lapack_determinant(
    const double* a,
    int64_t       n,
    double*       sign,
    double*       logabs,
    double*       det);
#endif

#if defined(DATAMUNGE_HAVE_CBLAS) || (defined(DATAMUNGE_HAVE_LAPACK) && !defined(__APPLE__))
/** @brief Solve a packed triangular system using the configured BLAS provider.
 *  @param a Input triangle of n by n entries.
 *  @param b Input right-hand sides with k columns.
 *  @param x Disjoint output with k columns.
 *  @param n Positive matrix order.
 *  @param k Positive right-hand side count.
 *  @param lower Whether the input is lower triangular.
 *  @param adjoint Whether to solve the transposed system. */
DATAMUNGE_C_API void datamunge_nn_lapack_trsm(
    const double* a,
    const double* b,
    double*       x,
    int64_t       n,
    int64_t       k,
    bool          lower,
    bool          adjoint);
#endif

DATAMUNGE_C_END
#endif
