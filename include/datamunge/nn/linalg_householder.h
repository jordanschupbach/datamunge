/** @file linalg_householder.h
 *  @brief Blocked QR, bidiagonal reduction, and shared Householder kernels for real matrices. */
#ifndef DATAMUNGE_NN_LINALG_HOUSEHOLDER_H
#define DATAMUNGE_NN_LINALG_HOUSEHOLDER_H

#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Optional execution kernels for blocked Householder QR.
 *
 * A null table or null field selects the portable serial implementation. Callbacks finish
 * all work before returning, borrow their inputs only for the call, and report any errors
 * via status. All strides are in doubles. */
typedef struct datamunge_nn_HouseholderOpsF64 {
  /** @brief Dot product of two strided vectors. */
  datamunge_status (*dot)(
      int64_t n, const double* x, int64_t incx, const double* y, int64_t incy, double* out);
  /** @brief Multiply a strided vector in place. */
  datamunge_status (*scale)(int64_t n, double alpha, double* x, int64_t stride);
  /** @brief Add a scaled vector to a disjoint vector. Both strides are one in every call. */
  void (*axpy)(
      int64_t n, double alpha, const double* x, int64_t incx, double* y, int64_t incy);
  /** @brief Column-major GEMM, including transpose flags and a zero beta that ignores C. */
  datamunge_status (*gemm)(
      bool trans_a, bool trans_b, int64_t m, int64_t n, int64_t k, double alpha,
      const double* a, int64_t lda, const double* b, int64_t ldb, double beta,
      double* c, int64_t ldc);
  /** @brief Column-major matrix-vector product with optional transpose and strided vectors. */
  datamunge_status (*gemv)(
      bool transpose, int64_t rows, int64_t cols, double alpha, const double* a, int64_t lda,
      const double* x, int64_t incx, double beta, double* y, int64_t incy);
  /** @brief Transpose a rectangular row-major block into disjoint storage. */
  datamunge_status (*transpose)(
      const double* src, int64_t lds, double* dst, int64_t ldd, int64_t rows, int64_t cols);
} datamunge_nn_HouseholderOpsF64;

/** @brief Transpose a rectangular matrix in cache-sized tiles.
 *  @param src Borrowed row-major rectangle.
 *  @param lds Source row stride, at least cols for a nonempty input.
 *  @param dst Disjoint output rectangle, written as dst[j * ldd + i] = src[i * lds + j].
 *  @param ldd Output row stride, at least rows for a nonempty input.
 *  @param rows Source row count, including zero.
 *  @param cols Source column count, including zero.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or DATAMUNGE_LENGTH_ERROR.
 *  @par Example
 *  @code{.c}
 *  double a[] = {1, 2, 3, 4, 5, 6}, t[6];
 *  datamunge_nn_transpose_into_f64(a, 3, t, 2, 2, 3);
 *  // t = {1, 4, 2, 5, 3, 6}
 *  @endcode */
DATAMUNGE_C_API datamunge_status datamunge_nn_transpose_into_f64(
    const double* src, int64_t lds, double* dst, int64_t ldd, int64_t rows, int64_t cols);

/** @brief Euclidean norm using a scaled sum when the ordinary dot product is out of range.
 *  @param n Vector length, including zero.
 *  @param x Borrowed vector.
 *  @param stride Positive stride in doubles for a nonempty input.
 *  @param out Receives the norm, zero for an empty input.
 *  @param ops Borrowed optional execution kernels for the dot product.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR or a callback error.
 *  @par Example
 *  @code{.c}
 *  double x[] = {3, 4}, norm;
 *  datamunge_nn_householder_norm_f64(2, x, 1, &norm, NULL);
 *  // norm = 5
 *  @endcode */
DATAMUNGE_C_API datamunge_status datamunge_nn_householder_norm_f64(
    int64_t n, const double* x, int64_t stride, double* out,
    const datamunge_nn_HouseholderOpsF64* ops);

/** @brief Form a Householder reflector in place using the LAPACK sign convention.
 *  @param n Total vector length, including the leading scalar.
 *  @param alpha Borrowed leading scalar, replaced with the reflected leading entry.
 *  @param tail Borrowed trailing vector, replaced with the stored reflector below its implicit one.
 *  @param stride Positive tail stride for n > 1, in doubles.
 *  @param tau Receives the reflector coefficient, or zero when n <= 1 or the tail vanishes.
 *  @param ops Borrowed optional execution kernels.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR or a callback error.
 *  @par Example
 *  @code{.c}
 *  double alpha = 3, tail = 4, tau;
 *  datamunge_nn_householder_reflector_f64(2, &alpha, &tail, 1, &tau, NULL);
 *  // alpha = -5, tail = 0.5, tau = 1.6
 *  @endcode
 *  @see datamunge_nn_qr_factor_householder_f64() */
DATAMUNGE_C_API datamunge_status datamunge_nn_householder_reflector_f64(
    int64_t n, double* alpha, double* tail, int64_t stride, double* tau,
    const datamunge_nn_HouseholderOpsF64* ops);

/** @brief Factor a column-major matrix in place by blocked Householder QR.
 *  @param a Borrowed matrix. On success the upper trapezoid contains R and the strict lower
 *  part contains the reflector tails.
 *  @param lda Column stride, at least rows for a nonempty input.
 *  @param rows Row count.
 *  @param cols Column count.
 *  @param tau Receives min(rows, cols) coefficients.
 *  @param ops Borrowed optional execution kernels.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR,
 *  DATAMUNGE_NO_MEMORY or a callback error.
 *  @par Example
 *  @code{.c}
 *  double a[] = {3, 4}, tau;
 *  datamunge_nn_qr_factor_householder_f64(a, 2, 2, 1, &tau, NULL);
 *  // a = {-5, 0.5}, tau = 1.6
 *  @endcode
 *  @see datamunge_nn_apply_householder_f64() */
DATAMUNGE_C_API datamunge_status datamunge_nn_qr_factor_householder_f64(
    double* a, int64_t lda, int64_t rows, int64_t cols, double* tau,
    const datamunge_nn_HouseholderOpsF64* ops);

/** @brief Apply stored Householder reflectors to a column-major matrix from the left.
 *
 * The reflector at index j has j leading zeros, a one at j, and a tail read from
 * vectors[i * row_stride + j * col_stride] for i > j. The two strides can represent
 * row-major, column-major, or padded storage. For a non-transposed product with identity set,
 * a block skips earlier destination columns that still contain their unit vectors.
 *  @param transpose Whether to reverse reflector order.
 *  @param rows Row count of the destination and length of each reflector.
 *  @param cols Column count of the destination.
 *  @param count Number of reflectors, at most rows.
 *  @param vectors Borrowed matrix of reflector tails, disjoint from the destination.
 *  @param row_stride Positive row stride of the reflector matrix, in doubles.
 *  @param col_stride Positive column stride of the reflector matrix, in doubles.
 *  @param tau Borrowed array of count coefficients.
 *  @param c Borrowed column-major destination, updated in place.
 *  @param ldc Column stride of the destination, at least rows.
 *  @param identity Whether the destination starts as the leading columns of the identity.
 *  @param ops Borrowed optional execution kernels.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR,
 *  DATAMUNGE_NO_MEMORY or a callback error.
 *  @par Example
 *  @code{.c}
 *  double a[] = {-5, 0.5}, tau = 1.6, x[] = {3, 4};
 *  datamunge_nn_apply_householder_f64(false, 2, 1, 1, a, 1, 2, &tau, x, 2, false, NULL);
 *  // x = {-5, 0}
 *  @endcode
 *  @see datamunge_nn_qr_factor_householder_f64() */
DATAMUNGE_C_API datamunge_status datamunge_nn_apply_householder_f64(
    bool transpose, int64_t rows, int64_t cols, int64_t count, const double* vectors,
    int64_t row_stride, int64_t col_stride, const double* tau, double* c, int64_t ldc,
    bool identity, const datamunge_nn_HouseholderOpsF64* ops);

/** @brief Compute blocked Householder QR of a packed real matrix.
 *  @param a Borrowed row-major rows-by-cols matrix.
 *  @param q Disjoint row-major output with rows rows and full ? rows : min(rows, cols) columns.
 *  @param r Disjoint row-major output with full ? rows : min(rows, cols) rows and cols columns.
 *  @param rows Row count, including zero.
 *  @param cols Column count, including zero.
 *  @param full Whether to form full-size Q and R.
 *  @param ops Borrowed optional execution kernels.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR,
 *  DATAMUNGE_NO_MEMORY or a callback error.
 *  @par Example
 *  @code{.c}
 *  double a[] = {3, 4}, q[2], r;
 *  datamunge_nn_qr_householder_f64(a, q, &r, 2, 1, false, NULL);
 *  // q is approximately {-0.6, -0.8}, r = -5
 *  @endcode
 *  @see datamunge_nn_qr_factor_householder_f64() */
DATAMUNGE_C_API datamunge_status datamunge_nn_qr_householder_f64(
    const double* a, double* q, double* r, int64_t rows, int64_t cols, bool full,
    const datamunge_nn_HouseholderOpsF64* ops);

/** @brief Reduce a column-major matrix to upper bidiagonal form by blocked Householder steps.
 *
 * On success the diagonal and superdiagonal of a hold B in A = Q B P^T. The entries below
 * the diagonal store the tails for Q. Row i after the superdiagonal stores the tail for P
 * following its implicit one at column i+1.
 *  @param a Borrowed matrix updated in place.
 *  @param lda Column stride of a, at least rows for nonempty input.
 *  @param rows Row count, at least cols.
 *  @param cols Column count, including zero.
 *  @param diag Receives cols diagonal entries.
 *  @param offdiag Receives cols-1 superdiagonal entries when cols exceeds one.
 *  @param tau_left Receives cols coefficients for Q.
 *  @param tau_right Receives cols-1 coefficients for P when cols exceeds one.
 *  @param ops Borrowed optional execution kernels.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR,
 *  DATAMUNGE_NO_MEMORY or a callback error.
 *  @par Example
 *  @code{.c}
 *  double a[] = {3, 4}, diag, tau;
 *  datamunge_nn_bidiagonalize_f64(a, 2, 2, 1, &diag, NULL, &tau, NULL, NULL);
 *  // diag = -5 and tau = 1.6
 *  @endcode
 *  @see datamunge_nn_apply_householder_f64() */
DATAMUNGE_C_API datamunge_status datamunge_nn_bidiagonalize_f64(
    double* a, int64_t lda, int64_t rows, int64_t cols, double* diag, double* offdiag,
    double* tau_left, double* tau_right, const datamunge_nn_HouseholderOpsF64* ops);

/** @brief Perform a range of tridiagonal reduction work items.
 *  @param first First work item.
 *  @param end One past the last work item.
 *  @param data Borrowed task state.
 *  @return DATAMUNGE_OK or an error from an execution kernel. */
typedef datamunge_status (*datamunge_nn_TridiagonalTask)(int64_t first, int64_t end, void* data);

/** @brief Optional kernels for Householder reduction and divide-and-conquer solvers.
 *
 * Null fields use portable C kernels. Tasks may execute concurrently on disjoint ranges.
 * All work completes before the callback returns and no borrowed pointer is retained. */
typedef struct datamunge_nn_TridiagonalOpsF64 {
  /** @brief Shared Householder and BLAS kernels. */
  const datamunge_nn_HouseholderOpsF64* householder;
  /** @brief Compute y += alpha A^T x and t += alpha A z in one pass over a row-major block. */
  void (*gemv_pair)(
      int64_t m, int64_t n, double alpha, const double* a, int64_t lda, const double* x,
      const double* z, double* y, double* t);
  /** @brief Run a task over [0, count) with the requested grain and propagate failure. */
  datamunge_status (*run)(
      int64_t count, int64_t grain, datamunge_nn_TridiagonalTask task, void* data);
  /** @brief Add a scaled contiguous vector, optionally using the executor for long vectors. */
  datamunge_status (*axpy_vector)(int64_t n, double alpha, const double* x, double* y);
} datamunge_nn_TridiagonalOpsF64;

/** @brief Reduce a symmetric matrix to tridiagonal form by blocked Householder steps.
 *
 * Reads only the lower triangle of the column-major input. On success the diagonal and first
 * subdiagonal of a hold T in A = Q T Q^T and the remaining lower entries store the tails for Q.
 * Reflector j has an implicit one at index j+1. The upper triangle is scratch.
 *  @param a Borrowed square matrix updated in place.
 *  @param lda Column stride of a, at least order for nonempty input.
 *  @param order Matrix order, including zero.
 *  @param diag Receives order diagonal entries.
 *  @param offdiag Receives order-1 subdiagonal entries when order exceeds one.
 *  @param tau Receives order-1 reflector coefficients when order exceeds one.
 *  @param ops Borrowed optional execution kernels.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR,
 *  DATAMUNGE_NO_MEMORY or a callback error.
 *  @par Example
 *  @code{.c}
 *  double a[] = {3, 2, 0, 4}, d[2], e, tau;
 *  datamunge_nn_tridiagonalize_f64(a, 2, 2, d, &e, &tau, NULL);
 *  // d = {3, 4}, e = 2, tau = 0
 *  @endcode
 *  @see datamunge_nn_apply_householder_f64() */
DATAMUNGE_C_API datamunge_status datamunge_nn_tridiagonalize_f64(
    double* a, int64_t lda, int64_t order, double* diag, double* offdiag, double* tau,
    const datamunge_nn_TridiagonalOpsF64* ops);

/** @brief Implicit QL iteration on a scaled symmetric tridiagonal matrix.
 *
 * Eigenvalues are written in iteration order. To compute vectors, pass a column-major matrix
 * with order columns. The iteration applies its rotations to those columns. Supply the identity
 * to obtain the eigenvectors of the tridiagonal matrix itself.
 *  @param order Matrix order, including zero.
 *  @param diag Read/write diagonal of order entries, expected to be of order one.
 *  @param offdiag Scratch of order entries. The first order-1 entries supply the subdiagonal.
 *  @param vectors Optional read/write matrix to accumulate the rotations.
 *  @param ldv Column stride of vectors, at least vector_rows if vectors are supplied.
 *  @param vector_rows Number of rows in vectors.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR or
 *  DATAMUNGE_RUNTIME_ERROR if the iteration does not converge.
 *  @par Example
 *  @code{.c}
 *  double d[] = {2, 2}, e[] = {1, 0};
 *  datamunge_nn_tridiagonal_ql_f64(2, d, e, NULL, 0, 0);
 *  // d holds the eigenvalues 1 and 3
 *  @endcode
 *  @see datamunge_nn_tridiagonal_values_f64() */
DATAMUNGE_C_API datamunge_status datamunge_nn_tridiagonal_ql_f64(
    int64_t order, double* diag, double* offdiag, double* vectors, int64_t ldv,
    int64_t vector_rows);

/** @brief Compute ascending eigenvalues of a symmetric tridiagonal matrix.
 *
 * Uses root-free QR or QL on the squared off-diagonal, with scaled implicit QL as fallback.
 *  @param order Matrix order, including zero.
 *  @param diag Borrowed diagonal of order entries, replaced with the eigenvalues.
 *  @param offdiag Borrowed subdiagonal of order-1 entries when order exceeds one.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR,
 *  DATAMUNGE_NO_MEMORY or DATAMUNGE_RUNTIME_ERROR if the iteration does not converge.
 *  @par Example
 *  @code{.c}
 *  double d[] = {2, 2}, e = 1;
 *  datamunge_nn_tridiagonal_values_f64(2, d, &e);
 *  // d = {1, 3}
 *  @endcode
 *  @see datamunge_nn_tridiagonalize_f64() */
DATAMUNGE_C_API datamunge_status datamunge_nn_tridiagonal_values_f64(
    int64_t order, double* diag, const double* offdiag);

/** @brief Compute descending singular values of a real upper bidiagonal matrix.
 *
 * The differential qd iteration handles the squared entries with scaling and shifts.
 * If it fails to converge, a scaled QL iteration on the Golub-Kahan tridiagonal supplies
 * the values. Equal singular values compare numerically equal.
 *  @param order Matrix order, including zero.
 *  @param diag Borrowed diagonal of order entries.
 *  @param offdiag Borrowed superdiagonal of order-1 entries when order exceeds one.
 *  @param values Receives order singular values. May alias diag exactly.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR,
 *  DATAMUNGE_NO_MEMORY or DATAMUNGE_RUNTIME_ERROR if the fallback does not converge.
 *  @par Example
 *  @code{.c}
 *  double d[] = {3, 0, -2}, e[] = {4, 0}, s[3];
 *  datamunge_nn_bidiagonal_values_f64(3, d, e, s);
 *  // s = {5, 2, 0}
 *  @endcode
 *  @see datamunge_nn_bidiagonalize_f64() */
DATAMUNGE_C_API datamunge_status datamunge_nn_bidiagonal_values_f64(
    int64_t order, const double* diag, const double* offdiag, double* values);

/** @brief Compute eigenvalues and eigenvectors of a symmetric tridiagonal matrix.
 *
 * Uses divide and conquer with implicit QL leaves and secular rank-one merges. Eigenvalues
 * are ascending. The associated eigenvectors are stored as columns of a packed matrix.
 *  @param order Matrix order, including zero.
 *  @param diag Borrowed diagonal of order entries, replaced with the eigenvalues.
 *  @param offdiag Borrowed subdiagonal of order-1 entries when order exceeds one.
 *  @param vectors Disjoint packed column-major output of order squared entries.
 *  @param threads Worker count used for partitioning, at least one.
 *  @param ops Borrowed optional kernels and executor. A null executor runs tasks serially.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR,
 *  DATAMUNGE_NO_MEMORY, DATAMUNGE_RUNTIME_ERROR or a callback error.
 *  @par Example
 *  @code{.c}
 *  double d[] = {2, 2}, e = 1, z[4];
 *  datamunge_nn_tridiagonal_vectors_f64(2, d, &e, z, 1, NULL);
 *  // d = {1, 3}
 *  @endcode
 *  @see datamunge_nn_tridiagonal_values_f64() */
DATAMUNGE_C_API datamunge_status datamunge_nn_tridiagonal_vectors_f64(
    int64_t order, double* diag, const double* offdiag, double* vectors, int threads,
    const datamunge_nn_TridiagonalOpsF64* ops);

/** @brief Compute the eigensystem of a packed real symmetric matrix.
 *
 * Reads only the lower triangle. Values are ascending. With vectors supplied, successive
 * columns of the row-major output hold the eigenvectors.
 *  @param a Borrowed row-major input of order squared entries.
 *  @param values Disjoint output of order entries.
 *  @param vectors Optional disjoint row-major eigenvector output of order squared entries.
 *  @param order Matrix order, including zero.
 *  @param threads Worker count for divide-and-conquer partitioning, at least one.
 *  @param ops Borrowed optional kernels and executor. A null executor runs tasks serially.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR,
 *  DATAMUNGE_NO_MEMORY, DATAMUNGE_RUNTIME_ERROR or a callback error.
 *  @par Example
 *  @code{.c}
 *  double a[] = {2, 0, 1, 2}, d[2];
 *  datamunge_nn_eigh_householder_f64(a, d, NULL, 2, 1, NULL);
 *  // d = {1, 3}
 *  @endcode
 *  @see datamunge_nn_tridiagonal_vectors_f64() */
DATAMUNGE_C_API datamunge_status datamunge_nn_eigh_householder_f64(
    const double* a, double* values, double* vectors, int64_t order, int threads,
    const datamunge_nn_TridiagonalOpsF64* ops);

/** @brief Compute a range of roots of the bidiagonal secular equation
 *  1 + sum(z[i]^2 / (poles[i]^2 - s^2)) = 0.
 *
 * Root index j selects the interval after poles[j]. The last root lies above the final pole.
 * Differences are computed relative to the nearer pole, retaining their accuracy even
 * when the returned singular value rounds to the pole itself.
 *  @param order Number of poles, at least one.
 *  @param first First zero-based root index to compute.
 *  @param end One past the last root index, at most order.
 *  @param poles Borrowed ascending distinct nonnegative poles of length order.
 *  @param z Borrowed nonzero weights of length order.
 *  @param minus Receives poles[i] - s for each pole, packed root by root.
 *  @param plus Receives poles[i] + s for each pole in the same layout as minus.
 *  @param scratch Scratch of twice order entries. Output arrays, workspace and inputs are disjoint.
 *  @param values Receives end-first singular values in ascending order.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or DATAMUNGE_LENGTH_ERROR.
 *  @par Example
 *  @code{.c}
 *  double d = 3, z = 4, minus, plus, scratch[2], s;
 *  datamunge_nn_bidiagonal_secular_f64(1, 0, 1, &d, &z, &minus, &plus, scratch, &s);
 *  // s = 5, minus = -2, plus = 8
 *  @endcode */
DATAMUNGE_C_API datamunge_status datamunge_nn_bidiagonal_secular_f64(
    int64_t order, int64_t first, int64_t end, const double* poles, const double* z,
    double* minus, double* plus, double* scratch, double* values);

/** @brief Compute singular values and vectors of an upper bidiagonal matrix.
 *
 * Uses divide and conquer with one-sided Jacobi leaves and secular merges. The singular
 * values are ascending. The right basis has one additional null column for an extra-column
 * input. Both bases are returned as packed column-major matrices.
 *  @param rows Matrix row count, including zero.
 *  @param extra_column Whether the matrix has rows+1 columns.
 *  @param diag Diagonal of rows entries, replaced with the singular values.
 *  @param offdiag Borrowed superdiagonal of columns-1 entries for a nonempty matrix.
 *  @param left Disjoint left basis of rows squared entries.
 *  @param right Disjoint right basis of columns squared entries.
 *  @param threads Worker count for divide-and-conquer partitioning, at least one.
 *  @param ops Borrowed optional numerical kernels and synchronous executor.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR,
 *  DATAMUNGE_NO_MEMORY or a callback status.
 *  @par Example
 *  @code{.c}
 *  double d = 3, off = 4, u, v[4];
 *  datamunge_nn_bidiagonal_vectors_f64(1, true, &d, &off, &u, v, 1, NULL);
 *  // d = 5, v has two orthonormal columns
 *  @endcode
 *  @see datamunge_nn_bidiagonal_values_f64()
 */
DATAMUNGE_C_API datamunge_status datamunge_nn_bidiagonal_vectors_f64(
    int64_t rows, bool extra_column, double* diag, const double* offdiag, double* left, double* right,
    int threads, const datamunge_nn_TridiagonalOpsF64* ops);

/** @brief Compute the blocked SVD of a packed real matrix.
 *
 * Returns singular values in descending order. Supply both vector outputs to obtain singular
 * vectors as columns of row-major U and V, so A = U S V^T. Full mode supplies complete
 * orthogonal bases.
 *  @param a Borrowed input of rows times cols entries.
 *  @param values Disjoint output of min(rows, cols) singular values.
 *  @param left Disjoint U of rows by (full ? rows : min(rows, cols)) entries, or null.
 *  @param right Disjoint V of cols by (full ? cols : min(rows, cols)) entries, or null.
 *  @param rows Matrix row count. A zero dimension is a no-op.
 *  @param cols Matrix column count.
 *  @param full Whether to compute complete bases when vectors are requested.
 *  @param threads Worker count for divide-and-conquer partitioning, at least one.
 *  @param ops Borrowed optional numerical kernels and synchronous executor.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR,
 *  DATAMUNGE_NO_MEMORY, DATAMUNGE_RUNTIME_ERROR or a callback status.
 *  @par Example
 *  @code{.c}
 *  double a[] = {3, 0, 0, 4}, s[2];
 *  datamunge_nn_svd_householder_f64(a, s, NULL, NULL, 2, 2, false, 1, NULL);
 *  // s = {4, 3}
 *  @endcode
 *  @see datamunge_nn_bidiagonal_vectors_f64()
 */
DATAMUNGE_C_API datamunge_status datamunge_nn_svd_householder_f64(
    const double* a, double* values, double* left, double* right, int64_t rows, int64_t cols,
    bool full, int threads, const datamunge_nn_TridiagonalOpsF64* ops);

DATAMUNGE_C_END
#endif
