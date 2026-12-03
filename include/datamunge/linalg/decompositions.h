/** @file decompositions.h
 *  @brief Dense matrix factorizations on strided views: Cholesky, LU, QR, one-sided Jacobi SVD,
 *         and symmetric eigendecompositions (cyclic Jacobi and Householder + implicit QL).
 *
 *  Every routine exists for the floating suffixes f64 (double), f32 (float) and ld
 *  (long double), and follows the loop order of the C++ templates in cholesky.hpp, lu.hpp,
 *  qr.hpp, svd.hpp and eigen.hpp, so both give identical results. Inputs are read-only views;
 *  outputs are caller-provided views of the documented shape, which must not overlap the
 *  inputs unless stated. Errors keep the C++ messages (e.g. "lu: matrix must be square").
 *
 *  | Routine | Outputs |
 *  |---------|---------|
 *  | `datamunge_linalg_cholesky_S(a, L, &ok)` | L (n x n, lower; partial when ok is 0) |
 *  | `datamunge_linalg_lu_S(lu, piv, &singular)` | in place: strict lower = L, upper = U; piv (n) |
 *  | `datamunge_linalg_qr_S(a, Q, R)` | Q (n x n), R (n x m); needs a.rows >= a.cols |
 *  | `datamunge_linalg_svd_S(a, tol, max_sweeps, U, s, V, &info)` | U (m x k), s (k), V (n x k), k = min(m, n) |
 *  | `datamunge_linalg_jacobi_eigen_S(a, tol, max_sweeps, values, vectors)` | values (n, decreasing), vectors (n x n columns) |
 *  | `datamunge_linalg_symmetric_eigen_S(a, values, vectors)` | as above |
 *
 *  The `<Decomposition>_<method>_S` functions implement the methods of the C++ result
 *  structs (solve, det, inverse, rank, ...) on the factor views.
 *
 *  Eigenvalue ties: both eigen routines order equal eigenvalues by their original index.
 *
 *  C++: datamunge/linalg/{cholesky,lu,qr,svd,eigen}.hpp (the templates call these for
 *  double, float and long double).
 */
#ifndef DATAMUNGE_LINALG_DECOMPOSITIONS_H
#define DATAMUNGE_LINALG_DECOMPOSITIONS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/view.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Convergence report of datamunge_linalg_svd_S. */
typedef struct datamunge_linalg_SVDInfo {
  size_t sweeps;    /**< Complete Jacobi sweeps over all column pairs. */
  size_t rotations; /**< Plane rotations applied in total. */
  int converged;    /**< Nonzero when a sweep found every column pair orthogonal to the tolerance. */
} datamunge_linalg_SVDInfo;

/* clang-format off */
/** @brief Declares the factorizations for floating element type T with view suffix S.
 *
 *  Cholesky (A = L L^T, only the lower triangle of a is read):
 *  - `cholesky_S(a, L, &ok)`: INVALID_ARGUMENT unless a is square; ok = 0 on a pivot <= 0.
 *  - `CholeskyDecomposition_solve_S(L, ok, b, x)`: RUNTIME_ERROR if !ok; x may alias b.
 *  - `CholeskyDecomposition_solve_matrix_S(L, ok, B, X)`: column by column.
 *  - `CholeskyDecomposition_det_S(L, ok)`: prod L_ii^2, or 0 if !ok.
 *
 *  LU with partial pivoting (PA = LU; row i came from row piv[i] of A):
 *  - `lu_S(lu, piv, &singular)`: factors lu in place.
 *  - `LUDecomposition_solve_S(lu, piv, singular, b, x)`: RUNTIME_ERROR if singular; x must not alias b.
 *  - `LUDecomposition_solve_matrix_S`, `LUDecomposition_inverse_S(lu, piv, singular, out)`.
 *  - `LUDecomposition_det_S(lu, piv, &det)`.
 *
 *  Householder QR (A = QR, n >= m):
 *  - `qr_S(a, Q, R)`.
 *  - `QRDecomposition_rank_threshold_S(Q, R)`: max(n, m) * eps * max |R_ii|.
 *  - `QRDecomposition_solve_S(Q, R, b, x)`: least squares; x has m elements; RUNTIME_ERROR when
 *    R is rank-deficient.
 *  - `QRDecomposition_solve_matrix_S`, `QRDecomposition_is_full_rank_S(Q, R, tol)` (tol < 0: the
 *    rank threshold), `QRDecomposition_r_inverse_S(Q, R, Ri)`.
 *
 *  One-sided Jacobi SVD (singular values decreasing, ties in column order):
 *  - `svd_S(a, tol, max_sweeps, U, s, V, &info)`: tol <= 0 uses max(m, 1) * eps.
 *  - `SVDDecomposition_rank_S(s, k, rows, cols, rcond)`: count of s_j > rcond * s_0
 *    (rcond < 0: max(rows, cols) * eps).
 *  - `SVDDecomposition_condition_number_S(s, k)`: s_0 / s_{k-1} (inf when s_{k-1} is 0; 0 when k is 0).
 *  - `SVDDecomposition_solve_S(U, s, V, rcond, b, x)`, `SVDDecomposition_pseudo_inverse_S(U, s, V,
 *    rcond, P)` (V.rows x U.rows), `SVDDecomposition_reconstruct_S(U, s, V, k, A)` (U.rows x V.rows).
 *
 *  Symmetric eigendecompositions (only the upper triangle of a is read):
 *  - `jacobi_eigen_S(a, tol, max_sweeps, values, vectors)`: cyclic Jacobi.
 *  - `symmetric_eigen_S(a, values, vectors)`: tred2 + tql2; RUNTIME_ERROR if QL does not converge. */
#define DATAMUNGE_LINALG_DECLARE_DECOMPOSITIONS(T, S)                                                            \
  DATAMUNGE_C_API datamunge_status datamunge_linalg_cholesky_##S(datamunge_cmat_##S a, datamunge_mat_##S L,      \
                                                                 int* ok);                                       \
  DATAMUNGE_C_API datamunge_status datamunge_linalg_CholeskyDecomposition_solve_##S(                             \
      datamunge_cmat_##S L, int ok, datamunge_cvec_##S b, datamunge_vec_##S x);                                  \
  DATAMUNGE_C_API datamunge_status datamunge_linalg_CholeskyDecomposition_solve_matrix_##S(                      \
      datamunge_cmat_##S L, int ok, datamunge_cmat_##S B, datamunge_mat_##S X);                                  \
  DATAMUNGE_C_API T datamunge_linalg_CholeskyDecomposition_det_##S(datamunge_cmat_##S L, int ok);                \
  DATAMUNGE_C_API datamunge_status datamunge_linalg_lu_##S(datamunge_mat_##S lu, size_t* piv, int* singular);    \
  DATAMUNGE_C_API datamunge_status datamunge_linalg_LUDecomposition_solve_##S(                                   \
      datamunge_cmat_##S lu, const size_t* piv, int singular, datamunge_cvec_##S b, datamunge_vec_##S x);        \
  DATAMUNGE_C_API datamunge_status datamunge_linalg_LUDecomposition_solve_matrix_##S(                            \
      datamunge_cmat_##S lu, const size_t* piv, int singular, datamunge_cmat_##S B, datamunge_mat_##S X);        \
  DATAMUNGE_C_API datamunge_status datamunge_linalg_LUDecomposition_inverse_##S(                                 \
      datamunge_cmat_##S lu, const size_t* piv, int singular, datamunge_mat_##S out);                            \
  DATAMUNGE_C_API datamunge_status datamunge_linalg_LUDecomposition_det_##S(datamunge_cmat_##S lu,               \
                                                                            const size_t* piv, T* det);          \
  DATAMUNGE_C_API datamunge_status datamunge_linalg_qr_##S(datamunge_cmat_##S a, datamunge_mat_##S Q,            \
                                                           datamunge_mat_##S R);                                 \
  DATAMUNGE_C_API T datamunge_linalg_QRDecomposition_rank_threshold_##S(datamunge_cmat_##S Q,                    \
                                                                        datamunge_cmat_##S R);                   \
  DATAMUNGE_C_API datamunge_status datamunge_linalg_QRDecomposition_solve_##S(                                   \
      datamunge_cmat_##S Q, datamunge_cmat_##S R, datamunge_cvec_##S b, datamunge_vec_##S x);                    \
  DATAMUNGE_C_API datamunge_status datamunge_linalg_QRDecomposition_solve_matrix_##S(                            \
      datamunge_cmat_##S Q, datamunge_cmat_##S R, datamunge_cmat_##S B, datamunge_mat_##S X);                    \
  DATAMUNGE_C_API int datamunge_linalg_QRDecomposition_is_full_rank_##S(datamunge_cmat_##S Q,                    \
                                                                        datamunge_cmat_##S R, T tol);            \
  DATAMUNGE_C_API datamunge_status datamunge_linalg_QRDecomposition_r_inverse_##S(                               \
      datamunge_cmat_##S Q, datamunge_cmat_##S R, datamunge_mat_##S Ri);                                         \
  DATAMUNGE_C_API datamunge_status datamunge_linalg_svd_##S(datamunge_cmat_##S a, T tol, size_t max_sweeps,      \
                                                            datamunge_mat_##S U, T* s, datamunge_mat_##S V,      \
                                                            datamunge_linalg_SVDInfo* info);                     \
  DATAMUNGE_C_API size_t datamunge_linalg_SVDDecomposition_rank_##S(const T* s, size_t k, size_t rows,           \
                                                                    size_t cols, T rcond);                       \
  DATAMUNGE_C_API T datamunge_linalg_SVDDecomposition_condition_number_##S(const T* s, size_t k);                \
  DATAMUNGE_C_API datamunge_status datamunge_linalg_SVDDecomposition_solve_##S(                                  \
      datamunge_cmat_##S U, const T* s, datamunge_cmat_##S V, T rcond, datamunge_cvec_##S b,                     \
      datamunge_vec_##S x);                                                                                      \
  DATAMUNGE_C_API datamunge_status datamunge_linalg_SVDDecomposition_pseudo_inverse_##S(                         \
      datamunge_cmat_##S U, const T* s, datamunge_cmat_##S V, T rcond, datamunge_mat_##S P);                     \
  DATAMUNGE_C_API datamunge_status datamunge_linalg_SVDDecomposition_reconstruct_##S(                            \
      datamunge_cmat_##S U, const T* s, datamunge_cmat_##S V, size_t k, datamunge_mat_##S A);                    \
  DATAMUNGE_C_API datamunge_status datamunge_linalg_jacobi_eigen_##S(datamunge_cmat_##S a, T tol,                \
                                                                     size_t max_sweeps, T* values,               \
                                                                     datamunge_mat_##S vectors);                 \
  DATAMUNGE_C_API datamunge_status datamunge_linalg_symmetric_eigen_##S(datamunge_cmat_##S a, T* values,         \
                                                                        datamunge_mat_##S vectors);
/* clang-format on */

DATAMUNGE_LINALG_DECLARE_DECOMPOSITIONS(double, f64)
DATAMUNGE_LINALG_DECLARE_DECOMPOSITIONS(float, f32)
DATAMUNGE_LINALG_DECLARE_DECOMPOSITIONS(long double, ld)

DATAMUNGE_C_END

#endif /* DATAMUNGE_LINALG_DECOMPOSITIONS_H */
