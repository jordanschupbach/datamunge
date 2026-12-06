/** @file linalg.h
 *  @brief Native numerical kernels shared by the C and tensor linear algebra APIs. */
#ifndef DATAMUNGE_NN_LINALG_H
#define DATAMUNGE_NN_LINALG_H

#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Compute the eigensystem of a real square matrix with the built-in real Schur solver.
 *  @param matrix Borrowed order-by-order row-major matrix.
 *  @param order Matrix order, including zero.
 *  @param real Caller array for the real eigenvalue parts, in solver order.
 *  @param imag Caller array for the imaginary parts, with positive conjugate parts first.
 *  @param vectors Optional row-major array of right eigenvectors in LAPACK GEEV layout:
 *                 a real root has a real column, and a conjugate pair has consecutive real and
 * imaginary columns.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR, DATAMUNGE_NO_MEMORY,
 *          or DATAMUNGE_RUNTIME_ERROR if the iteration fails to converge. */
DATAMUNGE_C_API datamunge_status datamunge_nn_eig_schur_f64(
    const double* matrix,
    size_t        order,
    double*       real,
    double*       imag,
    double*       vectors);

/** @brief Normalize and sort a real GEEV-layout eigensystem for the public eigen API.
 *  @param order Matrix order.
 *  @param real Borrowed real eigenvalue parts.
 *  @param imag Borrowed imaginary eigenvalue parts.
 *  @param vectors Optional borrowed GEEV-layout eigenvectors.
 *  @param eigen_real Caller array for the ordered real eigenvalues.
 *  @param eigen_imag Caller array for the ordered imaginary eigenvalues.
 *  @param vector_real Caller row-major array for real vector components when vectors are present.
 *  @param vector_imag Caller row-major array for imaginary vector components when vectors are
 * present.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR, or
 * DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_nn_eig_normalize_f64(
    size_t        order,
    const double* real,
    const double* imag,
    const double* vectors,
    double*       eigen_real,
    double*       eigen_imag,
    double*       vector_real,
    double*       vector_imag);

/** @brief Compute normalized eigenpairs with the built-in solver.
 *  Eigenvalues are sorted by modulus, real part, then imaginary part. Eigenvectors have unit norm
 *  and a nonnegative real largest-magnitude entry, resolving ties by row order.
 *  @param matrix Borrowed row-major real square matrix.
 *  @param order Matrix order.
 *  @param eigen_real Caller array for real eigenvalue parts.
 *  @param eigen_imag Caller array for imaginary eigenvalue parts.
 *  @param vector_real Caller row-major array for real eigenvector parts, or NULL to skip vectors.
 *  @param vector_imag Caller row-major array for imaginary parts, or NULL to skip vectors.
 *  @return As datamunge_nn_eig_schur_f64(). */
DATAMUNGE_C_API datamunge_status datamunge_nn_eig_f64(
    const double* matrix,
    size_t        order,
    double*       eigen_real,
    double*       eigen_imag,
    double*       vector_real,
    double*       vector_imag);

/** @brief Householder QR of a row-major real matrix.
 *  @param matrix Borrowed rows-by-cols values.
 *  @param rows Input row count.
 *  @param cols Input column count.
 *  @param full Use rows columns in Q and rows rows in R. Otherwise use min(rows, cols).
 *  @param q Caller row-major Q buffer.
 *  @param r Caller row-major R buffer.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR or DATAMUNGE_NO_MEMORY.
 */
DATAMUNGE_C_API datamunge_status datamunge_nn_qr_f64(
    const double* matrix,
    size_t        rows,
    size_t        cols,
    bool          full,
    double*       q,
    double*       r);

/** @brief Symmetric eigensystem of a matrix's lower triangle, with ascending eigenvalues.
 *  @param matrix Borrowed order-by-order row-major matrix (only the lower triangle is used).
 *  @param order Matrix order.
 *  @param values Caller buffer for order eigenvalues.
 *  @param vectors Optional row-major square array with one eigenvector per column.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR, DATAMUNGE_NO_MEMORY,
 *          or DATAMUNGE_RUNTIME_ERROR if iteration fails to converge. */
DATAMUNGE_C_API datamunge_status
datamunge_nn_eigh_f64(const double* matrix, size_t order, double* values, double* vectors);

/** @brief Give each real eigenvector a nonnegative largest-magnitude component.
 *  @param vectors Caller-owned row-major square array.
 *  @param order Number of rows and columns. */
DATAMUNGE_C_API void datamunge_nn_eigh_normalize_f64(double* vectors, size_t order);

/** @brief Compute the singular values and optional singular vectors of a real matrix.
 *  @param matrix Borrowed rows-by-cols row-major matrix.
 *  @param rows Input row count.
 *  @param cols Input column count.
 *  @param full If true U and V are square; otherwise both have min(rows, cols) columns.
 *  @param values Caller buffer for min(rows, cols) singular values in descending order.
 *  @param u Caller row-major left singular vectors, or NULL for values only.
 *  @param v Caller row-major right singular vectors (as columns), or NULL for values only.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR or DATAMUNGE_NO_MEMORY.
 */
DATAMUNGE_C_API datamunge_status datamunge_nn_svd_f64(
    const double* matrix,
    size_t        rows,
    size_t        cols,
    bool          full,
    double*       values,
    double*       u,
    double*       v);

/** @brief Orient singular vectors with the same convention across backends.
 *  @param u Caller-owned row-major left singular vectors.
 *  @param v Caller-owned row-major right singular vectors.
 *  @param rows Original matrix row count.
 *  @param cols Original matrix column count.
 *  @param full Whether the supplied bases are square. */
DATAMUNGE_C_API void
datamunge_nn_svd_normalize_f64(double* u, double* v, size_t rows, size_t cols, bool full);

/** @brief Optional dot kernel for consecutive coordinates of a single right-hand side.
 *  @param length Number of coordinates.
 *  @param a First input.
 *  @param a_stride First input stride (1 for this solver).
 *  @param b Second input.
 *  @param b_stride Second input stride (1 for this solver).
 *  @return Dot product. */
typedef double (*datamunge_nn_DotF64)(
    int64_t       length,
    const double* a,
    int64_t       a_stride,
    const double* b,
    int64_t       b_stride);

/** @brief Solve a triangular system on packed row-major arrays.
 *  @param a Borrowed triangular square matrix.
 *  @param b Borrowed right-hand sides, order by columns. May equal x.
 *  @param x Caller buffer for the solution.
 *  @param order Matrix order.
 *  @param columns Number of right-hand sides.
 *  @param lower True for a lower triangular a.
 *  @param adjoint True to solve with the transpose of a.
 *  @param unit_diagonal Treat a's diagonal as all ones.
 *  @param dot Optional accelerated dot product for nontransposed single-vector solves; NULL uses
 * scalar arithmetic.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, or DATAMUNGE_LENGTH_ERROR.
 *  A non-unit zero diagonal follows IEEE division semantics. */
DATAMUNGE_C_API datamunge_status datamunge_nn_triangular_solve_f64(
    const double*       a,
    const double*       b,
    double*             x,
    size_t              order,
    size_t              columns,
    bool                lower,
    bool                adjoint,
    bool                unit_diagonal,
    datamunge_nn_DotF64 dot);

/** @brief Factor a packed square matrix in place, with partial row pivoting.
 *  @param lu On input, a row-major matrix. On output, the strict lower triangle stores L
 *            without its unit diagonal and the upper triangle stores U.
 *  @param permutation Caller array of order entries; factor row i comes from input row
 * permutation[i].
 *  @param order Matrix order.
 *  @param sign Receives parity (+1 or -1) or zero for a singular input. The factors may be partial
 * on singularity.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, or DATAMUNGE_LENGTH_ERROR. */
DATAMUNGE_C_API datamunge_status
datamunge_nn_lu_factor_f64(double* lu, int64_t* permutation, size_t order, int* sign);

/** @brief Copy the right-hand side rows in factor order.
 *  @param permutation Factor row to input row mapping.
 *  @param b Borrowed right-hand sides, order by columns. May equal x.
 *  @param x Caller buffer for the reordered rows.
 *  @param order Number of rows.
 *  @param columns Number of columns.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR or DATAMUNGE_NO_MEMORY.
 */
DATAMUNGE_C_API datamunge_status datamunge_nn_lu_permute_f64(
    const int64_t* permutation,
    const double*  b,
    double*        x,
    size_t         order,
    size_t         columns);

/** @brief Solve using nonsingular LU factors and their row permutation.
 *  @param lu Borrowed packed LU factors.
 *  @param permutation Factor row to input row mapping.
 *  @param b Borrowed right-hand sides. May equal x.
 *  @param x Caller buffer for the solution.
 *  @param order Matrix order.
 *  @param columns Number of right-hand sides.
 *  @param dot Optional accelerated dot product for single-vector solves; NULL uses scalar
 * arithmetic.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR or DATAMUNGE_NO_MEMORY.
 */
DATAMUNGE_C_API datamunge_status datamunge_nn_lu_solve_factored_f64(
    const double*       lu,
    const int64_t*      permutation,
    const double*       b,
    double*             x,
    size_t              order,
    size_t              columns,
    datamunge_nn_DotF64 dot);

/** @brief Factor and solve a packed square system.
 *  @param a Borrowed row-major coefficient matrix.
 *  @param b Borrowed right-hand sides. May equal x.
 *  @param x Caller buffer for the solution.
 *  @param order Matrix order.
 *  @param columns Number of right-hand sides.
 *  @param adjoint True to solve with the transpose.
 *  @return DATAMUNGE_OK, DATAMUNGE_RUNTIME_ERROR for a singular matrix, DATAMUNGE_INVALID_ARGUMENT,
 *          DATAMUNGE_LENGTH_ERROR or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_nn_solve_f64(
    const double* a,
    const double* b,
    double*       x,
    size_t        order,
    size_t        columns,
    bool          adjoint);

/** @brief Determinant and its signed logarithmic representation. */
typedef struct datamunge_nn_DeterminantF64 {
  double sign;   /**< -1, +1, or zero for a singular matrix. */
  double logabs; /**< Logarithm of the absolute determinant, or negative infinity when singular. */
  double value;  /**< Determinant, with normal IEEE underflow and overflow. */
} datamunge_nn_DeterminantF64;

/** @brief Compute determinant statistics from the diagonal of the packed LU factors.
 *  @param lu Borrowed packed factors. Unused when parity is zero.
 *  @param order Matrix order.
 *  @param parity Permutation sign, or zero for a singular matrix.
 *  @return Determinant statistics. */
DATAMUNGE_C_API datamunge_nn_DeterminantF64
datamunge_nn_lu_determinant_f64(const double* lu, size_t order, int parity);

/** @brief Optional packed update kernels for a recursive transposed LU panel. */
typedef struct datamunge_nn_LuPanelOpsF64 {
  /** @brief Add a scaled contiguous vector to y. */
  void (*axpy)(size_t length, double scale, const double* x, double* y);
  /** @brief Subtract the product of two row-major blocks from a third block. */
  void (*subtract_product)(
      size_t        rows,
      size_t        cols,
      size_t        inner,
      const double* a,
      size_t        a_stride,
      const double* b,
      size_t        b_stride,
      double*       c,
      size_t        c_stride);
} datamunge_nn_LuPanelOpsF64;

/** @brief Factor an interval of columns in a transposed LU panel, retaining the recursive update
 * order.
 *  @param panel Read/write transposed panel: panel[col*rows + row].
 *  @param rows Number of entries in each column.
 *  @param columns Panel column count, at most rows.
 *  @param first First column in the factorization interval.
 *  @param last One past the final column in the interval.
 *  @param pivots Caller array for panel-local pivot rows, indexed by column.
 *  @param permutation Read/write row permutation, indexed by panel-local row.
 *  @param parity Running permutation sign; becomes zero at a zero pivot.
 *  @param ops Optional update kernels. A NULL pointer or individual callback uses the scalar
 * update.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, or DATAMUNGE_LENGTH_ERROR. */
DATAMUNGE_C_API datamunge_status datamunge_nn_lu_panel_f64(
    double*                           panel,
    size_t                            rows,
    size_t                            columns,
    size_t                            first,
    size_t                            last,
    int64_t*                          pivots,
    int64_t*                          permutation,
    int*                              parity,
    const datamunge_nn_LuPanelOpsF64* ops);

/** @brief Factor a lower Cholesky block with caller-owned scratch.
 *  @param matrix Borrowed matrix with contiguous rows and row stride input_stride.
 *  @param input_stride Row stride in doubles, at least order.
 *  @param lower Output matrix; its lower triangle is written on success. May equal matrix.
 *  @param output_stride Row stride in doubles, at least order.
 *  @param order Number of rows and columns.
 *  @param work Separate scratch array of order squared elements.
 *  @param positive_definite Receives whether all pivots were positive.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or DATAMUNGE_LENGTH_ERROR. */
DATAMUNGE_C_API datamunge_status datamunge_nn_cholesky_lower_work_f64(
    const double* matrix,
    size_t        input_stride,
    double*       lower,
    size_t        output_stride,
    size_t        order,
    double*       work,
    bool*         positive_definite);

/** @brief Lower Cholesky factor of a real symmetric matrix.
 *  @param matrix Borrowed packed square matrix. Only the lower triangle is read; may equal lower.
 *  @param order Matrix order.
 *  @param lower Caller output matrix; the strict upper triangle is zero on success.
 *  @return DATAMUNGE_OK, DATAMUNGE_RUNTIME_ERROR if no positive pivot exists,
 *          DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status
datamunge_nn_cholesky_f64(const double* matrix, size_t order, double* lower);

/** @brief Execute a contiguous range of a blocked factorization or solve.
 *  @param first First work item.
 *  @param last One past the last work item.
 *  @param data Borrowed state specific to the operation.
 *  @return DATAMUNGE_OK or an error from a kernel. */
typedef datamunge_status (*datamunge_nn_BlockTask)(int64_t first, int64_t last, void* data);

/** @brief Optional execution kernels for the blocked dense linear algebra drivers.
 *
 * Each NULL member selects a portable C fallback. Callbacks are synchronous, may be called
 * concurrently on disjoint blocks, and must finish using all borrowed state before returning.
 * All matrix strides count doubles. Use a zero-initialized table to select all defaults. */
typedef struct datamunge_nn_BlockOpsF64 {
  /** @brief Subtract op(A) op(B) from C using row-major blocks and return a status. */
  datamunge_status (*subtract_product)(
      bool trans_a, bool trans_b, int64_t rows, int64_t cols, int64_t inner,
      const double* a, int64_t lda, const double* b, int64_t ldb, double* c, int64_t ldc);
  /** @brief Forward solve in place. Row and column strides of L and row stride of X may be negative. */
  void (*solve_rows)(
      int64_t order, int64_t rhs_cols, const double* l, int64_t row, int64_t col, bool unit,
      double* x, int64_t rhs_stride);
  /** @brief Factor the lower triangle of a block in place and report whether it was positive definite. */
  datamunge_status (*cholesky_leaf)(double* matrix, int64_t stride, int64_t order, bool* ok);
  /** @brief Transpose a rectangular block to disjoint storage, returning a status. */
  datamunge_status (*transpose)(
      const double* src, int64_t src_stride, double* dst, int64_t dst_stride, int64_t rows,
      int64_t cols);
  /** @brief Run [0, count) in disjoint contiguous ranges, join the tasks, and propagate failures. */
  datamunge_status (*run)(int64_t count, datamunge_nn_BlockTask task, void* data);
  /** @brief Write the available thread count and return a status. One disables LU look-ahead. */
  datamunge_status (*threads)(int* count);
  /** @brief Rank-one update for the LU panel. Both strides are one in every call. */
  void (*panel_axpy)(
      int64_t length, double scale, const double* x, int64_t x_stride, double* y, int64_t y_stride);
} datamunge_nn_BlockOpsF64;

/** @brief Blocked solve of op(A) X = B for packed real triangular A and packed right-hand sides.
 *  @param a Borrowed square triangular matrix.
 *  @param b Borrowed right-hand side, which may equal x exactly.
 *  @param x Caller storage for the solution. Empty inputs leave it untouched.
 *  @param order Matrix order.
 *  @param rhs_cols Number of columns in B and X.
 *  @param lower Whether the lower triangle of A is stored.
 *  @param adjoint Whether to transpose A before solving.
 *  @param unit_diagonal Whether to treat the diagonal as ones.
 *  @param ops Borrowed optional execution kernels.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR, or a callback error.
 *  @par Example
 *  @code{.c}
 *  double a[] = {2, 0, 1, 3}, x[] = {4, 8};
 *  datamunge_nn_triangular_solve_blocked_f64(a, x, x, 2, 1, true, false, false, NULL);
 *  // x = {2, 2}
 *  @endcode
 *  @see datamunge_nn_triangular_solve_f64() */
DATAMUNGE_C_API datamunge_status datamunge_nn_triangular_solve_blocked_f64(
    const double* a, const double* b, double* x, size_t order, size_t rhs_cols, bool lower,
    bool adjoint, bool unit_diagonal, const datamunge_nn_BlockOpsF64* ops);

/** @brief Blocked lower Cholesky factorization of a packed real symmetric matrix.
 *  @param matrix Borrowed lower triangle of the packed square matrix, which may equal lower.
 *  @param order Matrix order.
 *  @param lower Caller output. The strict upper triangle is cleared on success.
 *  @param positive_definite Receives whether all pivots were positive. On a nonpositive pivot,
 *  lower may contain a partial factor.
 *  @param ops Borrowed optional execution kernels.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR, or a callback error.
 *  @par Example
 *  @code{.c}
 *  double a[] = {4, 0, 2, 10};
 *  bool ok;
 *  datamunge_nn_cholesky_blocked_f64(a, 2, a, &ok, NULL);
 *  // ok = true, a = {2, 0, 1, 3}
 *  @endcode
 *  @see datamunge_nn_cholesky_f64() */
DATAMUNGE_C_API datamunge_status datamunge_nn_cholesky_blocked_f64(
    const double* matrix, size_t order, double* lower, bool* positive_definite,
    const datamunge_nn_BlockOpsF64* ops);

/** @brief Blocked in-place LU factorization with partial pivoting.
 *  @param lu Packed square matrix, replaced with unit-lower and upper factors on success.
 *  @param order Matrix order.
 *  @param perm Output row permutation, with perm[i] the original row for row i.
 *  @param parity Output permutation sign, or zero for a singular matrix.
 *  @param ops Borrowed optional execution kernels.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR,
 *  DATAMUNGE_NO_MEMORY, or a callback error.
 *  @par Example
 *  @code{.c}
 *  double a[] = {0, 1, 2, 3};
 *  int64_t perm[2];
 *  int sign;
 *  datamunge_nn_lu_blocked_f64(a, 2, perm, &sign, NULL);
 *  // sign = -1, perm = {1, 0}
 *  @endcode
 *  @see datamunge_nn_lu_factor_f64() */
DATAMUNGE_C_API datamunge_status datamunge_nn_lu_blocked_f64(
    double* lu, size_t order, int64_t* perm, int* parity, const datamunge_nn_BlockOpsF64* ops);

DATAMUNGE_C_END
#endif
