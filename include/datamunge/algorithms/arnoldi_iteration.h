/** @file arnoldi_iteration.h
 *  @brief Arnoldi Krylov basis, Ritz pairs, and relation diagnostics.
 *
 *  C++: datamunge/algorithms/arnoldi_iteration.hpp wraps these functions. */
#ifndef DATAMUNGE_ALGORITHMS_ARNOLDI_ITERATION_H
#define DATAMUNGE_ALGORITHMS_ARNOLDI_ITERATION_H

#include <datamunge/base/status.h>
#include <datamunge/base/view.h>
#include <stdbool.h>

DATAMUNGE_C_BEGIN

/** @brief One matrix-vector product. The input and output are distinct temporary arrays.
 *  @param context Caller context.
 *  @param x Borrowed contiguous input.
 *  @param n Input length and output capacity.
 *  @param y Output buffer.
 *  @param written Receives the number of written values.
 *  @return DATAMUNGE_OK or a caller error. */
typedef datamunge_status (*datamunge_algorithms_ArnoldiMatVec)(
    void*         context,
    const double* x,
    size_t        n,
    double*       y,
    size_t*       written);

/** @brief Owned Arnoldi basis and projection. Release with
 * datamunge_algorithms_ArnoldiResult_free(). */
typedef struct datamunge_algorithms_ArnoldiResult {
  double* basis;      /**< Consecutive basis vectors. */
  double* h;          /**< Row-major upper Hessenberg projection. */
  size_t  basis_size; /**< Number of basis vectors. */
  size_t  dimension;  /**< Number of coordinates per basis vector. */
  size_t  h_rows;     /**< Rows of H, including the residual row. */
  size_t  h_cols;     /**< Columns of H, including unvisited zero columns on breakdown. */
} datamunge_algorithms_ArnoldiResult;

/** @brief Release owned storage and clear the result. @param result Result or NULL. */
DATAMUNGE_C_API void datamunge_algorithms_ArnoldiResult_free(
    datamunge_algorithms_ArnoldiResult* result);

/** @brief Build the Arnoldi basis using the given product and modified Gram-Schmidt.
 *  @param matvec Producing product, which must write one value per coordinate.
 *  @param context Passed to matvec.
 *  @param start Starting vector.
 *  @param steps Positive maximum number of steps.
 *  @param reorthogonalize Run a second orthogonalization pass when true.
 *  @param out Receives the owned result, empty for a negligible starting norm.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR, DATAMUNGE_NO_MEMORY,
 * or a callback error. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_arnoldi_iteration(
    datamunge_algorithms_ArnoldiMatVec  matvec,
    void*                               context,
    datamunge_cvec_f64                  start,
    int                                 steps,
    bool                                reorthogonalize,
    datamunge_algorithms_ArnoldiResult* out);

/** @brief Build the Arnoldi basis with the existing single-pass dense product.
 *  @param matrix Borrowed rows. A short row omits trailing zero coefficients.
 *  @param rows Number of rows, which must equal the starting dimension.
 *  @param start Starting vector.
 *  @param steps Positive maximum number of steps.
 *  @param out Receives the owned result.
 *  @return As datamunge_algorithms_arnoldi_iteration(). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_arnoldi_dense(
    const datamunge_cvec_f64*           matrix,
    size_t                              rows,
    datamunge_cvec_f64                  start,
    int                                 steps,
    datamunge_algorithms_ArnoldiResult* out);

/** @brief Borrowed basis vectors and projection rows. */
typedef struct datamunge_algorithms_ArnoldiView {
  const datamunge_cvec_f64* basis;      /**< One view per basis vector. */
  size_t                    basis_size; /**< Number of basis vectors. */
  const datamunge_cvec_f64* h;          /**< One view per Hessenberg row. */
  size_t                    h_rows;     /**< Number of Hessenberg rows. */
} datamunge_algorithms_ArnoldiView;

/** @brief Real and imaginary parts of one Ritz component. */
typedef struct datamunge_algorithms_RitzComplex {
  double real; /**< Real part. */
  double imag; /**< Imaginary part. */
} datamunge_algorithms_RitzComplex;

/** @brief One projected eigenpair, with an optional vector view into the owned result. */
typedef struct datamunge_algorithms_RitzPair {
  datamunge_algorithms_RitzComplex        value;    /**< Ritz value. */
  const datamunge_algorithms_RitzComplex* vector;   /**< Borrowed vector, or NULL. */
  double                                  residual; /**< Norm implied by the Arnoldi relation. */
} datamunge_algorithms_RitzPair;

/** @brief Owned Ritz pairs. Release with datamunge_algorithms_RitzPairs_free(). */
typedef struct datamunge_algorithms_RitzPairs {
  datamunge_algorithms_RitzPair*    pairs;     /**< Pairs in decreasing modulus order. */
  size_t                            count;     /**< Number of pairs. */
  datamunge_algorithms_RitzComplex* vectors;   /**< Backing storage for optional vectors. */
  size_t                            dimension; /**< Vector length, zero when omitted. */
} datamunge_algorithms_RitzPairs;

/** @brief Release Ritz output and clear it. @param pairs Owned result or NULL. */
DATAMUNGE_C_API void datamunge_algorithms_RitzPairs_free(datamunge_algorithms_RitzPairs* pairs);

/** @brief Optional solver for the small row-major projected eigensystem.
 *  @param context Caller context.
 *  @param h Borrowed square projection.
 *  @param n Projection order.
 *  @param er,ei Caller buffers of n real/imaginary eigenvalue parts.
 *  @param vr,vi Caller buffers of n*n row-major real/imaginary vector parts (vectors are columns).
 *  @return DATAMUNGE_OK or a solver error. */
typedef datamunge_status (*datamunge_algorithms_RitzEigen)(
    void*         context,
    const double* h,
    size_t        n,
    double*       er,
    double*       ei,
    double*       vr,
    double*       vi);

/** @brief Compute Ritz values, residuals, and optional vectors.
 *  @param run Borrowed basis and projection.
 *  @param vectors Also form Ritz vectors when true.
 *  @param eigen Optional eigensolver; NULL selects the portable real Schur kernel.
 *  @param context Passed to eigen.
 *  @param out Receives owned pairs, with ties retaining eigensolver order.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR, DATAMUNGE_NO_MEMORY,
 * or a solver error. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_ritz_pairs(
    datamunge_algorithms_ArnoldiView run,
    bool                             vectors,
    datamunge_algorithms_RitzEigen   eigen,
    void*                            context,
    datamunge_algorithms_RitzPairs*  out);

/** @brief Largest absolute entry of V transpose times V minus the identity.
 *  @param run Borrowed basis.
 *  @param out Receives the loss, zero for an empty basis.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT. */
DATAMUNGE_C_API datamunge_status
datamunge_algorithms_arnoldi_orthogonality_loss(datamunge_algorithms_ArnoldiView run, double* out);

/** @brief Largest column norm of the Arnoldi relation defect.
 *  @param matvec Producing matrix-vector product.
 *  @param context Passed to matvec.
 *  @param run Borrowed basis and projection.
 *  @param out Receives the residual, zero for an empty projection.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR, DATAMUNGE_NO_MEMORY,
 * or a callback error. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_arnoldi_relation_residual(
    datamunge_algorithms_ArnoldiMatVec matvec,
    void*                              context,
    datamunge_algorithms_ArnoldiView   run,
    double*                            out);

DATAMUNGE_C_END
#endif
