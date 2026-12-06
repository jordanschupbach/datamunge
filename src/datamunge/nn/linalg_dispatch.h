/** @file linalg_dispatch.h
 *  @brief Private dispatch shared by the packed-matrix kernels and tensor adapters. */
#ifndef DATAMUNGE_NN_LINALG_DISPATCH_H
#define DATAMUNGE_NN_LINALG_DISPATCH_H

#include <datamunge/nn/linalg.h>

DATAMUNGE_C_BEGIN

/** @brief Execution hooks for the blocked decompositions and triangular solves.
 *  Pass a complete table or null to use portable serial kernels. Matrix extents
 *  must be nonnegative, and callers supply appropriately sized packed buffers. */
typedef struct datamunge_nn_LinalgOps {
  datamunge_nn_BlockOpsF64 (*blocked)(void); /**< Selected blocked solve kernels. */
  datamunge_nn_DotF64 (*solve_dot)(int64_t order); /**< Dot kernel for one RHS. */
  datamunge_status (*cholesky_leaf)(
      const double* a, int64_t lda, double* l, int64_t ldl, int64_t order, bool* positive); /**< Unblocked Cholesky. */
  datamunge_status (*qr)(const double* a, double* q, double* r, int64_t m, int64_t n, bool full); /**< Blocked factorization. */
  datamunge_status (*eigh)(const double* a, double* e, double* v, int64_t n); /**< Blocked symmetric eigensolver. */
  datamunge_status (*svd)(
      const double* a, double* s, double* u, double* v, int64_t m, int64_t n, bool full); /**< Blocked factorization. */
} datamunge_nn_LinalgOps;

/** @brief Dispatch packed QR to the configured provider or an in-house kernel. */
DATAMUNGE_C_API datamunge_status datamunge_nn_qr_dispatch(
    const double* a, double* q, double* r, int64_t m, int64_t n, bool full,
    const datamunge_nn_LinalgOps* ops);

/** @brief Dispatch packed symmetric eigenanalysis, with optional eigenvectors. */
DATAMUNGE_C_API datamunge_status datamunge_nn_eigh_dispatch(
    const double* a, double* e, double* v, int64_t n, const datamunge_nn_LinalgOps* ops);

/** @brief Dispatch packed SVD, with both vector buffers present or both omitted. */
DATAMUNGE_C_API datamunge_status datamunge_nn_svd_dispatch(
    const double* a, double* s, double* u, double* v, int64_t m, int64_t n, bool full,
    const datamunge_nn_LinalgOps* ops);

/** @brief Dispatch general real eigenanalysis and normalize complex eigenpairs. */
DATAMUNGE_C_API datamunge_status datamunge_nn_eig_dispatch(
    const double* a, double* er, double* ei, double* vr, double* vi, int64_t n);

/** @brief Dispatch packed lower Cholesky factorization and report positive definiteness. */
DATAMUNGE_C_API datamunge_status datamunge_nn_cholesky_dispatch(
    const double* a, double* l, int64_t n, bool* positive, const datamunge_nn_LinalgOps* ops);

/** @brief Dispatch a packed triangular solve with k right-hand sides. */
DATAMUNGE_C_API datamunge_status datamunge_nn_triangular_solve_dispatch(
    const double* a, const double* b, double* x, int64_t n, int64_t k, bool lower, bool adjoint,
    const datamunge_nn_LinalgOps* ops);

/** @brief Dispatch packed LU solve and report whether the matrix was invertible. */
DATAMUNGE_C_API datamunge_status datamunge_nn_lu_solve_dispatch(
    const double* a, const double* b, double* x, int64_t n, int64_t k, bool adjoint, bool* solved,
    const datamunge_nn_LinalgOps* ops);

/** @brief Dispatch determinant, sign and log-magnitude calculation via LU. */
DATAMUNGE_C_API datamunge_status datamunge_nn_lu_det_dispatch(
    const double* a, int64_t n, double* sign, double* logabs, double* det,
    const datamunge_nn_LinalgOps* ops);

/** @brief Read-only packed LU factors shared by the right-hand sides of a broadcast solve. */
typedef struct datamunge_nn_SharedLu datamunge_nn_SharedLu;

/** @brief Factor a broadcast coefficient matrix. Singular input returns a null handle. */
DATAMUNGE_C_API datamunge_status datamunge_nn_shared_lu(
    const double* a, int64_t n, bool adjoint, datamunge_nn_SharedLu** out,
    const datamunge_nn_LinalgOps* ops);

/** @brief Release factors obtained from datamunge_nn_shared_lu(), or accept null. */
DATAMUNGE_C_API void datamunge_nn_shared_lu_free(datamunge_nn_SharedLu* factors);

/** @brief Return the number of double entries needed for a worker's k-column scratch. */
DATAMUNGE_C_API size_t datamunge_nn_shared_lu_scratch(const datamunge_nn_SharedLu* factors, int64_t k);

/** @brief Solve with the shared factors and disjoint caller-owned RHS buffers and scratch. */
DATAMUNGE_C_API datamunge_status datamunge_nn_shared_lu_apply(
    const datamunge_nn_SharedLu* factors, const double* b, double* x, double* scratch, int64_t k,
    bool* solved, const datamunge_nn_LinalgOps* ops);

DATAMUNGE_C_END
#endif
