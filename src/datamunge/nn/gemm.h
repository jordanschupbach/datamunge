/** @file gemm.h
 * @brief Internal GEMM modes and reusable workspace for the C++ adapters. */
#ifndef DATAMUNGE_NN_GEMM_H
#define DATAMUNGE_NN_GEMM_H
#include "blas_dispatch.h"

DATAMUNGE_C_BEGIN

/** @brief Control whether the driver uses the executor and the optional provider. */
typedef enum datamunge_nn_GemmMode {
  GEMM_PARALLEL, /**< Split into tasks or use a serial product for small matrices. */
  GEMM_LOCAL,    /**< One product using the configured provider when available. */
  GEMM_BUILTIN   /**< One product using the in-house kernels. */
} datamunge_nn_GemmMode;

/** @brief Obtain the number of workers for a product that needs the pool. */
typedef datamunge_status (*datamunge_nn_GemmWorkers)(int64_t* threads);

/** @brief Native float GEMM with a workspace cache supplied by the caller. */
DATAMUNGE_C_API datamunge_status datamunge_nn_sgemm_work(
    bool                             ta,
    bool                             tb,
    int64_t                          m,
    int64_t                          n,
    int64_t                          k,
    float                            alpha,
    const float*                     a,
    int64_t                          lda,
    const float*                     b,
    int64_t                          ldb,
    float                            beta,
    float*                           c,
    int64_t                          ldc,
    const datamunge_nn_BlasExecutor* executor,
    const datamunge_nn_BlasMemory*   memory,
    datamunge_nn_GemmWorkers         workers,
    datamunge_nn_GemmMode            mode);

/** @brief Native double GEMM with a workspace cache supplied by the caller. */
DATAMUNGE_C_API datamunge_status datamunge_nn_dgemm_work(
    bool                             ta,
    bool                             tb,
    int64_t                          m,
    int64_t                          n,
    int64_t                          k,
    double                           alpha,
    const double*                    a,
    int64_t                          lda,
    const double*                    b,
    int64_t                          ldb,
    double                           beta,
    double*                          c,
    int64_t                          ldc,
    const datamunge_nn_BlasExecutor* executor,
    const datamunge_nn_BlasMemory*   memory,
    datamunge_nn_GemmWorkers         workers,
    datamunge_nn_GemmMode            mode);

DATAMUNGE_C_END
#endif
