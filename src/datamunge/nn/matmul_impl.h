/** @file matmul_impl.h
 *  @brief Optional borrowed GEMM workspace for the tensor adapter. */
#ifndef DATAMUNGE_NN_MATMUL_IMPL_H
#define DATAMUNGE_NN_MATMUL_IMPL_H

#include <datamunge/nn/matmul.h>
#include "blas_dispatch.h"

DATAMUNGE_C_BEGIN

/** @brief As datamunge_nn_matmul_packed(), with a reusable panel allocator. */
DATAMUNGE_C_API datamunge_status datamunge_nn_matmul_work(
    const datamunge_nn_MatmulPlan* plan, int dtype, const void* left, const void* right,
    void* output, const datamunge_nn_BlasMemory* memory);

DATAMUNGE_C_END
#endif
