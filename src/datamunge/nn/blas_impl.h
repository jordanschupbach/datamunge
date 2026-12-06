/** @file blas_impl.h
 *  @brief Share the range dispatch operation between the native BLAS drivers. */
#ifndef DATAMUNGE_NN_BLAS_IMPL_H
#define DATAMUNGE_NN_BLAS_IMPL_H
#include <datamunge/nn/blas.h>

/** @brief Run a half-open range with the executor, or on the caller when absent. */
static inline datamunge_status blas_run(
    const datamunge_nn_BlasExecutor* executor,
    int64_t                          count,
    int64_t                          grain,
    datamunge_nn_BlasRange           task,
    void*                            data) {
  return executor && executor->run ? executor->run(count, grain, task, data, executor->userdata)
                                   : task(data, 0, count);
}

#endif
