/** @file parallel_impl.h
 *  @brief Common serial fast-path predicate for C and C++ submissions. */
#ifndef DATAMUNGE_NN_PARALLEL_IMPL_H
#define DATAMUNGE_NN_PARALLEL_IMPL_H

#include <datamunge/nn/parallel.h>
#include <stdbool.h>
#include <stdint.h>

/** @brief Decide whether a positive range fits in one grain without overflow. */
static inline bool datamunge_nn_parallel_short(int64_t first, int64_t last, int64_t grain) {
  return (uint64_t)last - (uint64_t)first <= (uint64_t)(grain > 1 ? grain : 1);
}

DATAMUNGE_C_BEGIN
/** @brief Read whether the process pool is configured to run inline. */
DATAMUNGE_C_API bool datamunge_nn_parallel_one_thread(void);
/** @brief Let the language wrapper invoke a serial fallback without crossing a callback bridge.
 *  @param deferred Optional output set to true when the caller should run the full range. */
DATAMUNGE_C_API datamunge_status datamunge_nn_parallel_for_deferred(
    int64_t                   first,
    int64_t                   last,
    int64_t                   grain,
    datamunge_nn_ParallelTask task,
    void*                     userdata,
    bool*                     deferred);
DATAMUNGE_C_END

#endif
