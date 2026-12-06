/** @file parallel.h
 *  @brief Shared worker pool for neural-network numerical kernels. */
#ifndef DATAMUNGE_NN_PARALLEL_H
#define DATAMUNGE_NN_PARALLEL_H

#include <datamunge/base/status.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Process a disjoint half-open range. On failure, record an error message and return its
 * status.
 *  @param userdata Borrowed state, synchronized by the caller if workers share mutable data.
 *  @param first First index, inclusive.
 *  @param last Last index, exclusive.
 *  @return DATAMUNGE_OK or a failure status. */
typedef datamunge_status (*datamunge_nn_ParallelTask)(void* userdata, int64_t first, int64_t last);

/** @brief Read the configured number of participants, counting the submitting thread.
 *  The pool defaults to DATAMUNGE_NUM_THREADS when positive, then to the physical
 *  core count when known, then to the number of hardware threads.
 *  @param threads Caller storage for the positive count.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, or a pool startup failure.
 *  @par Example
 *  @code{.c}
 *  int threads;
 *  datamunge_nn_get_num_threads(&threads);
 *  @endcode
 *  @see datamunge_nn_set_num_threads() */
DATAMUNGE_C_API datamunge_status datamunge_nn_get_num_threads(int* threads);

/** @brief Configure the pool, waiting for an active parallel submission to finish.
 *  A failed resize preserves the current pool. A caller running a pool task
 *  receives DATAMUNGE_LOGIC_ERROR, since it cannot wait for its own submission.
 *  @param threads Positive count including the caller. A count below one restores detection.
 *  @return DATAMUNGE_OK, DATAMUNGE_LOGIC_ERROR or a worker startup or allocation failure.
 *  @par Example
 *  @code{.c}
 *  datamunge_nn_set_num_threads(1); // Run later kernels on the calling thread.
 *  @endcode
 *  @see datamunge_nn_parallel_for() */
DATAMUNGE_C_API datamunge_status datamunge_nn_set_num_threads(int threads);

/** @brief Process a range synchronously, partitioning it when workers are available.
 *  Empty ranges are ignored. Nested calls and concurrent submitters run on their
 *  own thread. All scheduled ranges finish before the first task failure is
 *  returned, with the corresponding message available on the submitting thread.
 *  @param first First index, inclusive.
 *  @param last Last index, exclusive. The extent must fit in int64_t.
 *  @param grain Positive preferred minimum range size, clamped to one.
 *  @param task An independent range callback.
 *  @param userdata Borrowed state passed to the callback.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR,
 *          or an error from a callback or the pool.
 *  @par Example
 *  @code{.c}
 *  // At file scope:
 *  static datamunge_status fill_one(void* data, int64_t lo, int64_t hi) {
 *    int* values = data;
 *    for (int64_t i = lo; i < hi; ++i) values[i] = 1;
 *    return DATAMUNGE_OK;
 *  }
 *  // In the caller:
 *  int values[64];
 *  datamunge_nn_parallel_for(0, 64, 8, fill_one, values);
 *  @endcode
 *  @see datamunge_nn_get_num_threads() */
DATAMUNGE_C_API datamunge_status datamunge_nn_parallel_for(
    int64_t                   first,
    int64_t                   last,
    int64_t                   grain,
    datamunge_nn_ParallelTask task,
    void*                     userdata);

/** @brief Report the GEMM backend used by matmul and convolution.
 *  @return Borrowed static name including the ISA for the built-in backend.
 *  @par Example
 *  @code{.c}
 *  const char* name = datamunge_nn_gemm_backend();
 *  @endcode */
DATAMUNGE_C_API const char* datamunge_nn_gemm_backend(void);

DATAMUNGE_C_END
#endif
