/** @file inference_benchmark.h
 *  @brief Warmed synchronous inference timing for prebuilt batches.
 *  C++: inference_benchmark.hpp. */
#ifndef DATAMUNGE_NN_INFERENCE_BENCHMARK_H
#define DATAMUNGE_NN_INFERENCE_BENCHMARK_H

#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Per-call timing and aggregate throughput.
 *  @see datamunge_nn_benchmark_inference() for usage. */
typedef struct datamunge_nn_InferenceTiming {
  double median_us;           /**< Median call duration in microseconds. */
  double p95_us;              /**< Nearest-rank 95th percentile in microseconds. */
  double examples_per_second; /**< Rows divided by the sum of measured call durations. */
} datamunge_nn_InferenceTiming;

/** @brief Perform inference on one previously prepared batch.
 *  @param user Caller-owned batches and predictor.
 *  @param batch Zero-based batch index.
 *  @return DATAMUNGE_OK or a status that stops the benchmark. */
typedef datamunge_status (*datamunge_nn_InferencePredict)(void* user, size_t batch);

/** @brief Measure synchronous inference, cycling through prepared batches.
 *  Warm-up and measurement each start at batch zero. The measured interval
 *  includes the predictor callback and any cleanup it performs.
 *  @param predict Callback that finishes inference before returning.
 *  @param user Borrowed context for predict.
 *  @param batches Positive number of prepared batches.
 *  @param batch_size Positive row count shared by all batches.
 *  @param warmups Number of untimed calls.
 *  @param samples Positive number of timed calls.
 *  @param result Receives timing and throughput on success.
 *  @return DATAMUNGE_OK, an argument, allocation or elapsed-time error, or a callback failure.
 *  @see inference_benchmark.hpp for a C++ example. */
DATAMUNGE_C_API datamunge_status datamunge_nn_benchmark_inference(
    datamunge_nn_InferencePredict predict, void* user, size_t batches, size_t batch_size,
    size_t warmups, size_t samples, datamunge_nn_InferenceTiming* result);

DATAMUNGE_C_END
#endif
