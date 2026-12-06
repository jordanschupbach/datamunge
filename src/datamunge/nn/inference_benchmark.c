/** @file inference_benchmark.c
 *  @brief Batch cycling, timing and latency summaries. */
#include <datamunge/base/alloc.h>
#include <datamunge/nn/inference_benchmark.h>
#include "../base/platform/clock.h"

/** @brief Move the requested order statistic into position without sorting the full sample.
 *  Group equal clock ticks together so they are skipped by subsequent partitions. */
static double select_duration(double* durations, size_t count, size_t rank) {
  size_t begin = 0, end = count;
  while (end - begin > 1) {
    const double pivot = durations[begin + (end - begin) / 2];
    size_t lower = begin, upper = end;
    for (size_t i = begin; i < upper;) {
      const double value = durations[i];
      if (value < pivot) {
        durations[i++] = durations[lower];
        durations[lower++] = value;
      } else if (value > pivot) {
        durations[i] = durations[--upper];
        durations[upper] = value;
      } else {
        ++i;
      }
    }
    if (rank < lower) end = lower;
    else if (rank >= upper) begin = upper;
    else break;
  }
  return durations[rank];
}

datamunge_status datamunge_nn_benchmark_inference(
    datamunge_nn_InferencePredict predict, void* user, size_t batches, size_t batch_size,
    size_t warmups, size_t samples, datamunge_nn_InferenceTiming* result) {
  if (!predict || !batches || !batch_size || !samples || !result)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "benchmark_inference: expected batches and positive rows and samples");
  size_t batch = 0;
  for (size_t i = 0; i < warmups; ++i) {
    DATAMUNGE_TRY(predict(user, batch));
    if (++batch == batches) batch = 0;
  }

  if (samples > SIZE_MAX / sizeof(double))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "benchmark_inference: too many samples");
  double local[128];
  double* durations = samples <= sizeof local / sizeof *local ? local :
      datamunge_alloc(samples * sizeof *durations);
  if (!durations)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "benchmark_inference: timing workspace");
  datamunge_status status = DATAMUNGE_OK;
  double elapsed_us = 0;
  batch = 0;
  for (size_t i = 0; i < samples; ++i) {
    const uint64_t start = datamunge_clock_monotonic_ns();
    status = predict(user, batch);
    const uint64_t end = datamunge_clock_monotonic_ns();
    if (status != DATAMUNGE_OK)
      break;
    durations[i] = end >= start ? (double)(end - start) / 1000.0 : 0.0;
    elapsed_us += durations[i];
    if (++batch == batches) batch = 0;
  }
  if (status == DATAMUNGE_OK) {
    if (elapsed_us > 0) {
      const size_t middle = samples / 2;
      const double upper = select_duration(durations, samples, middle);
      double lower = upper;
      if (samples % 2 == 0) {
        lower = durations[0];
        for (size_t i = 1; i < middle; ++i)
          if (durations[i] > lower) lower = durations[i];
      }
      const size_t p95 = samples - samples / 20 - 1;
      *result = (datamunge_nn_InferenceTiming){
          (lower + upper) * .5,
          select_duration(durations + middle, samples - middle, p95 - middle),
          (double)batch_size * samples * 1e6 / elapsed_us};
    } else {
      status = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "benchmark_inference: duration below clock resolution");
    }
  }
  if (durations != local)
    datamunge_free(durations);
  return status;
}
