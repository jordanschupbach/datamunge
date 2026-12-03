/** @file lanczos_resampling.h
 *  @brief Lanczos windowed-sinc kernel and 1-D resampling with border clamping and tap capture.
 *
 *  C++: datamunge/algorithms/lanczos_resampling.hpp wraps this API (datamunge::algorithms::
 *  lanczos_kernel_weight, lanczos_resample_at, lanczos_resample, lanczos_resample_analyze,
 *  lanczos_resample_trace).
 *
 *  Reference: C. E. Duchon (1979), Lanczos filtering in one and two dimensions, J. Applied
 *  Meteorology 18(8), 1016-1022.
 */
#ifndef DATAMUNGE_ALGORITHMS_LANCZOS_RESAMPLING_H
#define DATAMUNGE_ALGORITHMS_LANCZOS_RESAMPLING_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Tap counters. */
typedef struct datamunge_algorithms_LanczosResampleWork {
  size_t taps;             /**< Tap evaluations (zero weights included). */
  size_t clamped_taps;     /**< Virtual indices mapped to a boundary sample. */
  size_t negative_weights; /**< Weights below zero. */
} datamunge_algorithms_LanczosResampleWork;

/** @brief One query's sums and value. */
typedef struct datamunge_algorithms_LanczosResampleAnalysis {
  double position;                              /**< Caller query. */
  double effective_position;                    /**< Query clamped to [0, n - 1]. */
  int lobes;                                    /**< Half-width a. */
  bool normalized;                              /**< Whether the value divides by the weight sum. */
  double raw_sum;                               /**< Weighted-value sum. */
  double weight_sum;                            /**< Kernel-weight sum. */
  double value;                                 /**< Raw or normalized value. */
  datamunge_algorithms_LanczosResampleWork work; /**< Counters. */
} datamunge_algorithms_LanczosResampleAnalysis;

/** @brief One tap. */
typedef struct datamunge_algorithms_LanczosResampleTap {
  ptrdiff_t virtual_index; /**< Lattice index before clamping. */
  size_t sample_index;     /**< Sample read. */
  double sample;           /**< Sample value. */
  double weight;           /**< Kernel weight. */
  double weighted_value;   /**< sample * weight. */
  double sum_before;       /**< Raw sum before. */
  double sum_after;        /**< Raw sum after. */
  double weight_sum_after; /**< Weight sum after. */
} datamunge_algorithms_LanczosResampleTap;

/** @brief Analysis plus taps. Release with datamunge_algorithms_LanczosResampleTrace_free(). */
typedef struct datamunge_algorithms_LanczosResampleTrace {
  datamunge_algorithms_LanczosResampleAnalysis analysis; /**< Sums and value. */
  datamunge_algorithms_LanczosResampleTap* taps;         /**< 2a taps in index order. */
  size_t tap_count;                                      /**< Number of taps. */
  size_t captured_entries;                               /**< Samples plus taps. */
} datamunge_algorithms_LanczosResampleTrace;

/** @brief Lanczos kernel sinc(x) sinc(x / a) on (-a, a), zero outside.
 *  @param distance Finite distance.
 *  @param lobes Positive half-width (C++ default 3).
 *  @param out Receives the weight.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Lanczos kernel finite distance/positive lobes"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_lanczos_kernel_weight(double distance, int lobes, double* out);

/** @brief Resamples at each position (raw, unnormalized sums).
 *  @param samples Finite nonempty samples.
 *  @param n Number of samples.
 *  @param positions Finite query positions in sample-index units.
 *  @param count Number of positions.
 *  @param a Positive half-width.
 *  @param out Receives @p count values (caller buffer).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Lanczos resampling samples/lobes", "... finite samples",
 *          "... finite positions"); DATAMUNGE_LENGTH_ERROR; DATAMUNGE_OVERFLOW. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_lanczos_resample(const double* samples, size_t n,
                                                                       const double* positions, size_t count, int a,
                                                                       double* out);

/** @brief One query with sums and counters.
 *  @param samples Finite nonempty samples.
 *  @param n Number of samples.
 *  @param p Finite query.
 *  @param a Positive half-width.
 *  @param normalize Whether to divide by the weight sum.
 *  @param out Receives the analysis.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("... finite query"); DATAMUNGE_LENGTH_ERROR;
 *          DATAMUNGE_OVERFLOW ("Lanczos resampling nonfinite arithmetic"); DATAMUNGE_DOMAIN_ERROR
 *          ("Lanczos resampling zero normalization weight"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_lanczos_resample_analyze(
    const double* samples, size_t n, double p, int a, bool normalize, datamunge_algorithms_LanczosResampleAnalysis* out);

/** @brief One query with every tap recorded.
 *  @param samples Finite nonempty samples.
 *  @param n Number of samples.
 *  @param p Finite query.
 *  @param a Positive half-width.
 *  @param normalize Whether to divide by the weight sum.
 *  @param max_entries Record ceiling; zero disables it.
 *  @param out Receives the trace (zeroed on failure).
 *  @return As datamunge_algorithms_lanczos_resample_analyze(), plus DATAMUNGE_LENGTH_ERROR
 *          ("Lanczos resampling trace quota") and DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_lanczos_resample_trace(
    const double* samples, size_t n, double p, int a, bool normalize, size_t max_entries,
    datamunge_algorithms_LanczosResampleTrace* out);

/** @brief Releases a trace and zeroes it (NULL is ignored).
 *  @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_LanczosResampleTrace_free(datamunge_algorithms_LanczosResampleTrace* trace);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_LANCZOS_RESAMPLING_H */
