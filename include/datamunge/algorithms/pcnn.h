/** @file pcnn.h
 *  @brief Synchronous simplified pulse-coupled neural network (spiking cortical model) with
 *         per-cell update histories.
 *
 *  Images are given as row pointers with per-row widths, so ragged input is reported as in C++.
 *
 *  C++: datamunge/algorithms/pcnn.hpp wraps this API (datamunge::algorithms::pcnn_run, pcnn_trace).
 *
 *  Reference: Johnson and Padgett (1999), PCNN models and applications, IEEE Transactions on
 *  Neural Networks 10, 480-498, doi:10.1109/72.761706.
 */
#ifndef DATAMUNGE_ALGORITHMS_PCNN_H
#define DATAMUNGE_ALGORITHMS_PCNN_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Iteration count and dynamics parameters (C++ defaults: 20, 0.2, 0.8, 20, 1). */
typedef struct datamunge_algorithms_PCNNParameters {
  size_t iterations;        /**< Iteration count (at most INT_MAX). */
  double beta;              /**< Linking strength (finite, >= 0). */
  double threshold_decay;   /**< Multiplicative threshold decay in [0, 1]. */
  double threshold_gain;    /**< Threshold jump on firing (finite, >= 0). */
  double initial_threshold; /**< Initial threshold (finite, >= 0). */
} datamunge_algorithms_PCNNParameters;

/** @brief Output and history caps; zero disables each (C++ defaults: 10000000, 1000000). */
typedef struct datamunge_algorithms_PCNNOptions {
  size_t max_output_entries; /**< Pulse, first-fire and signature entries. */
  size_t max_trace_records;  /**< Per-iteration per-cell records. */
} datamunge_algorithms_PCNNOptions;

/** @brief Synchronous update operands of one pixel in one iteration. */
typedef struct datamunge_algorithms_PCNNCell {
  size_t iteration; /**< One-based iteration. */
  size_t row;       /**< Pixel row. */
  size_t column;    /**< Pixel column. */
  double linking;   /**< Sum of the previous iteration's eight-neighbour pulses. */
  double activity;  /**< Stimulus times (1 + beta * linking). */
  double before;    /**< Threshold before decay. */
  double decayed;   /**< Threshold after decay. */
  int pulse;        /**< 1 exactly when activity > decayed. */
  double after;     /**< Threshold after the optional firing jump. */
} datamunge_algorithms_PCNNCell;

/** @brief Pulse maps, firing counts, first-fire times and optional cell records. All arrays are
 *         empty (NULL) for an image with no pixels. Release with datamunge_algorithms_PCNNTrace_free(). */
typedef struct datamunge_algorithms_PCNNTrace {
  size_t rows;                          /**< Image rows (0 when the image has no pixels). */
  size_t cols;                          /**< Image columns (0 when the image has no pixels). */
  size_t iterations;                    /**< Number of pulse maps. */
  int* pulses;                          /**< iterations x rows x cols binary maps, row-major per map. */
  int* time_signature;                  /**< Neurons fired per iteration. */
  int* first_fire;                      /**< rows x cols one-based first-fire iteration (0 = never). */
  datamunge_algorithms_PCNNCell* cells; /**< Row-major updates grouped by iteration (trace only). */
  size_t cell_count;                    /**< Number of cell records. */
} datamunge_algorithms_PCNNTrace;

/** @brief Runs the model with the default output cap and no cell history.
 *  @param rows Row pointers.
 *  @param widths Row widths.
 *  @param row_count Number of rows.
 *  @param params Parameters.
 *  @param out Receives the result (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("PCNN parameters", "PCNN rectangular image
 *          required", "PCNN finite nonnegative input required"); DATAMUNGE_LENGTH_ERROR ("PCNN
 *          iteration/index range", "PCNN column index", "PCNN count overflow", "PCNN signature count
 *          range", "PCNN output count", "PCNN output policy"); DATAMUNGE_OVERFLOW ("PCNN
 *          activity/threshold overflow", "PCNN threshold jump overflow"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_pcnn_run(const double* const* rows, const size_t* widths,
                                                               size_t row_count,
                                                               const datamunge_algorithms_PCNNParameters* params,
                                                               datamunge_algorithms_PCNNTrace* out);

/** @brief As datamunge_algorithms_pcnn_run(), recording every cell update.
 *  @param rows Row pointers.
 *  @param widths Row widths.
 *  @param row_count Number of rows.
 *  @param params Parameters.
 *  @param options Output and history caps.
 *  @param out Receives the trace (zeroed on failure).
 *  @return As pcnn_run, plus DATAMUNGE_LENGTH_ERROR ("PCNN trace policy"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_pcnn_trace(const double* const* rows, const size_t* widths,
                                                                 size_t row_count,
                                                                 const datamunge_algorithms_PCNNParameters* params,
                                                                 datamunge_algorithms_PCNNOptions options,
                                                                 datamunge_algorithms_PCNNTrace* out);

/** @brief Releases a trace and zeroes it (NULL is ignored).
 *  @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_PCNNTrace_free(datamunge_algorithms_PCNNTrace* trace);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_PCNN_H */
