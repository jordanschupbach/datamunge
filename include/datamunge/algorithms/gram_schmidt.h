/** @file gram_schmidt.h
 *  @brief Modified Gram-Schmidt orthonormalization of rows, with one or two projection passes,
 *         work counters and optional floating-state capture.
 *
 *  Rows are given as row pointers plus their lengths, so unequal widths are diagnosed here.
 *
 *  C++: datamunge/algorithms/gram_schmidt.hpp wraps this API.
 */
#ifndef DATAMUNGE_ALGORITHMS_GRAM_SCHMIDT_H
#define DATAMUNGE_ALGORITHMS_GRAM_SCHMIDT_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Options. C++ defaults: tolerance 1e-12, passes 1, both caps 1000000. */
typedef struct datamunge_algorithms_GramSchmidtOptions {
  double tolerance;         /**< Finite nonnegative residual-norm threshold; accept strictly above. */
  unsigned passes;          /**< 1 or 2 projection passes. */
  size_t max_input_entries; /**< Cap on rows + rows * dimension (0 disables). */
  size_t max_trace_entries; /**< Cap on retained floating values (0 disables; trace only). */
} datamunge_algorithms_GramSchmidtOptions;

/** @brief Work counters. */
typedef struct datamunge_algorithms_GramSchmidtWork {
  size_t rows;         /**< Input rows. */
  size_t dimension;    /**< Row width (0 on empty input). */
  size_t projections;  /**< Projection/subtract steps. */
  size_t dot_products; /**< Dot products, including residual norms. */
  size_t dot_terms;    /**< d per dot product. */
  size_t update_terms; /**< d per projection. */
  size_t divisions;    /**< Normalization divisions. */
} datamunge_algorithms_GramSchmidtWork;

/** @brief Basis and work. Release with datamunge_algorithms_GramSchmidtRun_free(). */
typedef struct datamunge_algorithms_GramSchmidtRun {
  double* basis;                             /**< basis_rows * work.dimension values, row-major. */
  size_t* input_rows;                        /**< Source row of each basis row. */
  size_t basis_rows;                         /**< Accepted rows. */
  datamunge_algorithms_GramSchmidtWork work; /**< Work counters. */
} datamunge_algorithms_GramSchmidtRun;

/** @brief One projection; its residuals are in the trace's projection_values. */
typedef struct datamunge_algorithms_GramSchmidtProjection {
  size_t input_row;   /**< Current input row. */
  size_t basis_row;   /**< Basis row projected out. */
  unsigned pass;      /**< Pass, 0 or 1. */
  double coefficient; /**< dot(before, basis row). */
} datamunge_algorithms_GramSchmidtProjection;

/** @brief One row decision; its residual is in the trace's row_residuals. */
typedef struct datamunge_algorithms_GramSchmidtRow {
  size_t input_row;     /**< Input row. */
  double norm;          /**< sqrt of the sequential self-dot of the residual. */
  int accepted;         /**< Nonzero when norm > tolerance. */
  size_t accepted_rows; /**< Accepted basis count after this decision. */
} datamunge_algorithms_GramSchmidtRow;

/** @brief Run plus projections and row decisions. Release with
 *         datamunge_algorithms_GramSchmidtTrace_free(). */
typedef struct datamunge_algorithms_GramSchmidtTrace {
  datamunge_algorithms_GramSchmidtRun run;               /**< Basis and work. */
  datamunge_algorithms_GramSchmidtProjection* projections; /**< Projections in order. */
  double* projection_values; /**< Per projection: d values before, then d values after. */
  size_t projection_count;   /**< Number of projections. */
  datamunge_algorithms_GramSchmidtRow* rows; /**< Row decisions in order. */
  double* row_residuals;                     /**< d final residual values per row. */
  size_t row_count;                          /**< Number of rows. */
  size_t captured_entries;                   /**< Retained floating-value units. */
} datamunge_algorithms_GramSchmidtTrace;

/** @brief Orthonormalizes rows in order, keeping rows whose residual norm exceeds the tolerance.
 *  @param rows Row pointers.
 *  @param row_sizes Length of each row (all must be equal).
 *  @param count Number of rows.
 *  @param options Options.
 *  @param out Receives the run (zeroed first).
 *  @return DATAMUNGE_INVALID_ARGUMENT ("Gram-Schmidt needs equal row widths", "Gram-Schmidt needs
 *          finite inputs", "Gram-Schmidt tolerance/passes invalid"); DATAMUNGE_LENGTH_ERROR
 *          ("Gram-Schmidt complete input quota", "Gram-Schmidt count overflow", "Gram-Schmidt
 *          count product overflow"); DATAMUNGE_OVERFLOW ("Gram-Schmidt dot became nonfinite",
 *          "Gram-Schmidt update became nonfinite"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_gram_schmidt_run(const double* const* rows,
                                                                       const size_t* row_sizes, size_t count,
                                                                       datamunge_algorithms_GramSchmidtOptions options,
                                                                       datamunge_algorithms_GramSchmidtRun* out);

/** @brief datamunge_algorithms_gram_schmidt_run() recording projections and row decisions.
 *  @param rows Row pointers.
 *  @param row_sizes Row lengths.
 *  @param count Number of rows.
 *  @param options Options.
 *  @param out Receives the trace (zeroed first).
 *  @return As the run, plus DATAMUNGE_LENGTH_ERROR ("Gram-Schmidt floating-state quota"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_gram_schmidt_trace(
    const double* const* rows, const size_t* row_sizes, size_t count, datamunge_algorithms_GramSchmidtOptions options,
    datamunge_algorithms_GramSchmidtTrace* out);

/** @brief Releases a run (accepts NULL) and zeroes it.
 *  @param run The run. */
DATAMUNGE_C_API void datamunge_algorithms_GramSchmidtRun_free(datamunge_algorithms_GramSchmidtRun* run);

/** @brief Releases a trace (accepts NULL) and zeroes it.
 *  @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_GramSchmidtTrace_free(datamunge_algorithms_GramSchmidtTrace* trace);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_GRAM_SCHMIDT_H */
