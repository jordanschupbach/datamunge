/** @file gram_schmidt_analysis.h
 *  @brief Near-parallel Gram-Schmidt fixture, orthonormality and projection diagnostics, column
 *         centering, and a two-direction score plot written into a plot builder.
 *
 *  C++: datamunge/algorithms/gram_schmidt_analysis.hpp wraps this API.
 */
#ifndef DATAMUNGE_ALGORITHMS_GRAM_SCHMIDT_ANALYSIS_H
#define DATAMUNGE_ALGORITHMS_GRAM_SCHMIDT_ANALYSIS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <datamunge/plot/plot.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief The three rows {1, e, 0, 0}, {1, 0, e, 0}, {1, 0, 0, e}.
 *  @param e Positive finite perturbation.  @param out Receives 12 values, row-major.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("positive finite perturbation required"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_gram_schmidt_near_parallel(double e, double* out);

/** @brief Quality of a basis: the largest |Q Q^T - I| entry and the relative residual of
 *         projecting the input rows onto the basis rows (norms accumulated with hypot).
 *  @param vectors Input row pointers.  @param vector_sizes Their lengths.  @param nvectors Number.
 *  @param basis Basis row pointers.  @param basis_sizes Their lengths.  @param nbasis Number.
 *  @param out Receives inputs, dimension (width of the first input row, else of the first
 *         basis row, else 0), accepted, max_gram_error, relative_projection_residual (0 for a
 *         zero input norm).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("quality needs equal row widths",
 *          "quality needs finite rows"); DATAMUNGE_OVERFLOW ("quality Gram overflow", "quality
 *          projection overflow"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_gram_schmidt_quality(
    const double* const* vectors, const size_t* vector_sizes, size_t nvectors, const double* const* basis,
    const size_t* basis_sizes, size_t nbasis, double out[5]);

/** @brief Checks a column is finite and optionally subtracts its mean in place.
 *  @param values The column.  @param n Its length.  @param center Whether to center.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("centered columns need finite values");
 *          DATAMUNGE_OVERFLOW ("column mean overflow", "centered value overflow"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_gram_schmidt_center(double* values, size_t n, bool center);

/** @brief Scatter of the first two basis rows (one point per observation), one layer per
 *         distinct label in byte order (four cycled colours, marker size 4).
 *  @param p Builder (normally an empty plot).
 *  @param q1 First basis row.  @param n1 Its length.  @param q2 Second basis row.  @param n2 Its length.
 *  @param nbasis Number of basis rows (at least 2).
 *  @param labels Group label per observation.  @param nlabels Their number (= n1).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("score plot needs two rows and matching
 *          labels", "finite scores required"); DATAMUNGE_NO_MEMORY; or a plot verb error. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_gram_schmidt_scores_plot(
    datamunge_plot_PlotBuilder* p, const double* q1, size_t n1, const double* q2, size_t n2, size_t nbasis,
    const datamunge_text* labels, size_t nlabels);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_GRAM_SCHMIDT_ANALYSIS_H */
