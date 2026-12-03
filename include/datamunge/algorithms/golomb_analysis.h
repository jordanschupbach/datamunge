/** @file golomb_analysis.h
 *  @brief Expected Golomb codeword lengths under a geometric source, per-value length tables and
 *         a length plot written into a plot builder.
 *
 *  C++: datamunge/algorithms/golomb_analysis.hpp wraps this API.
 */
#ifndef DATAMUNGE_ALGORITHMS_GOLOMB_ANALYSIS_H
#define DATAMUNGE_ALGORITHMS_GOLOMB_ANALYSIS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/plot/plot.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Exact expected codeword length for P(n) proportional to a^n:
 *         width(M) + a^cutoff(M) / (1 - a^M) (a = 0 gives the length of 0).
 *  @param a Tail ratio in [0, 1).  @param M Positive divisor.  @param out Receives the bits.
 *  @return DATAMUNGE_OK; datamunge_algorithms_golomb_parameter() errors;
 *          DATAMUNGE_INVALID_ARGUMENT ("geometric tail ratio must be in [0,1)"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_golomb_geometric_expected(double a, int M, double* out);

/** @brief Per divisor: M, the exact expectation, the window-conditional mean over n < window
 *         and the omitted probability a^window.
 *  @param a Tail ratio.  @param parameters Divisors.  @param count Their number.
 *  @param window Positive truncation window.
 *  @param out Receives 4 * @p count values, column-major: M, expected_bits, conditional_bits,
 *         omitted_probability (each @p count long).
 *  @return DATAMUNGE_OK; the tail-ratio error (checked first), DATAMUNGE_INVALID_ARGUMENT
 *          ("geometric window must be positive"), divisor errors, or length errors. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_golomb_geometric_table(double a, const int* parameters,
                                                                            size_t count, size_t window, double* out);

/** @brief One row per (value, divisor) pair, values outermost: value, M, bits, unary_bits
 *         (n / M + 1) and remainder_bits.
 *  @param values Values.  @param nvalues Their number.
 *  @param parameters Divisors.  @param nparameters Their number.
 *  @param out Receives 5 * rows values, column-major (library-allocated, NULL when empty;
 *         release with datamunge_free()).
 *  @param rows Receives nvalues * nparameters.
 *  @return DATAMUNGE_OK; divisor errors (all checked first); length errors;
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_golomb_length_table(const uint64_t* values, size_t nvalues,
                                                                         const int* parameters, size_t nparameters,
                                                                         double** out, size_t* rows);

/** @brief One line of codeword lengths against the values per divisor (labels "M=<M>",
 *         four cycled colours), y range [0, 1.3 max + 1].
 *  @param p Builder (normally an empty plot).
 *  @param values Values.  @param nvalues Their number.
 *  @param parameters Divisors.  @param nparameters Their number.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Golomb plot needs values and
 *          parameters"); divisor or length errors; DATAMUNGE_NO_MEMORY; or a plot verb error. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_golomb_length_plot(datamunge_plot_PlotBuilder* p,
                                                                        const uint64_t* values, size_t nvalues,
                                                                        const int* parameters, size_t nparameters);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_GOLOMB_ANALYSIS_H */
