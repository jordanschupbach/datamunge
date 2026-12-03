/** @file grover_analysis.h
 *  @brief Ideal single-marked-state Grover probability and unnormalized state mass.
 *
 *  C++: datamunge/algorithms/grover_analysis.hpp wraps this API (grover_ideal_probability,
 *  grover_state_mass).
 *
 *  Reference: L. K. Grover (1996), https://arxiv.org/abs/quant-ph/9605043 .
 */
#ifndef DATAMUNGE_ALGORITHMS_GROVER_ANALYSIS_H
#define DATAMUNGE_ALGORITHMS_GROVER_ANALYSIS_H

#include <datamunge/algorithms/fft.h>
#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief sin^2((2k + 1) asin(1 / sqrt(2^n))); one for n = 0, one half for n = 1.
 *  @param n Qubit count.  @param iterations Step count k.  @param out Receives the probability.
 *  @return DATAMUNGE_INVALID_ARGUMENT "Grover theory needs nonnegative steps"; statuses of
 *          datamunge_algorithms_grover_first_peak_iterations() for an invalid @p n. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_grover_ideal_probability(int n, int iterations, double* out);

/** @brief Sequential sum of squared magnitudes.
 *  @param s Amplitudes.  @param size Their number.  @param out Receives the mass.
 *  @return DATAMUNGE_INVALID_ARGUMENT "state mass needs finite input"; DATAMUNGE_OVERFLOW
 *          "state mass overflow". */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_grover_state_mass(const datamunge_algorithms_c128* s,
                                                                        size_t size, double* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_GROVER_ANALYSIS_H */
