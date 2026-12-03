/** @file fourier_sampling.h
 *  @brief Fourier sampling: parity truth tables, the H^n f H^n circuit state, the fast
 *         Walsh-Hadamard spectrum, seeded measurement sampling and the classical
 *         Bernstein-Vazirani baseline.
 *
 *  C++: datamunge/algorithms/fourier_sampling.hpp wraps this API.
 */
#ifndef DATAMUNGE_ALGORITHMS_FOURIER_SAMPLING_H
#define DATAMUNGE_ALGORITHMS_FOURIER_SAMPLING_H

#include <datamunge/algorithms/fft.h>
#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Oracle f(x) for the classical baseline: writes f(x) to @p out (low bit used).
 *  @param user Caller data.  @param x Query.  @param out Receives f(x). */
typedef datamunge_status (*datamunge_algorithms_FourierOracle)(void* user, size_t x, int* out);

/** @brief Truth table of f(x) = parity(x & secret) on n bits.
 *  @param n Bits in [0, 30].  @param secret Secret below 2^n.
 *  @param out Receives 2^n entries (caller buffer).
 *  @return DATAMUNGE_INVALID_ARGUMENT. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_parity_truth_table(int n, size_t secret, int* out);

/** @brief State H^n (-1)^f H^n |0> for a truth table of 2^n entries.
 *  @param truth_table Entries (low bit used).  @param size Their number (a power of two).
 *  @param out Receives @p size amplitudes (caller buffer).
 *  @return DATAMUNGE_INVALID_ARGUMENT if size is not a power of two. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_fourier_sampling_state(const int* truth_table, size_t size,
                                                                             datamunge_algorithms_c128* out);

/** @brief Normalized Walsh-Hadamard spectrum of (-1)^f.
 *  @param truth_table Entries.  @param size Their number (a power of two).
 *  @param out Receives @p size coefficients (caller buffer).
 *  @return DATAMUNGE_INVALID_ARGUMENT if size is not a power of two. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_walsh_spectrum(const int* truth_table, size_t size, double* out);

/** @brief Samples @p shots basis indices with probability |amplitude|^2 / total, from a
 *         MersenneTwister64 stream seeded with @p seed (uniform draws by datamunge_random_uniform()).
 *  @param state Amplitudes.  @param size Their number.  @param shots Samples.  @param seed Seed.
 *  @param out Receives @p shots indices (caller buffer).
 *  @return DATAMUNGE_INVALID_ARGUMENT for a zero-norm state; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_measure_shots(const datamunge_algorithms_c128* state, size_t size,
                                                                    size_t shots, uint64_t seed, size_t* out);

/** @brief Classical secret recovery with n queries f(2^i).
 *  @param n Bits.  @param oracle Oracle.  @param user Oracle data.  @param out Receives the secret.
 *  @return DATAMUNGE_OK or an oracle status. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_bernstein_vazirani_classical(
    int n, datamunge_algorithms_FourierOracle oracle, void* user, size_t* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_FOURIER_SAMPLING_H */
