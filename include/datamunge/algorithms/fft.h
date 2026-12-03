/** @file fft.h
 *  @brief Radix-2 Cooley-Tukey FFT and a Bluestein transform for any length, with an
 *         unnormalized forward and 1/N inverse.
 *
 *  The forward transform uses exp(-2*pi*i*k*t/N) with no scaling; the inverse uses the positive
 *  exponent and divides by N. Complex products follow C Annex G (infinities are recovered from
 *  NaN results), matching std::complex<double>.
 *
 *  C++: datamunge/algorithms/fft.hpp wraps this API.
 *
 *  References: Cooley and Tukey (1965), An algorithm for the machine calculation of complex
 *  Fourier series; Bluestein (1970), A linear filtering approach to the computation of discrete
 *  Fourier transform.
 */
#ifndef DATAMUNGE_ALGORITHMS_FFT_H
#define DATAMUNGE_ALGORITHMS_FFT_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Complex double, layout-compatible with std::complex<double> and C double _Complex. */
typedef struct datamunge_algorithms_c128 {
  double re; /**< Real part. */
  double im; /**< Imaginary part. */
} datamunge_algorithms_c128;

/** @brief Whether @p n is a nonzero power of two (1, 2, 4, ...). */
DATAMUNGE_C_INLINE bool datamunge_algorithms_is_power_of_two(size_t n) { return n != 0 && (n & (n - 1)) == 0; }

/** @brief In-place radix-2 FFT of @p n samples (n zero or a power of two).
 *  @param data The samples, replaced by the coefficients (or inverse samples).
 *  @param n Length.
 *  @param inverse False for the forward transform, true for the 1/N inverse.
 *  @return DATAMUNGE_INVALID_ARGUMENT if n is nonzero and not a power of two. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_fft(datamunge_algorithms_c128* data, size_t n, bool inverse);

/** @brief Forward FFT of real samples, all N bins.
 *  @param x Real samples (n zero or a power of two).
 *  @param n Length.
 *  @param out Buffer of n complex coefficients.
 *  @return DATAMUNGE_INVALID_ARGUMENT if n is nonzero and not a power of two. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_fft_real(const double* x, size_t n,
                                                               datamunge_algorithms_c128* out);

/** @brief In-place DFT of any length (Bluestein's chirp-z for non-powers of two).
 *  @param data The samples, replaced by the coefficients (or inverse samples).
 *  @param n Length.
 *  @param inverse False for the forward transform, true for the 1/N inverse.
 *  @return DATAMUNGE_NO_MEMORY if the scratch transforms cannot be allocated. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_dft_any_length(datamunge_algorithms_c128* data, size_t n,
                                                                     bool inverse);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_FFT_H */
