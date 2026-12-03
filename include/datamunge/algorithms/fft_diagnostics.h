/** @file fft_diagnostics.h
 *  @brief Direct-DFT references, FFT accuracy diagnostics, calibrated one-sided spectra and FFT
 *         linear convolution.
 *
 *  C++: datamunge/algorithms/fft_diagnostics.hpp wraps this API (and builds the DataFrames).
 */
#ifndef DATAMUNGE_ALGORITHMS_FFT_DIAGNOSTICS_H
#define DATAMUNGE_ALGORITHMS_FFT_DIAGNOSTICS_H

#include <datamunge/algorithms/fft.h>
#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Window applied to the M observed samples before zero padding. */
typedef enum datamunge_algorithms_FftWindow {
  DATAMUNGE_ALGORITHMS_FFT_WINDOW_RECTANGULAR = 0,  /**< Weight one. */
  DATAMUNGE_ALGORITHMS_FFT_WINDOW_PERIODIC_HANN = 1 /**< .5 - .5 cos(2 pi t / M); M >= 2. */
} datamunge_algorithms_FftWindow;

/** @brief FFT accuracy summary (one row of the C++ fft_diagnostics() frame). */
typedef struct datamunge_algorithms_FftDiagnostics {
  double length;                  /**< Number of samples. */
  double max_dft_error;           /**< Max |FFT - direct DFT|. */
  double relative_dft_error;      /**< max_dft_error / max |DFT| (0 when that is 0). */
  double max_inverse_error;       /**< Max |ifft(fft(x)) - x|. */
  double relative_inverse_error;  /**< max_inverse_error / max |x| (0 when that is 0). */
  double time_energy;             /**< sum |x|^2. */
  double frequency_energy_over_n; /**< sum |X|^2 / N. */
  double relative_energy_error;   /**< Parseval mismatch relative to the larger energy. */
} datamunge_algorithms_FftDiagnostics;

/** @brief One-sided spectrum (columns of the C++ fft_spectrum() frame); library-allocated arrays
 *  of @c bins entries, released by datamunge_algorithms_FftSpectrum_clear(). */
typedef struct datamunge_algorithms_FftSpectrum {
  size_t bins;        /**< N/2 + 1. */
  double* bin;        /**< Bin index k. */
  double* frequency;  /**< k fs / N. */
  double* real;       /**< Re X_k. */
  double* imaginary;  /**< Im X_k. */
  double* magnitude;  /**< |X_k|. */
  double* amplitude;  /**< One-sided amplitude a |X_k| / sum w. */
  double* mean_square; /**< One-sided power a |X_k|^2 / (N sum w^2). */
} datamunge_algorithms_FftSpectrum;

/** @brief Releases the spectrum arrays (NULL-safe). */
DATAMUNGE_C_API void datamunge_algorithms_FftSpectrum_clear(datamunge_algorithms_FftSpectrum* s);

/** @brief Direct O(N^2) DFT with long double accumulation into @p out (n entries; inverse divides by N).
 *  @return DATAMUNGE_OK or INVALID_ARGUMENT for a nonfinite input or result. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_dft_reference(const datamunge_algorithms_c128* x, size_t n,
                                                                    bool inverse, datamunge_algorithms_c128* out);
/** @brief FFT coefficient, inverse and Parseval checks (n zero or a power of two).
 *  @return DATAMUNGE_OK, INVALID_ARGUMENT or NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_fft_diagnostics(const datamunge_algorithms_c128* x, size_t n,
                                                                      datamunge_algorithms_FftDiagnostics* out);
/** @brief One-sided calibrated spectrum of real samples.
 *  @param fft_length Power-of-two length at least @p size, or 0 for @p size.
 *  @return DATAMUNGE_OK, INVALID_ARGUMENT or NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_fft_spectrum(const double* x, size_t size, double sample_rate,
                                                                   size_t fft_length,
                                                                   datamunge_algorithms_FftWindow window,
                                                                   datamunge_algorithms_FftSpectrum* out);
/** @brief Full linear convolution (na + nb - 1 values; none when either input is empty).
 *  @param out Receives a library-allocated array (release with datamunge_free(); NULL when empty).
 *  @return DATAMUNGE_OK, INVALID_ARGUMENT, LENGTH_ERROR or NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_fft_linear_convolution(const double* a, size_t na,
                                                                             const double* b, size_t nb, double** out,
                                                                             size_t* count);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_FFT_DIAGNOSTICS_H */
