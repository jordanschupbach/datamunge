/** @file fft.h
 *  @brief Mixed-radix and Bluestein Fourier transforms for packed CPU buffers.
 *
 *  Transforms use double precision internally. The shared cache keeps plans for
 *  up to 65 lengths. The real transforms also reuse the half-length plan's
 *  postprocessing roots for even lengths. Tensor shape, broadcasting and
 *  differentiation are exposed by the C++ interface in fft.hpp.
 *
 *  @par References
 *  - T. G. Stockham Jr. (1966), "High-speed convolution and correlation."
 *    https://doi.org/10.1145/1464182.1464209
 *  - L. I. Bluestein (1970), "A linear filtering approach to the computation of
 *    discrete Fourier transform." https://doi.org/10.1109/TAU.1970.1162132 */
#ifndef DATAMUNGE_NN_FFT_H
#define DATAMUNGE_NN_FFT_H

#include <datamunge/nn/dtype.h>
#include <stdbool.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Transform a vector of interleaved complex doubles in place.
 *  Uses the negative exponent unless inverse is true. Neither direction is normalized.
 *  @param data Writable pairs of real and imaginary components, ignored when length <= 0.
 *  @param length Number of complex values.
 *  @param inverse True for the positive exponent.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_OVERFLOW,
 *          DATAMUNGE_NO_MEMORY or a cache initialization error.
 *  @par Example
 *  @code{.c}
 *  double data[] = {3, 0, 2, 0};
 *  datamunge_nn_fft_inplace(data, 2, false); // {5, 0, 1, 0}
 *  @endcode
 *  @see datamunge_nn_dft_rows() */
DATAMUNGE_C_API datamunge_status
datamunge_nn_fft_inplace(double* data, int64_t length, bool inverse);

/** @brief Transform independent packed complex rows with split real and imaginary buffers.
 *  Output buffers must be disjoint from each other and both input buffers.
 *  Neither direction is normalized. Zero rows or a zero length are accepted with
 *  null buffers.
 *  @param dtype Float32 or Float64, shared by every buffer.
 *  @param real Packed input real components.
 *  @param imag Packed input imaginary components.
 *  @param out_real Packed output real components.
 *  @param out_imag Packed output imaginary components.
 *  @param rows Number of rows.
 *  @param length Number of values per row.
 *  @param inverse True for the positive exponent.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_OVERFLOW,
 *          DATAMUNGE_NO_MEMORY or an error from the worker pool or plan cache.
 *  @par Example
 *  @code{.c}
 *  double real[] = {1, 3}, imag[] = {0, 0}, re[2], im[2];
 *  datamunge_nn_dft_rows(DATAMUNGE_NN_FLOAT64, real, imag, re, im, 1, 2, false);
 *  @endcode
 *  @see datamunge_nn_fft_inplace(), datamunge_nn_rdft_rows() */
DATAMUNGE_C_API datamunge_status datamunge_nn_dft_rows(
    datamunge_nn_DType dtype,
    const void*        real,
    const void*        imag,
    void*              out_real,
    void*              out_imag,
    int64_t            rows,
    int64_t            length,
    bool               inverse);

/** @brief Transform real rows to an unnormalized half-spectrum.
 *  Returns bins 0 through floor(length/2). All buffers are packed and disjoint.
 *  @param dtype Float32 or Float64, shared by every buffer.
 *  @param input Real input rows, each with length samples.
 *  @param out_real Real spectrum rows, each with length/2+1 bins.
 *  @param out_imag Imaginary spectrum rows, each with length/2+1 bins.
 *  @param rows Number of rows. Zero rows are accepted with null buffers.
 *  @param length Positive number of samples per row.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_OVERFLOW,
 *          DATAMUNGE_NO_MEMORY or an error from the worker pool or plan cache.
 *  @par Example
 *  @code{.c}
 *  float input[] = {1, 2, 1, 0}, re[3], im[3];
 *  datamunge_nn_rdft_rows(DATAMUNGE_NN_FLOAT32, input, re, im, 1, 4);
 *  @endcode
 *  @see datamunge_nn_rdft_adjoint_rows() */
DATAMUNGE_C_API datamunge_status datamunge_nn_rdft_rows(
    datamunge_nn_DType dtype,
    const void*        input,
    void*              out_real,
    void*              out_imag,
    int64_t            rows,
    int64_t            length);

/** @brief Apply the real adjoint of the half-spectrum transform to packed buffers.
 *  Computes the real part of the unnormalized positive-exponent sum over the supplied
 *  bins. The imaginary parts of DC and, for even lengths, Nyquist are ignored.
 *  The output buffer must be disjoint from both inputs.
 *  @param dtype Float32 or Float64, shared by every buffer.
 *  @param real Input real spectrum rows, each with length/2+1 bins.
 *  @param imag Input imaginary spectrum rows, each with length/2+1 bins.
 *  @param output Real output rows, each with length samples.
 *  @param rows Number of rows. Zero rows are accepted with null buffers.
 *  @param length Positive number of output samples per row.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_OVERFLOW,
 *          DATAMUNGE_NO_MEMORY or an error from the worker pool or plan cache.
 *  @par Example
 *  @code{.c}
 *  float re[] = {4, 0, 0}, im[] = {0, 0, 0}, samples[4];
 *  datamunge_nn_rdft_adjoint_rows(DATAMUNGE_NN_FLOAT32, re, im, samples, 1, 4);
 *  @endcode
 *  @see datamunge_nn_rdft_rows() */
DATAMUNGE_C_API datamunge_status datamunge_nn_rdft_adjoint_rows(
    datamunge_nn_DType dtype,
    const void*        real,
    const void*        imag,
    void*              output,
    int64_t            rows,
    int64_t            length);

/** @brief Write DFT frequencies in cycles per unit of sample spacing.
 *  A full spectrum orders nonnegative bins before negative bins, with even-length Nyquist
 *  on the negative side. A half-spectrum always ends at the nonnegative bin floor(length/2).
 *  @param length Positive number of time samples.
 *  @param spacing Nonzero sample spacing.
 *  @param half True for a half-spectrum.
 *  @param out Caller buffer of length or length/2+1 doubles.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or DATAMUNGE_OVERFLOW.
 *  @par Example
 *  @code{.c}
 *  double hz[4];
 *  datamunge_nn_fft_frequencies(4, 1, false, hz); // {0, .25, -.5, -.25}
 *  @endcode
 *  @see datamunge_nn_dft_rows() */
DATAMUNGE_C_API datamunge_status
datamunge_nn_fft_frequencies(int64_t length, double spacing, bool half, double* out);

/** @brief Write weights that turn the real adjoint into the normalized inverse real DFT.
 *  The weight is 1/length for DC and even-length Nyquist and 2/length elsewhere.
 *  @param length Positive number of output samples.
 *  @param out Caller buffer of length/2+1 doubles.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or DATAMUNGE_OVERFLOW.
 *  @par Example
 *  @code{.c}
 *  double weights[3];
 *  datamunge_nn_irfft_weights(4, weights); // {.25, .5, .25}
 *  @endcode
 *  @see datamunge_nn_rdft_adjoint_rows() */
DATAMUNGE_C_API datamunge_status datamunge_nn_irfft_weights(int64_t length, double* out);

/** @brief Compute the minimum power of two at least as large as the requested length.
 *  @param length Requested length. Values at or below one yield one.
 *  @param out Receives the power of two, or is left untouched on error.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or DATAMUNGE_OVERFLOW.
 *  @par Example
 *  @code{.c}
 *  int64_t padded;
 *  datamunge_nn_next_power_of_two(5, &padded); // 8
 *  @endcode */
DATAMUNGE_C_API datamunge_status datamunge_nn_next_power_of_two(int64_t length, int64_t* out);

DATAMUNGE_C_END
#endif
