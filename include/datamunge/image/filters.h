/** @file filters.h
 *  @brief Convolution filters (box, Gaussian, sharpen), Sobel edges, brightness, contrast and
 *         binary threshold of 8-bit images stored as (data, width, height, mode) buffers.
 *
 *  Kernels are square, odd-sized and row-major (kernel[ky * size + kx]). Destination buffers
 *  are caller-allocated: width * height * mode bytes for filters that keep the source mode,
 *  width * height bytes for the Grayscale results (sobel_edges, threshold). Pixels are read and
 *  written with image.h get/set_pixel (an unknown mode fails with DATAMUNGE_LOGIC_ERROR).
 *
 *  C++: datamunge/image/filters.hpp (box_kernel, convolve, sobel_edges, ...) wraps this API
 *  inline.
 */
#ifndef DATAMUNGE_IMAGE_FILTERS_H
#define DATAMUNGE_IMAGE_FILTERS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/image/color.h>
#include <datamunge/image/image.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Writes the size x size box kernel (every weight 1 / (size * size)) into @p out.
 *  @param size Odd positive side length.  @param out Receives size * size weights.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("box_kernel: size must be a positive odd
 *          number"). */
DATAMUNGE_C_API datamunge_status datamunge_image_box_kernel(int size, double* out);

/** @brief Side length 2 * max(1, ceil(3 sigma)) + 1 of the Gaussian kernel of @p sigma.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("gaussian_kernel: sigma must be
 *          positive"). */
DATAMUNGE_C_API datamunge_status datamunge_image_gaussian_kernel_size(double sigma, int* size);

/** @brief Writes the normalized (sums to 1) 2D Gaussian kernel of @p sigma into @p out.
 *  @param sigma Standard deviation.  @param out Receives size * size weights (see
 *         datamunge_image_gaussian_kernel_size()).
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("gaussian_kernel: sigma must be
 *          positive"). */
DATAMUNGE_C_API datamunge_status datamunge_image_gaussian_kernel(double sigma, double* out);

/** @brief Convolves every stored channel of @p src with @p kernel (edge-replicate border) into
 *         @p dst (same mode); each sum is rounded with lround and clamped to [0, 255].
 *
 *  The channels are the first `mode` fields of the expanded pixel (r, g, b, a), so a
 *  GrayscaleAlpha image filters grey and keeps its alpha.
 *  @param src Source.  @param kernel Square odd-sized kernel.  @param kernel_size Its length.
 *  @param dst Receives width * height * mode bytes.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("convolve: kernel must be a square odd-sized
 *          matrix") or a get_pixel error. */
DATAMUNGE_C_API datamunge_status datamunge_image_convolve(datamunge_image_ImageRef src, const double* kernel,
                                                          size_t kernel_size, uint8_t* dst);

/** @brief Box blur: convolve() with the box kernel of side 2 * radius + 1.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("box_kernel: size must be a positive odd
 *          number"), DATAMUNGE_NO_MEMORY or a convolve() error. */
DATAMUNGE_C_API datamunge_status datamunge_image_box_blur(datamunge_image_ImageRef src, int radius, uint8_t* dst);

/** @brief Gaussian blur: convolve() with the Gaussian kernel of @p sigma.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("gaussian_kernel: sigma must be positive"),
 *          DATAMUNGE_NO_MEMORY or a convolve() error. */
DATAMUNGE_C_API datamunge_status datamunge_image_gaussian_blur(datamunge_image_ImageRef src, double sigma,
                                                               uint8_t* dst);

/** @brief Unsharp mask: convolve() with the 3 x 3 kernel {0, -a, 0, -a, 1 + 4a, -a, 0, -a, 0}.
 *  @return DATAMUNGE_OK or a convolve() error. */
DATAMUNGE_C_API datamunge_status datamunge_image_sharpen(datamunge_image_ImageRef src, double amount,
                                                         uint8_t* dst);

/** @brief Sobel gradient magnitude of the grayscale of @p src (edge-replicate border), rounded
 *         and clamped to [0, 255], into the Grayscale buffer @p dst (width * height bytes).
 *  @return DATAMUNGE_OK, DATAMUNGE_NO_MEMORY or a get_pixel error. */
DATAMUNGE_C_API datamunge_status datamunge_image_sobel_edges(datamunge_image_ImageRef src, uint8_t* dst);

/** @brief Adds @p delta to r, g and b (clamped to [0, 255]; alpha kept) into @p dst (same mode).
 *  @return DATAMUNGE_OK or a get_pixel error. */
DATAMUNGE_C_API datamunge_status datamunge_image_adjust_brightness(datamunge_image_ImageRef src, int delta,
                                                                   uint8_t* dst);

/** @brief Maps r, g and b to lround((v - 128) factor + 128) clamped to [0, 255] (alpha kept)
 *         into @p dst (same mode).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("adjust_contrast: factor must be
 *          non-negative") or a get_pixel error. */
DATAMUNGE_C_API datamunge_status datamunge_image_adjust_contrast(datamunge_image_ImageRef src, double factor,
                                                                 uint8_t* dst);

/** @brief Binary threshold: 255 where the luma of @p src is >= @p level, else 0, into the
 *         Grayscale buffer @p dst (width * height bytes).
 *  @return DATAMUNGE_OK, DATAMUNGE_NO_MEMORY or a get_pixel error. */
DATAMUNGE_C_API datamunge_status datamunge_image_threshold(datamunge_image_ImageRef src, uint8_t level,
                                                           uint8_t* dst);

DATAMUNGE_C_END

#endif /* DATAMUNGE_IMAGE_FILTERS_H */
