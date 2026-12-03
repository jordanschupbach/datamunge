/** @file jpeg.h
 *  @brief Baseline and progressive JPEG decoding (ITU T.81, Huffman-coded, 8-bit), bit-identical
 *         to libjpeg-turbo / TensorFlow where the standard leaves freedom, plus EXIF orientation.
 *
 *  C++: datamunge/image/jpeg.hpp wraps this API (decode_jpeg, jpeg_info, read_jpeg, ...).
 */
#ifndef DATAMUNGE_IMAGE_JPEG_H
#define DATAMUNGE_IMAGE_JPEG_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Inverse DCT arithmetic (C++ JpegDctMethod). */
typedef enum datamunge_image_JpegDctMethod {
  DATAMUNGE_IMAGE_JPEGDCTMETHOD_INTEGER_FAST = 0,    /**< libjpeg "ifast". */
  DATAMUNGE_IMAGE_JPEGDCTMETHOD_INTEGER_ACCURATE = 1 /**< libjpeg "islow". */
} datamunge_image_JpegDctMethod;

/** @brief Stored color space (C++ JpegColorSpace). */
typedef enum datamunge_image_JpegColorSpace {
  DATAMUNGE_IMAGE_JPEGCOLORSPACE_GRAYSCALE = 0, /**< One component. */
  DATAMUNGE_IMAGE_JPEGCOLORSPACE_YCBCR = 1,     /**< Luma/chroma. */
  DATAMUNGE_IMAGE_JPEGCOLORSPACE_RGB = 2,       /**< Untransformed RGB. */
  DATAMUNGE_IMAGE_JPEGCOLORSPACE_CMYK = 3,      /**< Four-component CMYK. */
  DATAMUNGE_IMAGE_JPEGCOLORSPACE_YCCK = 4       /**< Transformed CMYK. */
} datamunge_image_JpegColorSpace;

/** @brief Decoding options (C++ defaults: 0, IntegerFast, true). */
typedef struct datamunge_image_JpegDecodeOptions {
  int channels;                            /**< 0 (natural), 1 or 3. */
  datamunge_image_JpegDctMethod dct_method; /**< IDCT arithmetic. */
  bool fancy_upsampling;                   /**< libjpeg triangle-filter chroma upsampling. */
} datamunge_image_JpegDecodeOptions;

/** @brief Header facts (C++ JpegInfo; sampling arrays hold @c components entries). */
typedef struct datamunge_image_JpegInfo {
  int width;                                /**< Image width. */
  int height;                               /**< Image height. */
  int components;                           /**< 1, 3 or 4. */
  bool progressive;                         /**< SOF2. */
  datamunge_image_JpegColorSpace color_space; /**< Inferred color space. */
  int h_sampling[4];                        /**< Horizontal sampling factors. */
  int v_sampling[4];                        /**< Vertical sampling factors. */
  int restart_interval;                     /**< Last DRI value. */
  bool jfif;                                /**< APP0 JFIF present. */
  bool adobe;                               /**< APP14 Adobe present. */
  int adobe_transform;                      /**< Adobe transform, -1 when absent. */
  int orientation;                          /**< EXIF orientation 1..8 (1 when absent). */
} datamunge_image_JpegInfo;

/** @brief True when @p data starts with FF D8 FF. */
DATAMUNGE_C_API bool datamunge_image_is_jpeg(const uint8_t* data, size_t size);

/** @brief Parses the header up to the first scan.
 *  @return DATAMUNGE_OK or DATAMUNGE_RUNTIME_ERROR ("decode_jpeg: ..."). */
DATAMUNGE_C_API datamunge_status datamunge_image_jpeg_info(const uint8_t* data, size_t size,
                                                           datamunge_image_JpegInfo* out);

/** @brief Decodes a complete JPEG.
 *  @param options NULL for defaults.  @param info If non-NULL, receives the header once the
 *         whole stream decoded (also when rendering then fails); otherwise left untouched.
 *  @param pixels Receives width x height x channels bytes (datamunge_alloc(); release with
 *         datamunge_free()).  @param width,height,channels Receive the image geometry.
 *  @return DATAMUNGE_OK; DATAMUNGE_RUNTIME_ERROR ("decode_jpeg: ..."); DATAMUNGE_INVALID_ARGUMENT
 *          ("decode_jpeg: channels must be 0, 1 or 3"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_image_decode_jpeg(const uint8_t* data, size_t size,
                                                             const datamunge_image_JpegDecodeOptions* options,
                                                             datamunge_image_JpegInfo* info, uint8_t** pixels,
                                                             int* width, int* height, int* channels);

/** @brief Reads a whole file (@p who names the caller in the "<who>: cannot open <path>" error).
 *  @param bytes Receives the contents (datamunge_alloc()).  @param size Receives their length.
 *  @return DATAMUNGE_OK, DATAMUNGE_RUNTIME_ERROR (cannot open), DATAMUNGE_IO_ERROR (read failure;
 *          errno is left set to its cause) or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_image_jpeg_read_file(const char* path, const char* who, uint8_t** bytes,
                                                                size_t* size);

/** @brief Applies EXIF orientation @p orientation (1..8) to a @p width x @p height image of
 *         @p channels bytes per pixel into @p dst (height x width when orientation >= 5).
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("apply_exif_orientation: orientation must
 *          be 1..8"). */
DATAMUNGE_C_API datamunge_status datamunge_image_apply_exif_orientation(const uint8_t* src, int width, int height,
                                                                        int channels, int orientation, uint8_t* dst);

DATAMUNGE_C_END

#endif /* DATAMUNGE_IMAGE_JPEG_H */
