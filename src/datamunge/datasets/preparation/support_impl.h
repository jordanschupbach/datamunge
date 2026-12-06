/** @file support_impl.h
 *  @brief Native byte I/O and token parsing shared by preparation entry points. */
#ifndef DATAMUNGE_DATASETS_PREPARATION_SUPPORT_IMPL_H
#define DATAMUNGE_DATASETS_PREPARATION_SUPPORT_IMPL_H

#include <datamunge/nn/io.h>
#include "../assets_impl.h"

DATAMUNGE_C_BEGIN

/** @brief Resolve a narrow path relative to a preparation root, allowing absolute input.
 *  @param root Preparation directory.
 *  @param leaf Child path, or an absolute path to use directly.
 *  @param out Receives an allocated path.
 *  @return DATAMUNGE_OK or an allocation error. */
datamunge_status datamunge_datasets_prepare_path(const char* root, const char* leaf, char** out);

/** @brief Read a complete binary source file through the native cache path.
 *  @param root Preparation directory.
 *  @param leaf File name or absolute path.
 *  @param out Receives owned bytes, released with datamunge_free().
 *  @param size Receives the number of archive bytes.
 *  @return DATAMUNGE_OK or a size, I/O or allocation error. */
datamunge_status datamunge_datasets_prepare_bytes(
    const char* root, const char* leaf, uint8_t** out, size_t* size);

/** @brief Read a complete NUL-free metadata file and append a terminator.
 *  @param root Preparation directory.
 *  @param leaf File name or absolute path.
 *  @param out Receives owned, writable, NUL-terminated text.
 *  @return DATAMUNGE_OK or a layout, I/O or allocation error. */
datamunge_status datamunge_datasets_prepare_text(const char* root, const char* leaf, char** out);

/** @brief Split off one line in place, or return NULL at the end. */
char* datamunge_datasets_prepare_line(char** text);
/** @brief Split off one whitespace-delimited token in place, or return NULL at the end. */
char* datamunge_datasets_prepare_token(char** text);

/** @brief Read one signed Int32 token and advance the cursor. */
bool datamunge_datasets_prepare_int32(char** text, int32_t* result);

/** @brief Encode and atomically publish an NPZ output within the preparation cache.
 *  @param root Preparation directory.
 *  @param leaf Archive basename or absolute output path.
 *  @param arrays Ordered NPZ records with borrowed data.
 *  @param count Number of records.
 *  @return DATAMUNGE_OK or an encoding, allocation or filesystem error. */
datamunge_status datamunge_datasets_prepare_npz(
    const char* root, const char* leaf, const datamunge_nn_NpyArray* arrays, size_t count);

/** @brief Bilinearly resize interleaved image bytes to a square Float32 tensor.
 *  @param pixels Borrowed input pixels in native channel order.
 *  @param width Number of input columns.
 *  @param height Number of input rows.
 *  @param channels One to four channels per input and output pixel.
 *  @param side Positive output height and width.
 *  @param scale_before Whether to divide by 255 before interpolation.
 *  @param output Caller-owned output, with space for side * side * channels floats.
 *  @return DATAMUNGE_OK or an image, extent or allocation error. */
datamunge_status datamunge_datasets_prepare_resize(
    const uint8_t* pixels, int width, int height, int channels, int side, bool scale_before, float* output);

DATAMUNGE_C_END
#endif
