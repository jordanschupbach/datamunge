/** @file multilabel_data.h
 *  @brief Native COCO image and category-presence ingress. C++: multilabel_data.hpp. */
#ifndef DATAMUNGE_NN_MULTILABEL_DATA_H
#define DATAMUNGE_NN_MULTILABEL_DATA_H

#include <datamunge/base/text.h>
#include <datamunge/nn/binary.h>
#include <datamunge/nn/dtype.h>

DATAMUNGE_C_BEGIN

/** @brief Output geometry for one COCO128 image and its category targets. */
enum {
  DATAMUNGE_NN_MULTILABEL_SIDE = 64,    /**< Output image height and width. */
  DATAMUNGE_NN_MULTILABEL_CLASSES = 80, /**< Contiguous COCO128 classes. */
  DATAMUNGE_NN_MULTILABEL_PIXELS = 64 * 64 * 3 /**< Number of NHWC RGB samples per image. */
};

/** @brief Decode one observed image and independent OR-presence targets.
 *  The source file name is the zero-padded 12-digit image ID followed by .jpg.
 *  RGB or grayscale bytes are normalized and bilinearly resized to a
 *  64-pixel square. Grayscale expands to three equal channels.
 *  @param directory Borrowed image directory path.
 *  @param id Nonnegative original COCO image ID.
 *  @param categories Borrowed class IDs 0 through 79. Repetitions set the same bit.
 *  @param count Number of category records, which may be zero.
 *  @param rgb Output buffer for DATAMUNGE_NN_MULTILABEL_PIXELS interleaved floats.
 *  @param labels Disjoint output buffer for DATAMUNGE_NN_MULTILABEL_CLASSES floats.
 *  @return DATAMUNGE_OK or an argument, image decoding, allocation or I/O error.
 *  @par Example
 *  @code{.c}
 *  float rgb[DATAMUNGE_NN_MULTILABEL_PIXELS], labels[DATAMUNGE_NN_MULTILABEL_CLASSES];
 *  const int32_t classes[] = {0, 0, 2};
 *  datamunge_nn_multilabel_read_row("images", 9, classes, 3, rgb, labels);
 *  @endcode
 *  @par References
 *  - Lin et al. (2014), Microsoft COCO: Common Objects in Context, https://arxiv.org/abs/1405.0312.
 */
DATAMUNGE_C_API datamunge_status datamunge_nn_multilabel_read_row(
    const char* directory, int32_t id, const int32_t* categories, size_t count,
    float* rgb, float* labels);

/** @brief Check normalized RGB samples for a prepared multilabel batch.
 *  @param rgb Borrowed interleaved Float32 samples.
 *  @param samples Number of samples, which may be zero.
 *  @return DATAMUNGE_OK if every sample is in [0,1], including the endpoints.
 *  @par Example
 *  @code{.c}
 *  const float rgb[] = {0.0f, 0.5f, 1.0f};
 *  datamunge_nn_multilabel_validate_rgb(rgb, 3);
 *  @endcode */
DATAMUNGE_C_API datamunge_status datamunge_nn_multilabel_validate_rgb(const float* rgb, size_t samples);

/** @brief Validate packed binary labels and optionally compute class frequencies.
 *  An empty fitting batch gives weight 1 and prior 0.5 for every class.
 *  @param labels Contiguous row-major numeric or boolean matrix, borrowed.
 *  @param dtype Element representation.
 *  @param rows Number of fitting rows.
 *  @param classes Positive class count.
 *  @param weights Optional disjoint Float32 output of length classes for capped
 *                 positive-class weights clamp((rows-positive+1)/(positive+1),1,20).
 *  @param prior Optional disjoint Float32 output of length classes for the
 *               Laplace-smoothed frequencies (positive+1)/(rows+2).
 *  @param has_multiple Optional output which reports whether any row has two or more positive labels.
 *  @return DATAMUNGE_OK on success, DATAMUNGE_INVALID_ARGUMENT on invalid labels
 *          or geometry, or an allocation or extent error. Outputs change only on success.
 *  @par Example
 *  @code{.c}
 *  const int32_t labels[] = {1, 0, 1, 1};
 *  float prior[2];
 *  datamunge_nn_multilabel_summary(labels, DATAMUNGE_NN_INT32, 2, 2, NULL, prior, NULL);
 *  @endcode */
DATAMUNGE_C_API datamunge_status datamunge_nn_multilabel_summary(
    const void* labels, int dtype, size_t rows, size_t classes,
    float* weights, float* prior, bool* has_multiple);

/** @brief Own packed RGB, binary category labels and source IDs in aligned row order.
 *  @par Example
 *  @code{.c}
 *  datamunge_nn_MultilabelData batch = {0};
 *  datamunge_nn_MultilabelData_free(&batch);
 *  @endcode */
typedef struct datamunge_nn_MultilabelData {
  float* rgb;     /**< Row-major Float32[rows,64,64,3]. */
  float* labels;  /**< Row-major Float32[rows,80]. */
  int32_t* ids;   /**< Int32[rows] original COCO source IDs. */
  size_t rows;    /**< Number of aligned observations. */
} datamunge_nn_MultilabelData;

/** @brief Own the three disjoint subsets in a validated COCO128 teaching archive.
 *  @par Example
 *  @code{.c}
 *  datamunge_nn_MultilabelSplits splits = {0};
 *  datamunge_nn_MultilabelSplits_free(&splits);
 *  @endcode
 *  @see datamunge_nn_multilabel_load() */
typedef struct datamunge_nn_MultilabelSplits {
  datamunge_nn_MultilabelData fit;        /**< 80 fitting rows. */
  datamunge_nn_MultilabelData validation; /**< 24 validation rows. */
  datamunge_nn_MultilabelData test;       /**< 24 test rows. */
} datamunge_nn_MultilabelSplits;

/** @brief Release the arrays of a native owned batch and clear its fields.
 *  @param data Owned result, a zero-initialized empty batch, or NULL. */
DATAMUNGE_C_API void datamunge_nn_MultilabelData_free(datamunge_nn_MultilabelData* data);

/** @brief Release every split and clear its fields.
 *  @param splits Owned load result, a zero-initialized empty result, or NULL. */
DATAMUNGE_C_API void datamunge_nn_MultilabelSplits_free(datamunge_nn_MultilabelSplits* splits);

/** @brief Read the COCO128 NPZ and check split sizes, normalized RGB, binary labels and unique IDs.
 *  Each split must contain an observation with multiple positive categories.
 *  @param path Native path to multilabel.npz.
 *  @param source Optional UTF-8 display name used in file and archive diagnostics.
 *  @param out Receives owned results on success. Release with datamunge_nn_MultilabelSplits_free().
 *             Existing results must be released before reuse.
 *  @return DATAMUNGE_OK or a file, format, split, validation or allocation error. On error out is unchanged.
 *  @par Example
 *  @code{.c}
 *  datamunge_nn_MultilabelSplits splits = {0};
 *  if (datamunge_nn_multilabel_load(path, (datamunge_text){0}, &splits) == DATAMUNGE_OK)
 *    datamunge_nn_MultilabelSplits_free(&splits);
 *  @endcode */
DATAMUNGE_C_API datamunge_status datamunge_nn_multilabel_load(
    const datamunge_nn_PathChar* path, datamunge_text source, datamunge_nn_MultilabelSplits* out);

/** @brief Resolve nonnegative batch indices for the native gather and C++ autograd adapter.
 *  @param extent Nonnegative size of the leading batch axis.
 *  @param rows Requested row positions. Repetitions and empty selections are allowed.
 *  @param count Number of requested rows.
 *  @param out Receives count Int64 indices when supplied. NULL validates without writing.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT. Output is unchanged on error.
 *  @par Example
 *  @code{.c}
 *  const size_t rows[] = {2, 0, 2};
 *  int64_t indices[3];
 *  datamunge_nn_multilabel_resolve_rows(3, rows, 3, indices);
 *  @endcode */
DATAMUNGE_C_API datamunge_status datamunge_nn_multilabel_resolve_rows(
    int64_t extent, const size_t* rows, size_t count, int64_t* out);

/** @brief Copy selected image, presence-label and ID rows in the supplied order.
 *  @param batch Borrowed packed batch.
 *  @param rows Requested row positions. Repetitions and empty selections are allowed.
 *  @param count Number of requested rows.
 *  @param out Receives a distinct owned batch on success. Release it with
 *             datamunge_nn_MultilabelData_free(). Existing results must be released before reuse.
 *  @return DATAMUNGE_OK or an argument, extent or allocation error. On error out is unchanged.
 *  @par Example
 *  @code{.c}
 *  const size_t rows[] = {2, 0, 2};
 *  datamunge_nn_MultilabelData subset = {0};
 *  if (datamunge_nn_MultilabelData_rows(&splits.fit, rows, 3, &subset) == DATAMUNGE_OK)
 *    datamunge_nn_MultilabelData_free(&subset);
 *  @endcode */
DATAMUNGE_C_API datamunge_status datamunge_nn_MultilabelData_rows(
    const datamunge_nn_MultilabelData* batch, const size_t* rows, size_t count,
    datamunge_nn_MultilabelData* out);

DATAMUNGE_C_END
#endif
