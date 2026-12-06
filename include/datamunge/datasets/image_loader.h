/** @file image_loader.h
 *  @brief Native random access to cached MNIST and CIFAR image splits.
 *
 *  C++: ImageLoader downloads the files when needed and adapts the native
 *  source to an iterator with owning ImageBatch results. */
#ifndef DATAMUNGE_DATASETS_IMAGE_LOADER_H
#define DATAMUNGE_DATASETS_IMAGE_LOADER_H

#include <datamunge/base/text.h>
#include <stdbool.h>

DATAMUNGE_C_BEGIN

/** @brief Supported image datasets. */
typedef enum datamunge_datasets_ImageDataset {
  DATAMUNGE_DATASETS_MNIST,         /**< Handwritten digit IDX files. */
  DATAMUNGE_DATASETS_FASHION_MNIST, /**< Grayscale apparel IDX files. */
  DATAMUNGE_DATASETS_CIFAR10,       /**< RGB batches with one label byte. */
  DATAMUNGE_DATASETS_CIFAR100       /**< RGB batches with coarse and fine labels. */
} datamunge_datasets_ImageDataset;

/** @brief Output order within a batch. */
typedef enum datamunge_datasets_ImageLayout {
  DATAMUNGE_DATASETS_IMAGE_NHWC, /**< Interleaved channels, rank four. */
  DATAMUNGE_DATASETS_IMAGE_NCHW, /**< Contiguous channel planes, rank four. */
  DATAMUNGE_DATASETS_IMAGE_FLAT  /**< Interleaved channels, rank two. */
} datamunge_datasets_ImageLayout;

/** @brief An immutable descriptor of one split's files, dimensions and labels. */
typedef struct datamunge_datasets_ImageSource datamunge_datasets_ImageSource;

/** @brief Dimensions of an image split. */
typedef struct datamunge_datasets_ImageInfo {
  int rows;     /**< Number of images on disk. */
  int height;   /**< Image height. */
  int width;    /**< Image width. */
  int channels; /**< Channels per pixel, one for IDX or three for CIFAR. */
  int features; /**< Values in a single image. */
} datamunge_datasets_ImageInfo;

/** @brief Settings for a call that reads examples. */
typedef struct datamunge_datasets_ImageReadOptions {
  datamunge_datasets_ImageLayout layout; /**< Pixel layout in the output buffer. */
  bool normalize;                      /**< Scale values to [0, 1] when true. */
  bool coarse;                         /**< Select coarse labels for CIFAR-100. */
  int limit;                           /**< Maximum accessible rows, or 0 for all. */
} datamunge_datasets_ImageReadOptions;

/** @brief Convert the dataset and split names to native selectors.
 *  @param dataset Exact name, mnist, fashion_mnist, cifar10 or cifar100.
 *  @param split Exact name, train or test.
 *  @param out_dataset Receives the dataset on success.
 *  @param train Receives true for train, false for test.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT. */
DATAMUNGE_C_API datamunge_status datamunge_datasets_image_source_select(
    datamunge_text dataset, datamunge_text split, datamunge_datasets_ImageDataset* out_dataset, bool* train);

/** @brief Parse the exact layout name nhwc, nchw or flat.
 *  @param name Borrowed name.
 *  @param out Receives the layout on success.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT. */
DATAMUNGE_C_API datamunge_status datamunge_datasets_image_layout(
    datamunge_text name, datamunge_datasets_ImageLayout* out);

/** @brief Describe an openable local image split. This reads the headers and the IDX labels.
 *  @param dataset Format of the cached files.
 *  @param train true for the training files, false for the test files.
 *  @param directory Directory with the unpacked files, in the platform's narrow path encoding.
 *  @param out Receives the owning descriptor on success.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_IO_ERROR,
 *          DATAMUNGE_RUNTIME_ERROR for invalid headers or sizes, or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code
 *  datamunge_datasets_ImageSource* source = NULL;
 *  if (datamunge_datasets_ImageSource_open(DATAMUNGE_DATASETS_MNIST, false, "mnist", &source)
 *      == DATAMUNGE_OK) {
 *    datamunge_datasets_ImageInfo info = datamunge_datasets_ImageSource_info(source);
 *    // info.height and info.width are 28 for MNIST.
 *    datamunge_datasets_ImageSource_free(source);
 *  }
 *  @endcode */
DATAMUNGE_C_API datamunge_status datamunge_datasets_ImageSource_open(
    datamunge_datasets_ImageDataset dataset, bool train, const char* directory, datamunge_datasets_ImageSource** out);

/** @brief Release the descriptor and its cached labels.
 *  @param source Owned source, or NULL. */
DATAMUNGE_C_API void datamunge_datasets_ImageSource_free(datamunge_datasets_ImageSource* source);

/** @brief Borrow the split dimensions.
 *  @param source Open source, or NULL.
 *  @return Dimensions by value, all zero for NULL. */
DATAMUNGE_C_API datamunge_datasets_ImageInfo datamunge_datasets_ImageSource_info(
    const datamunge_datasets_ImageSource* source);

/** @brief Borrow the class names of a dataset in label order.
 *  @param source Open source, or NULL.
 *  @param coarse Use CIFAR-100 superclasses when true.
 *  @param count Receives the number of names when non-NULL.
 *  @return Immutable names valid for the lifetime of the library, or NULL for no source. */
DATAMUNGE_C_API const char* const* datamunge_datasets_ImageSource_class_names(
    const datamunge_datasets_ImageSource* source, bool coarse, size_t* count);

/** @brief Read examples from independent file streams in the given index order.
 *
 *  A descriptor may be shared by concurrent reads. After an error the caller
 *  discards the output buffers, which may have been partially written.
 *  @param source Open image split.
 *  @param options Layout, numerical scaling, label selection and index limit.
 *  @param indices Borrowed array of zero-based split indices.
 *  @param count Number of examples to read.
 *  @param labels Output storage for count integers.
 *  @param pixels Output storage for count times the split's features doubles.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_OUT_OF_RANGE,
 *          DATAMUNGE_LENGTH_ERROR, DATAMUNGE_NO_MEMORY or DATAMUNGE_IO_ERROR. */
DATAMUNGE_C_API datamunge_status datamunge_datasets_ImageSource_read(
    const datamunge_datasets_ImageSource* source, datamunge_datasets_ImageReadOptions options,
    const int* indices, size_t count, int* labels, double* pixels);

/** @brief Value-type iteration state for an image split. */
typedef struct datamunge_datasets_ImageCursor {
  int rows;        /**< Rows on disk. */
  int limit;       /**< Example cap, zero for the entire split. */
  int batch_size;  /**< Positive batch size. */
  int seed;        /**< Reproducible shuffle seed. */
  int epoch;       /**< Current epoch. */
  int position;    /**< Next batch index. */
  bool drop_last;  /**< Skip a short final batch. */
  bool shuffle;    /**< Permute the example order in each epoch. */
} datamunge_datasets_ImageCursor;

/** @brief Optional compatibility permutation, called for nonempty shuffled epochs.
 *  @param order Array containing the identity order, to permute in place.
 *  @param count Number of examples.
 *  @param seed Current shuffle seed.
 *  @param epoch Current epoch.
 *  @return DATAMUNGE_OK or a callback failure status. */
typedef datamunge_status (*datamunge_datasets_ImageShuffle)(int* order, size_t count, int seed, int epoch);

/** @brief Initialize iteration over an open source, with batch size 32 and no shuffle.
 *  @param source Open split, or NULL for an empty split.
 *  @return New cursor starting at epoch zero and batch zero.
 *  @par Example
 *  @code
 *  datamunge_datasets_ImageCursor cursor = datamunge_datasets_ImageCursor_create(source);
 *  cursor.batch_size = 16;
 *  const int batches = datamunge_datasets_ImageCursor_num_batches(cursor);
 *  @endcode */
DATAMUNGE_C_API datamunge_datasets_ImageCursor datamunge_datasets_ImageCursor_create(
    const datamunge_datasets_ImageSource* source);

/** @brief Count examples after applying the cap.
 *  @param cursor Initialized iteration state.
 *  @return Effective number of examples. */
DATAMUNGE_C_API int datamunge_datasets_ImageCursor_size(datamunge_datasets_ImageCursor cursor);

/** @brief Count batches, honoring the last-batch policy.
 *  @param cursor Initialized iteration state.
 *  @return Number of batches, zero for a nonpositive batch size. */
DATAMUNGE_C_API int datamunge_datasets_ImageCursor_num_batches(datamunge_datasets_ImageCursor cursor);

/** @brief Fill indices in split order, or in a reproducibly shuffled epoch order.
 *  @param cursor Initialized iteration state.
 *  @param order Caller storage for ImageCursor_size() entries.
 *  @param shuffle Optional compatibility shuffle. NULL selects native MT19937-64
 *                 seeded from the seed and epoch, followed by Fisher-Yates swaps.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for missing storage, or a callback error. */
DATAMUNGE_C_API datamunge_status datamunge_datasets_ImageCursor_order(
    datamunge_datasets_ImageCursor cursor, int* order, datamunge_datasets_ImageShuffle shuffle);

/** @brief Locate a batch's half-open interval within the epoch order.
 *  @param cursor Initialized iteration state.
 *  @param batch Zero-based batch number.
 *  @param begin Receives the first index in the epoch order.
 *  @param end Receives the exclusive end index.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or DATAMUNGE_OUT_OF_RANGE. */
DATAMUNGE_C_API datamunge_status datamunge_datasets_ImageCursor_range(
    datamunge_datasets_ImageCursor cursor, int batch, size_t* begin, size_t* end);

/** @brief Return the next batch number and advance the cursor.
 *  @param cursor Mutable cursor.
 *  @param batch Receives the next batch number on success.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or DATAMUNGE_OUT_OF_RANGE when finished. */
DATAMUNGE_C_API datamunge_status datamunge_datasets_ImageCursor_next(
    datamunge_datasets_ImageCursor* cursor, int* batch);

/** @brief Advance the epoch and rewind the position. Rebuild the order before the next read.
 *  @param cursor Mutable cursor, or NULL. At the highest representable epoch, wrap to zero. */
DATAMUNGE_C_API void datamunge_datasets_ImageCursor_reset(datamunge_datasets_ImageCursor* cursor);

DATAMUNGE_C_END
#endif
