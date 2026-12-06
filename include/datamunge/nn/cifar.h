/** @file cifar.h
 *  @brief Checked decoding of raw CIFAR binary batches. C++: cifar.hpp. */
#ifndef DATAMUNGE_NN_CIFAR_H
#define DATAMUNGE_NN_CIFAR_H

#include <datamunge/nn/binary.h>

DATAMUNGE_C_BEGIN

/** @brief Supported CIFAR binary record formats. */
typedef enum datamunge_nn_Cifar {
  DATAMUNGE_NN_CIFAR_10, /**< Fine label followed by the three channel planes. */
  DATAMUNGE_NN_CIFAR_100 /**< Coarse label, fine label and then the three channel planes. */
} datamunge_nn_Cifar;

/** @brief Borrowed complete file of raw CIFAR records. */
typedef struct datamunge_nn_CifarFile {
  const uint8_t* data; /**< Beginning of the file bytes. */
  size_t size;        /**< Complete byte count, including labels. */
} datamunge_nn_CifarFile;

/** @brief Writable output arrays borrowed by the decoder. */
typedef struct datamunge_nn_CifarDataset {
  int32_t* images;        /**< Row-major NHWC images, with 3072 values per record. */
  int32_t* labels;        /**< One fine label per record. */
  int32_t* coarse_labels; /**< One coarse label per record for CIFAR-100. */
} datamunge_nn_CifarDataset;

/** @brief Supply final buffers once all records in all files have been validated.
 *  @param context Caller state.
 *  @param count Total records, in file order.
 *  @param kind DATAMUNGE_NN_CIFAR_10 or DATAMUNGE_NN_CIFAR_100.
 *  @param out Receives writable buffers disjoint from each other and the source.
 *  @return DATAMUNGE_OK or an error to stop decoding. */
typedef datamunge_status (*datamunge_nn_CifarBuffer)(
    void* context, size_t count, datamunge_nn_Cifar kind, datamunge_nn_CifarDataset* out);

/** @brief Verify lengths and labels, then decode raw Int32 images directly into NHWC storage.
 *  All supplied files must contain at least one whole record. Pixel bytes are
 *  widened from [0, 255]. Allocation is deferred to the output callback.
 *  @param files Borrowed record batches in output order.
 *  @param file_count Positive number of batches.
 *  @param kind A datamunge_nn_Cifar format code.
 *  @param buffer Callback providing output storage.
 *  @param context State passed to the callback.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, or an allocation callback error.
 *  @par Example
 *  @code{.c}
 *  uint8_t record[3073] = {7};
 *  const datamunge_nn_CifarFile file = {record, sizeof record};
 *  datamunge_nn_cifar_parse(&file, 1, DATAMUNGE_NN_CIFAR_10, supply_buffers, context);
 *  @endcode
 *  @par Reference
 *  Krizhevsky, Nair and Hinton, https://www.cs.toronto.edu/~kriz/cifar.html .
 *  @see datamunge_nn_cifar_load() */
DATAMUNGE_C_API datamunge_status datamunge_nn_cifar_parse(
    const datamunge_nn_CifarFile* files, size_t file_count, int kind, datamunge_nn_CifarBuffer buffer, void* context);

/** @brief Read each binary batch with a 512 MiB limit and decode in path order.
 *  The files are fully read before their record structure is validated.
 *  @param paths NUL-terminated native file paths.
 *  @param path_count Positive number of paths.
 *  @param kind A datamunge_nn_Cifar format code.
 *  @param buffer Callback providing output storage.
 *  @param context State passed to the callback.
 *  @param failed_path Optional output for the index of a failed read. Holds SIZE_MAX otherwise.
 *  @return DATAMUNGE_OK or an I/O, allocation, argument or callback error.
 *  @par Example
 *  @code{.c}
 *  size_t failed_path;
 *  datamunge_nn_cifar_load(paths, 1, DATAMUNGE_NN_CIFAR_10, supply_buffers, context, &failed_path);
 *  @endcode
 *  @see datamunge_nn_cifar_parse() */
DATAMUNGE_C_API datamunge_status datamunge_nn_cifar_load(
    const datamunge_nn_PathChar* const* paths, size_t path_count, int kind,
    datamunge_nn_CifarBuffer buffer, void* context, size_t* failed_path);

DATAMUNGE_C_END
#endif
