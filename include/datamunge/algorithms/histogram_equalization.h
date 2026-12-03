/** @file histogram_equalization.h
 *  @brief Global grayscale histogram equalization (discrete CDF-min mapping over levels 0..255)
 *         with its tables and work counters.
 *
 *  Images are given as row pointers plus row lengths, so ragged input is diagnosed here; values
 *  are clamped to 0..255 before counting and mapping.
 *
 *  C++: datamunge/algorithms/histogram_equalization.hpp wraps this API.
 *
 *  Reference: R. C. Gonzalez and R. E. Woods, Digital Image Processing, section 3.3.1.
 */
#ifndef DATAMUNGE_ALGORITHMS_HISTOGRAM_EQUALIZATION_H
#define DATAMUNGE_ALGORITHMS_HISTOGRAM_EQUALIZATION_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Caps (zero disables). C++ defaults are 1000000 each. */
typedef struct datamunge_algorithms_EqualizationOptions {
  size_t max_rows;   /**< Row cap. */
  size_t max_pixels; /**< rows * columns cap. */
} datamunge_algorithms_EqualizationOptions;

/** @brief Work counters. */
typedef struct datamunge_algorithms_EqualizationWork {
  size_t histogram_pixels; /**< Pixels counted into the histogram. */
  size_t clamped_pixels;   /**< Pixels outside 0..255. */
  size_t cdf_bins;         /**< Cumulative bins (256). */
  size_t mapping_bins;     /**< Mapping entries (256). */
  size_t output_pixels;    /**< Pixels mapped. */
} datamunge_algorithms_EqualizationWork;

/** @brief Equalized image and tables. Release with datamunge_algorithms_EqualizationTrace_free(). */
typedef struct datamunge_algorithms_EqualizationTrace {
  int* image;                     /**< rows * columns mapped values, row-major (NULL when empty). */
  size_t histogram[256];          /**< Input counts after clamping. */
  size_t cdf[256];                /**< Inclusive cumulative counts. */
  int mapping[256];               /**< Lookup table per level. */
  size_t output_histogram[256];   /**< Counts of the mapped pixels. */
  size_t rows;                    /**< Row count. */
  size_t columns;                 /**< Column count (0 when there are no rows). */
  size_t pixels;                  /**< rows * columns. */
  size_t cdf_min;                 /**< First nonzero CDF count (0 for no pixels). */
  int identity_mapping;           /**< Nonzero for empty or single-level input. */
  datamunge_algorithms_EqualizationWork work; /**< Work counters. */
} datamunge_algorithms_EqualizationTrace;

/** @brief Checks rows * columns against overflow and the caps.
 *  @param rows Row count.
 *  @param columns Column count.
 *  @param options Caps.
 *  @param pixels Receives rows * columns.
 *  @return DATAMUNGE_LENGTH_ERROR ("equalization pixel count overflow", "equalization complete
 *          input limit"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_equalization_dimensions(
    size_t rows, size_t columns, datamunge_algorithms_EqualizationOptions options, size_t* pixels);

/** @brief Checks that all rows have the first row's length, then the dimensions.
 *  @param row_sizes Row lengths.
 *  @param row_count Number of rows.
 *  @param options Caps.
 *  @param pixels Receives rows * columns.
 *  @return DATAMUNGE_INVALID_ARGUMENT ("equalization requires rectangular rows"); as
 *          datamunge_algorithms_equalization_dimensions(). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_equalization_geometry(
    const size_t* row_sizes, size_t row_count, datamunge_algorithms_EqualizationOptions options, size_t* pixels);

/** @brief Equalizes an image.
 *  @param rows Row pointers.
 *  @param row_sizes Row lengths.
 *  @param row_count Number of rows.
 *  @param options Caps.
 *  @param out Receives the trace (zeroed first).
 *  @return As datamunge_algorithms_equalization_geometry(); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_histogram_equalize_trace(
    const int* const* rows, const size_t* row_sizes, size_t row_count, datamunge_algorithms_EqualizationOptions options,
    datamunge_algorithms_EqualizationTrace* out);

/** @brief Releases a trace's image (accepts NULL) and zeroes it.
 *  @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_EqualizationTrace_free(datamunge_algorithms_EqualizationTrace* trace);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_HISTOGRAM_EQUALIZATION_H */
