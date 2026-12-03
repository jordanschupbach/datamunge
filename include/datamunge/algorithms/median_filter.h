/** @file median_filter.h
 *  @brief Square-window median filter for int images with clamped (replicated) borders,
 *         optional capture of every sample and pixel, an image comparison summary and a seeded
 *         salt-and-pepper demonstration.
 *
 *  C++: datamunge/algorithms/median_filter.hpp wraps this API (datamunge::algorithms::median_filter,
 *  median_filter_analyze, median_filter_trace, median_filter_compare, median_filter_demo).
 *  Images are row-major rows x cols arrays. The median is the element of rank w/2 of the
 *  (2r+1)^2 window (selected by this library's quickselect; comparisons counts its calls).
 */
#ifndef DATAMUNGE_ALGORITHMS_MEDIAN_FILTER_H
#define DATAMUNGE_ALGORITHMS_MEDIAN_FILTER_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Work counters (C++: MedianFilterWork). */
typedef struct datamunge_algorithms_MedianFilterWork {
  size_t pixels;      /**< Output medians. */
  size_t samples;     /**< Window samples read. */
  size_t comparisons; /**< Selection comparisons. */
} datamunge_algorithms_MedianFilterWork;

/** @brief Filtered image. Release with datamunge_algorithms_MedianFilterAnalysis_free(). */
typedef struct datamunge_algorithms_MedianFilterAnalysis {
  int* image;                                 /**< rows x cols output (library-allocated). */
  size_t rows;                                /**< Rows. */
  size_t cols;                                /**< Columns. */
  datamunge_algorithms_MedianFilterWork work; /**< Work. */
} datamunge_algorithms_MedianFilterAnalysis;

/** @brief One window sample (C++: MedianFilterSample). */
typedef struct datamunge_algorithms_MedianFilterSample {
  size_t output_row; /**< Output row. */
  size_t output_col; /**< Output column. */
  size_t source_row; /**< Clamped input row. */
  size_t source_col; /**< Clamped input column. */
  int value;         /**< Value read. */
} datamunge_algorithms_MedianFilterSample;

/** @brief One output pixel (C++: MedianFilterPixel). */
typedef struct datamunge_algorithms_MedianFilterPixel {
  size_t row;   /**< Row. */
  size_t col;   /**< Column. */
  size_t first; /**< First sample record. */
  size_t count; /**< (2r+1)^2. */
  int median;   /**< Median written. */
} datamunge_algorithms_MedianFilterPixel;

/** @brief Complete record. Release with datamunge_algorithms_MedianFilterTrace_free(). */
typedef struct datamunge_algorithms_MedianFilterTrace {
  int* input;                                         /**< Copy of the image (rows x cols). */
  int radius;                                         /**< Radius. */
  datamunge_algorithms_MedianFilterAnalysis analysis; /**< Output and work. */
  datamunge_algorithms_MedianFilterSample* samples;   /**< Samples. */
  size_t sample_count;                                /**< Number of samples. */
  datamunge_algorithms_MedianFilterPixel* pixels;     /**< Pixels in row-major order. */
  size_t pixel_count;                                 /**< Number of pixels. */
  size_t captured_entries;                            /**< 3P + P(2r+1)^2. */
} datamunge_algorithms_MedianFilterTrace;

/** @brief Candidate-versus-reference summary (C++: MedianFilterImageSummary). */
typedef struct datamunge_algorithms_MedianFilterImageSummary {
  size_t pixels;                   /**< Cells. */
  size_t changed;                  /**< Cells differing from the reference. */
  size_t extremes;                 /**< Candidate cells equal to 0 or 255. */
  double mean_absolute_error;      /**< Mean |difference| (0 when empty). */
  uint64_t maximum_absolute_error; /**< Largest |difference|. */
} datamunge_algorithms_MedianFilterImageSummary;

/** @brief Seeded salt-and-pepper demonstration. Release with datamunge_algorithms_MedianFilterDemo_free(). */
typedef struct datamunge_algorithms_MedianFilterDemo {
  int* clean;                                               /**< 40 x 40 step image (60 | 200). */
  int* noisy;                                               /**< Corrupted copy (seed 7, rate 0.15). */
  datamunge_algorithms_MedianFilterAnalysis filtered;       /**< Radius-1 output. */
  datamunge_algorithms_MedianFilterImageSummary noisy_summary;    /**< noisy vs clean. */
  datamunge_algorithms_MedianFilterImageSummary filtered_summary; /**< filtered vs clean. */
  size_t corruptions;                                       /**< Corrupted cells. */
} datamunge_algorithms_MedianFilterDemo;

/** @brief Median-filters an image.
 *  @param image rows x cols values.
 *  @param rows Rows.
 *  @param cols Columns.
 *  @param radius Window radius (>= 0).
 *  @param out Receives the analysis (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("median-filter negative radius");
 *          DATAMUNGE_LENGTH_ERROR ("median-filter geometry", "median-filter window geometry");
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_median_filter_analyze(const int* image, size_t rows, size_t cols,
                                                                            int radius,
                                                                            datamunge_algorithms_MedianFilterAnalysis* out);

/** @brief Median filter with capture.
 *  @param image rows x cols values.
 *  @param rows Rows.
 *  @param cols Columns.
 *  @param radius Window radius.
 *  @param max_entries Logical quota, 0 for none.
 *  @param out Receives the trace (zeroed on failure).
 *  @return As analyze(); DATAMUNGE_LENGTH_ERROR ("median-filter complete capture quota"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_median_filter_trace(const int* image, size_t rows, size_t cols,
                                                                          int radius, size_t max_entries,
                                                                          datamunge_algorithms_MedianFilterTrace* out);

/** @brief Compares a candidate with a reference image of the same shape.
 *  @param reference Reference values.
 *  @param reference_rows Reference rows.
 *  @param reference_cols Reference columns.
 *  @param candidate Candidate values.
 *  @param candidate_rows Candidate rows.
 *  @param candidate_cols Candidate columns.
 *  @param out Receives the summary.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("median-filter comparison shape"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_median_filter_compare(
    const int* reference, size_t reference_rows, size_t reference_cols, const int* candidate, size_t candidate_rows,
    size_t candidate_cols, datamunge_algorithms_MedianFilterImageSummary* out);

/** @brief Builds the demonstration (draws from MT19937-64 seed 7 via datamunge_random_uniform()).
 *  @param out Receives the demo (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_median_filter_demo(datamunge_algorithms_MedianFilterDemo* out);

/** @brief Releases members and zeroes (NULL ignored). @param p The analysis. */
DATAMUNGE_C_API void datamunge_algorithms_MedianFilterAnalysis_free(datamunge_algorithms_MedianFilterAnalysis* p);
/** @brief Releases members and zeroes (NULL ignored). @param p The trace. */
DATAMUNGE_C_API void datamunge_algorithms_MedianFilterTrace_free(datamunge_algorithms_MedianFilterTrace* p);
/** @brief Releases members and zeroes (NULL ignored). @param p The demo. */
DATAMUNGE_C_API void datamunge_algorithms_MedianFilterDemo_free(datamunge_algorithms_MedianFilterDemo* p);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_MEDIAN_FILTER_H */
