/** @file ordered_dither.h
 *  @brief 4x4 Bayer ordered dithering with work counters, pixel traces and cell plots.
 *
 *  C++: datamunge/algorithms/ordered_dither.hpp wraps this API (bayer4_rank, bayer4_threshold,
 *  ordered_dither, ordered_dither_work, ordered_dither_trace, ordered_dither_image_plot).
 *  Images are ragged row lists (one strided vector view per row) that must be rectangular.
 *
 *  Reference: B. E. Bayer (1973), An optimum method for two-level rendition of continuous-tone
 *  pictures.
 */
#ifndef DATAMUNGE_ALGORITHMS_ORDERED_DITHER_H
#define DATAMUNGE_ALGORITHMS_ORDERED_DITHER_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/view.h>
#include <datamunge/plot/plot.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Counters and tone sums of one dithering run (C++ OrderedDitherWork). */
typedef struct datamunge_algorithms_OrderedDitherWork {
  size_t rows;            /**< Row count. */
  size_t cols;            /**< Common row width (0 for no rows). */
  size_t pixels;          /**< rows * cols. */
  size_t white;           /**< Number of 255 outputs. */
  size_t black;           /**< Number of 0 outputs. */
  long double input_sum;  /**< Sum of the input intensities. */
  long double output_sum; /**< Sum of the outputs. */
} datamunge_algorithms_OrderedDitherWork;

/** @brief Binary output and work (C++ OrderedDitherResult). Release with
 *         datamunge_algorithms_OrderedDitherResult_free(). */
typedef struct datamunge_algorithms_OrderedDitherResult {
  int* output;                                 /**< rows * cols row-major 0/255 values (NULL when empty). */
  datamunge_algorithms_OrderedDitherWork work; /**< Counters; work.rows/cols give the shape. */
} datamunge_algorithms_OrderedDitherResult;

/** @brief One pixel decision (C++ OrderedDitherPixel). */
typedef struct datamunge_algorithms_OrderedDitherPixel {
  size_t row;       /**< Zero-based row. */
  size_t col;       /**< Zero-based column. */
  int rank;         /**< Tiled Bayer rank 0..15. */
  double input;     /**< Input intensity. */
  double threshold; /**< (rank + .5) / 16 * 255. */
  int output;       /**< input > threshold ? 255 : 0. */
} datamunge_algorithms_OrderedDitherPixel;

/** @brief Result plus every pixel decision (C++ OrderedDitherTrace without the input copy).
 *         Release with datamunge_algorithms_OrderedDitherTrace_free(). */
typedef struct datamunge_algorithms_OrderedDitherTrace {
  datamunge_algorithms_OrderedDitherResult result; /**< Output and work. */
  datamunge_algorithms_OrderedDitherPixel* steps;  /**< Row-major decisions (NULL when empty). */
  size_t step_count;                               /**< Number of decisions. */
  size_t captured_entries;                         /**< 2 + 3 * pixels. */
} datamunge_algorithms_OrderedDitherTrace;

/** @brief Bayer 4x4 rank of a pixel (row and column taken modulo 4). */
DATAMUNGE_C_API int datamunge_algorithms_bayer4_rank(size_t row, size_t col);

/** @brief Midpoint threshold (rank + .5) / 16 * 255 of a pixel. */
DATAMUNGE_C_API double datamunge_algorithms_bayer4_threshold(size_t row, size_t col);

/** @brief Dithers a rectangular finite intensity grid.
 *  @param image One view per row.  @param rows Number of rows.
 *  @param out Receives output and work (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("ordered dither: rectangular grid required",
 *          "ordered dither: finite intensities required"); DATAMUNGE_LENGTH_ERROR ("ordered dither:
 *          cell geometry"); DATAMUNGE_OVERFLOW ("ordered dither: diagnostic sum");
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_ordered_dither_work(
    const datamunge_cvec_f64* image, size_t rows, datamunge_algorithms_OrderedDitherResult* out);

/** @brief Releases a result and zeroes it (NULL is ignored). */
DATAMUNGE_C_API void datamunge_algorithms_OrderedDitherResult_free(datamunge_algorithms_OrderedDitherResult* r);

/** @brief Dithers and records every pixel decision.
 *  @param image One view per row.  @param rows Number of rows.
 *  @param max_entries Capture quota on 2 + 3 * pixels; zero disables it.
 *  @param out Receives the trace (zeroed on failure).
 *  @return As datamunge_algorithms_ordered_dither_work(), plus DATAMUNGE_LENGTH_ERROR ("ordered
 *          dither: trace geometry", "ordered dither: complete capture quota"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_ordered_dither_trace(
    const datamunge_cvec_f64* image, size_t rows, size_t max_entries, datamunge_algorithms_OrderedDitherTrace* out);

/** @brief Releases a trace and zeroes it (NULL is ignored). */
DATAMUNGE_C_API void datamunge_algorithms_OrderedDitherTrace_free(datamunge_algorithms_OrderedDitherTrace* t);

/** @brief Draws a binary 0/255 image as one filled unit square per pixel.
 *  @param p Builder (normally an empty plot).
 *  @param image One view per row.  @param rows Number of rows.
 *  @param max_pixels Cell quota; zero disables it.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("ordered dither plot: rectangular grid
 *          required", "ordered dither plot: binary0/255 required"); DATAMUNGE_LENGTH_ERROR
 *          ("ordered dither: cell geometry", "ordered dither plot: complete cell/coordinate
 *          quota"); or a builder error. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_ordered_dither_image_plot(datamunge_plot_PlotBuilder* p,
                                                                                const datamunge_cvec_i32* image,
                                                                                size_t rows, size_t max_pixels);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_ORDERED_DITHER_H */
