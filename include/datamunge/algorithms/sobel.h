/** @file sobel.h
 *  @brief Finite checked 3x3 Sobel correlation with per-pixel contributions and threshold edges.
 *
 *  Images are row-major rows x cols doubles. Border responses are zero.
 *
 *  C++: datamunge/algorithms/sobel.hpp wraps this API.
 */
#ifndef DATAMUNGE_ALGORITHMS_SOBEL_H
#define DATAMUNGE_ALGORITHMS_SOBEL_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Size and history policies; zero disables a cap. */
typedef struct datamunge_algorithms_SobelOptions {
  size_t max_pixels;         /**< Input cells (default 1000000). */
  size_t max_history_values; /**< Captured pixels times 19 (default 1000000). */
} datamunge_algorithms_SobelOptions;

/** @brief One interior pixel's contributions. */
typedef struct datamunge_algorithms_SobelPixel {
  size_t row;                 /**< Interior row. */
  size_t column;              /**< Interior column. */
  double horizontal_terms[9]; /**< Row-major neighborhood samples times kx. */
  double vertical_terms[9];   /**< Row-major neighborhood samples times ky. */
  double gx;                  /**< Summed horizontal terms. */
  double gy;                  /**< Summed vertical terms. */
  double magnitude;           /**< hypot(gx, gy). */
} datamunge_algorithms_SobelPixel;

/** @brief Responses, work and optional history. Release with datamunge_algorithms_SobelRun_free(). */
typedef struct datamunge_algorithms_SobelRun {
  double* gx;                               /**< Row-major horizontal response (rows x cols). */
  double* gy;                               /**< Row-major vertical response. */
  double* magnitude;                        /**< Row-major hypot(gx, gy). */
  size_t rows;                              /**< Image rows. */
  size_t cols;                              /**< Image columns. */
  size_t interior_pixels;                   /**< Evaluated interior neighborhoods. */
  size_t sample_visits;                     /**< Nine reads per interior pixel. */
  double maximum_magnitude;                 /**< Maximum interior magnitude (zero if none). */
  datamunge_algorithms_SobelPixel* history; /**< Pixel records (trace only), else NULL. */
  size_t history_size;                      /**< Number of records. */
} datamunge_algorithms_SobelRun;

/** @brief Pixels whose magnitude exceeds a fraction of the maximum. Release with datamunge_algorithms_SobelEdges_free(). */
typedef struct datamunge_algorithms_SobelEdges {
  double threshold; /**< fraction * maximum. */
  double maximum;   /**< Scanned maximum magnitude. */
  size_t* pixels;   /**< pixels_size (row, column) pairs, row-major order. */
  size_t pixels_size; /**< Number of pairs. */
} datamunge_algorithms_SobelEdges;

/** @brief Default options.
 *  @return The defaults. */
DATAMUNGE_C_INLINE datamunge_algorithms_SobelOptions datamunge_algorithms_SobelOptions_default(void) {
  datamunge_algorithms_SobelOptions o;
  o.max_pixels = 1000000;
  o.max_history_values = 1000000;
  return o;
}

/** @brief Runs the Sobel correlation.
 *  @param image Row-major intensities.  @param rows Rows.  @param cols Columns.
 *  @param options Policies.  @param capture Nonzero to record pixel contributions.
 *  @param out Receives the run; release with datamunge_algorithms_SobelRun_free().
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("sobel: finite intensity"); DATAMUNGE_LENGTH_ERROR
 *          ("sobel: cells capacity", "sobel: cells policy", "sobel: capture/work geometry");
 *          DATAMUNGE_OVERFLOW ("sobel: response range"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_sobel_run(const double* image, size_t rows, size_t cols,
                                                                datamunge_algorithms_SobelOptions options, int capture,
                                                                datamunge_algorithms_SobelRun* out);

/** @brief Releases a run's arrays (NULL is accepted).
 *  @param run The run. */
DATAMUNGE_C_API void datamunge_algorithms_SobelRun_free(datamunge_algorithms_SobelRun* run);

/** @brief Thresholds a magnitude image (at most 1000000 cells).
 *  @param magnitude Row-major nonnegative magnitudes.  @param rows Rows.  @param cols Columns.
 *  @param fraction Threshold fraction in [0, 1].
 *  @param out Receives the edges; release with datamunge_algorithms_SobelEdges_free().
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("sobel: finite intensity", "sobel: threshold
 *          fraction", "sobel: negative magnitude"); DATAMUNGE_LENGTH_ERROR; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_sobel_edges(const double* magnitude, size_t rows, size_t cols,
                                                                  double fraction, datamunge_algorithms_SobelEdges* out);

/** @brief Releases edges (NULL is accepted).
 *  @param edges The edges. */
DATAMUNGE_C_API void datamunge_algorithms_SobelEdges_free(datamunge_algorithms_SobelEdges* edges);

/** @brief The 32x32 example: zero with a 255 square over rows/columns 8..23.
 *  @param out Receives 1024 row-major values. */
DATAMUNGE_C_API void datamunge_algorithms_sobel_square_example(double out[1024]);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_SOBEL_H */
