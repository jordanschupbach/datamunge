/** @file scanline_fill.h
 *  @brief Checked even-odd scanline polygon rasterization with optional row histories.
 *
 *  Pixel (x, y) is filled when its centre (x + 0.5, y + 0.5) lies inside the closed polygon by
 *  the even-odd rule with half-open edge rows. Crossings are computed in long double, paired,
 *  clipped and merged so each pixel is emitted once, ordered by row then column.
 *
 *  C++: datamunge/algorithms/scanline_fill.hpp wraps this API.
 */
#ifndef DATAMUNGE_ALGORITHMS_SCANLINE_FILL_H
#define DATAMUNGE_ALGORITHMS_SCANLINE_FILL_H

#include <datamunge/algorithms/layout_geometry.h>
#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief An integer pixel. */
typedef struct datamunge_algorithms_Pixel {
  int x; /**< Column. */
  int y; /**< Row. */
} datamunge_algorithms_Pixel;

/** @brief Inclusive column span. */
typedef struct datamunge_algorithms_ScanlineSpan {
  int first; /**< First column. */
  int last;  /**< Last column. */
} datamunge_algorithms_ScanlineSpan;

/** @brief Clip bounds and work policies; zero disables a size cap. */
typedef struct datamunge_algorithms_ScanlineOptions {
  int min_x;                /**< Inclusive clip column lower bound (default INT_MIN). */
  int max_x;                /**< Inclusive clip column upper bound (default INT_MAX). */
  int min_y;                /**< Inclusive clip row lower bound (default INT_MIN). */
  int max_y;                /**< Inclusive clip row upper bound (default INT_MAX). */
  size_t max_vertices;      /**< Input vertex cap (default 100000). */
  size_t max_scanlines;     /**< Clipped candidate-row cap (default 1000000). */
  size_t max_edge_tests;    /**< Edge/row predicate cap (default 10000000). */
  size_t max_pixels;        /**< Output pixel cap (default 1000000). */
  size_t max_trace_entries; /**< Row headers, crossings and span records (default 1000000). */
} datamunge_algorithms_ScanlineOptions;

/** @brief One sampled row (trace only). */
typedef struct datamunge_algorithms_ScanlineRow {
  int y;                                     /**< Pixel row. */
  long double center;                        /**< Sampled y + 0.5. */
  long double* crossings;                    /**< Sorted intersections. */
  size_t crossing_count;                     /**< Number of crossings. */
  datamunge_algorithms_ScanlineSpan* paired; /**< Nonempty clipped paired spans. */
  size_t paired_count;                       /**< Number of paired spans. */
  datamunge_algorithms_ScanlineSpan* merged; /**< Union of the paired spans. */
  size_t merged_count;                       /**< Number of merged spans. */
} datamunge_algorithms_ScanlineRow;

/** @brief Pixels, work counters and optional rows. Release with datamunge_algorithms_ScanlineRun_free(). */
typedef struct datamunge_algorithms_ScanlineRun {
  datamunge_algorithms_Pixel* pixels;    /**< Pixels ordered by row then column. */
  size_t pixel_count;                    /**< Number of pixels. */
  size_t scanlines;                      /**< Sampled rows. */
  size_t edge_tests;                     /**< Edge/row predicates. */
  size_t intersections;                  /**< Crossings found. */
  datamunge_algorithms_ScanlineRow* rows; /**< Row history (trace only). */
  size_t row_count;                      /**< Number of rows. */
} datamunge_algorithms_ScanlineRun;

/** @brief Returns the default options. */
DATAMUNGE_C_API datamunge_algorithms_ScanlineOptions datamunge_algorithms_ScanlineOptions_default(void);

/** @brief Rasterizes @p polygon (fewer than three vertices fill nothing).
 *  @param polygon Vertices in order.  @param count Their number.
 *  @param options Clip and policies (NULL for the defaults).
 *  @param capture Nonzero to record a ScanlineRow per sampled row.
 *  @param out Receives the run (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("scanline: reversed clip", "scanline: finite
 *          vertices required"); DATAMUNGE_LENGTH_ERROR ("scanline: capacity/policy", "scanline: row
 *          capacity", "scanline: span capacity"); DATAMUNGE_LOGIC_ERROR ("scanline: crossing
 *          parity"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_scanline_fill_run(
    const datamunge_algorithms_Point2D* polygon, size_t count, const datamunge_algorithms_ScanlineOptions* options,
    int capture, datamunge_algorithms_ScanlineRun* out);

/** @brief Releases everything @p run owns (NULL allowed) and zeroes it. */
DATAMUNGE_C_API void datamunge_algorithms_ScanlineRun_free(datamunge_algorithms_ScanlineRun* run);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_SCANLINE_FILL_H */
