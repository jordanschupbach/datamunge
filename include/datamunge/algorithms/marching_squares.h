/** @file marching_squares.h
 *  @brief Marching squares iso-contour segments on a finite rectangular grid, with an explicit
 *         saddle rule, overflow-safe edge interpolation, optional capture of every cell and
 *         crossing, and a radial-distance accuracy study.
 *
 *  C++: datamunge/algorithms/marching_squares.hpp wraps this API (datamunge::algorithms::marching_squares,
 *  marching_squares_analyze, marching_squares_trace, marching_radial_study). Grids are row-major
 *  rows x cols arrays; a point (x, y) is (column, row).
 */
#ifndef DATAMUNGE_ALGORITHMS_MARCHING_SQUARES_H
#define DATAMUNGE_ALGORITHMS_MARCHING_SQUARES_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief One segment {x0, y0, x1, y1} (C++: ContourSegment). */
typedef struct datamunge_algorithms_ContourSegment {
  double v[4]; /**< x0, y0, x1, y1. */
} datamunge_algorithms_ContourSegment;

/** @brief Saddle pairing rule (C++: MarchingSaddleConnectivity). */
typedef enum datamunge_algorithms_MarchingSaddleConnectivity {
  DATAMUNGE_ALGORITHMS_MARCHING_ABOVE_DISCONNECTED = 0, /**< Isolate above-threshold corners. */
  DATAMUNGE_ALGORITHMS_MARCHING_ABOVE_CONNECTED = 1     /**< Connect above-threshold corners. */
} datamunge_algorithms_MarchingSaddleConnectivity;

/** @brief Work counters (C++: MarchingSquaresWork). */
typedef struct datamunge_algorithms_MarchingSquaresWork {
  size_t cells;           /**< Cells visited. */
  size_t classifications; /**< Corner comparisons. */
  size_t interpolations;  /**< Crossed-edge interpolations. */
  size_t saddle_cells;    /**< Cases 5 and 10. */
  size_t segments;        /**< Emitted segments. */
} datamunge_algorithms_MarchingSquaresWork;

/** @brief Segments and work. Release with datamunge_algorithms_MarchingSquaresAnalysis_free(). */
typedef struct datamunge_algorithms_MarchingSquaresAnalysis {
  datamunge_algorithms_ContourSegment* segments; /**< Row-major cell segments (library-allocated). */
  size_t segment_count;                          /**< Number of segments. */
  datamunge_algorithms_MarchingSquaresWork work; /**< Work. */
} datamunge_algorithms_MarchingSquaresAnalysis;

/** @brief One crossed-edge evaluation (C++: MarchingCrossing). */
typedef struct datamunge_algorithms_MarchingCrossing {
  size_t row;          /**< Cell row. */
  size_t column;       /**< Cell column. */
  unsigned edge;       /**< 0 top, 1 right, 2 bottom, 3 left. */
  double first_value;  /**< First edge sample. */
  double second_value; /**< Second edge sample. */
  double fraction;     /**< Interpolation fraction in [0, 1]. */
  double point[2];     /**< Interpolated point. */
  bool scaled;         /**< Common scaling fallback used. */
} datamunge_algorithms_MarchingCrossing;

/** @brief One classified cell (C++: MarchingCell). */
typedef struct datamunge_algorithms_MarchingCell {
  size_t row;           /**< Cell row. */
  size_t column;        /**< Cell column. */
  double values[4];     /**< Corners: row0-left, row0-right, row1-right, row1-left. */
  unsigned case_index;  /**< Four-bit corner >= iso mask. */
  bool crossed[4];      /**< Crossed edges. */
  double points[4][2];  /**< Points on crossed edges (0 elsewhere). */
  size_t segment_begin; /**< Segments before this cell. */
  size_t segment_end;   /**< Segments after this cell. */
} datamunge_algorithms_MarchingCell;

/** @brief Complete record. Release with datamunge_algorithms_MarchingSquaresTrace_free(). */
typedef struct datamunge_algorithms_MarchingSquaresTrace {
  double* grid;                                       /**< Copy of the grid. */
  size_t rows;                                        /**< Rows. */
  size_t cols;                                        /**< Columns. */
  double iso;                                         /**< Level. */
  int connectivity;                                   /**< datamunge_algorithms_MarchingSaddleConnectivity. */
  datamunge_algorithms_MarchingCell* cells;           /**< Cells, row-major. */
  size_t cell_count;                                  /**< Number of cells. */
  datamunge_algorithms_MarchingCrossing* crossings;   /**< Crossings. */
  size_t crossing_count;                              /**< Number of crossings. */
  datamunge_algorithms_MarchingSquaresAnalysis analysis; /**< Result. */
  size_t captured_entries;                            /**< Logical capture count. */
} datamunge_algorithms_MarchingSquaresTrace;

/** @brief Radial accuracy study. Release with datamunge_algorithms_MarchingRadialStudy_free(). */
typedef struct datamunge_algorithms_MarchingRadialStudy {
  double* grid;                                         /**< size x size distances from the centre. */
  size_t size;                                          /**< Grid side. */
  datamunge_algorithms_MarchingSquaresAnalysis contour; /**< Contour at the radius. */
  double* midpoint_errors;                              /**< |midpoint radius - radius| per segment. */
  double mean_midpoint_error;                           /**< Mean error (0 when empty). */
  double maximum_midpoint_error;                        /**< Largest error (0 when empty). */
} datamunge_algorithms_MarchingRadialStudy;

/** @brief Validates a grid, level and rule without contouring.
 *  @param grid rows x cols samples.
 *  @param rows Rows.
 *  @param cols Columns.
 *  @param iso Level.
 *  @param connectivity Saddle rule.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Marching squares: invalid level or saddle rule",
 *          "Marching squares: nonfinite sample"); DATAMUNGE_LENGTH_ERROR. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_marching_squares_validate(const double* grid, size_t rows,
                                                                                size_t cols, double iso,
                                                                                int connectivity);

/** @brief Contours a grid.
 *  @param grid rows x cols samples.
 *  @param rows Rows.
 *  @param cols Columns.
 *  @param iso Level.
 *  @param connectivity Saddle rule.
 *  @param out Receives the analysis (zeroed on failure).
 *  @return As validate(); DATAMUNGE_OVERFLOW; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_marching_squares_analyze(
    const double* grid, size_t rows, size_t cols, double iso, int connectivity,
    datamunge_algorithms_MarchingSquaresAnalysis* out);

/** @brief Contours with capture.
 *  @param grid rows x cols samples.
 *  @param rows Rows.
 *  @param cols Columns.
 *  @param iso Level.
 *  @param connectivity Saddle rule.
 *  @param max_entries Logical quota, 0 for none.
 *  @param out Receives the trace (zeroed on failure).
 *  @return As analyze(); DATAMUNGE_LENGTH_ERROR ("Marching squares: capture quota"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_marching_squares_trace(
    const double* grid, size_t rows, size_t cols, double iso, int connectivity, size_t max_entries,
    datamunge_algorithms_MarchingSquaresTrace* out);

/** @brief Contours the distance-from-centre field at @p radius and measures midpoint errors.
 *  @param size Grid side.
 *  @param radius Level (finite, >= 0).
 *  @param out Receives the study (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Marching squares: invalid radial level");
 *          DATAMUNGE_LENGTH_ERROR; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_marching_radial_study(
    size_t size, double radius, datamunge_algorithms_MarchingRadialStudy* out);

/** @brief Releases members and zeroes (NULL ignored). @param p The analysis. */
DATAMUNGE_C_API void datamunge_algorithms_MarchingSquaresAnalysis_free(datamunge_algorithms_MarchingSquaresAnalysis* p);
/** @brief Releases members and zeroes (NULL ignored). @param p The trace. */
DATAMUNGE_C_API void datamunge_algorithms_MarchingSquaresTrace_free(datamunge_algorithms_MarchingSquaresTrace* p);
/** @brief Releases members and zeroes (NULL ignored). @param p The study. */
DATAMUNGE_C_API void datamunge_algorithms_MarchingRadialStudy_free(datamunge_algorithms_MarchingRadialStudy* p);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_MARCHING_SQUARES_H */
