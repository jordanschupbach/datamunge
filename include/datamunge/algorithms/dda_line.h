/** @file dda_line.h
 *  @brief Digital differential analyser (DDA) line rasterisation by repeated double addition, with
 *         recorded accumulators, and the exact rational nearest-centre reference.
 *
 *  C++: datamunge/algorithms/dda_line.hpp wraps this API (datamunge::algorithms::dda_point_count,
 *  dda_exact_sample, dda_line, dda_line_trace, dda_line_exact).
 *
 *  Reference: C. Flanagan, Line Drawing on Raster Displays, Digital Differential Analyser section.
 */
#ifndef DATAMUNGE_ALGORITHMS_DDA_LINE_H
#define DATAMUNGE_ALGORITHMS_DDA_LINE_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Integer pixel centre. */
typedef struct datamunge_algorithms_DdaPoint {
  int x; /**< Horizontal coordinate. */
  int y; /**< Vertical coordinate. */
} datamunge_algorithms_DdaPoint;

/** @brief One accumulator state and its exact rational comparison. */
typedef struct datamunge_algorithms_DdaSample {
  uint64_t index;                            /**< Major-axis sample. */
  double x;                                  /**< x accumulator before rounding. */
  double y;                                  /**< y accumulator before rounding. */
  datamunge_algorithms_DdaPoint point;       /**< Rounded accumulator. */
  datamunge_algorithms_DdaPoint exact_point; /**< Exact rational nearest centre. */
  double x_drift;                            /**< x accumulator minus exact x (approximate). */
  double y_drift;                            /**< y accumulator minus exact y (approximate). */
  double x_error;                            /**< Rounded x minus exact x (approximate). */
  double y_error;                            /**< Rounded y minus exact y (approximate). */
} datamunge_algorithms_DdaSample;

/** @brief DDA points, samples and work. Release with datamunge_algorithms_DdaTrace_free(). */
typedef struct datamunge_algorithms_DdaTrace {
  datamunge_algorithms_DdaPoint* points;   /**< Rounded accumulator centres. */
  size_t point_count;                      /**< Number of points. */
  datamunge_algorithms_DdaSample* samples; /**< One sample per point. */
  size_t sample_count;                     /**< Number of samples. */
  int64_t dx;                              /**< x1-x0. */
  int64_t dy;                              /**< y1-y0. */
  uint64_t steps;                          /**< max(|dx|,|dy|). */
  double x_increment;                      /**< dx/steps (0 when coincident). */
  double y_increment;                      /**< dy/steps (0 when coincident). */
  uint64_t coordinate_additions;           /**< 2*steps. */
  uint64_t roundings;                      /**< 2*(steps+1). */
  uint64_t differing_samples;              /**< Samples whose point differs from exact_point. */
  double max_coordinate_error;             /**< Largest |x_error|, |y_error|. */
  double max_accumulator_drift;            /**< Largest |x_drift|, |y_drift|. */
} datamunge_algorithms_DdaTrace;

/** @brief max(|x1-x0|,|y1-y0|)+1.
 *  @param x0 Start x.
 *  @param y0 Start y.
 *  @param x1 End x.
 *  @param y1 End y.
 *  @return Inclusive sample count. */
DATAMUNGE_C_API uint64_t datamunge_algorithms_dda_point_count(int x0, int y0, int x1, int y1);

/** @brief Nearest centre (ties away from zero) of exact sample @p index.
 *  @param x0 Start x.
 *  @param y0 Start y.
 *  @param x1 End x.
 *  @param y1 End y.
 *  @param index Sample in 0..steps.
 *  @param out Receives the centre.
 *  @return DATAMUNGE_OK; DATAMUNGE_OUT_OF_RANGE ("DDA sample index exceeds steps"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_dda_exact_sample(int x0, int y0, int x1, int y1, uint64_t index,
                                                                       datamunge_algorithms_DdaPoint* out);

/** @brief Repeated-double-addition DDA raster.
 *  @param x0 Start x.
 *  @param y0 Start y.
 *  @param x1 End x.
 *  @param y1 End y.
 *  @param out Receives the library-allocated points (release with datamunge_free()).
 *  @param count Receives the number of points.
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR; DATAMUNGE_OVERFLOW ("DDA rounded coordinate outside int");
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_dda_line(int x0, int y0, int x1, int y1,
                                                               datamunge_algorithms_DdaPoint** out, size_t* count);

/** @brief The DDA raster with every accumulator and its rational comparison.
 *  @param x0 Start x.
 *  @param y0 Start y.
 *  @param x1 End x.
 *  @param y1 End y.
 *  @param max_points Cap on points; zero disables it.
 *  @param out Receives the trace (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("DDA complete output exceeds point limit or capacity");
 *          DATAMUNGE_OVERFLOW; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_dda_line_trace(int x0, int y0, int x1, int y1, size_t max_points,
                                                                     datamunge_algorithms_DdaTrace* out);

/** @brief Releases a trace and zeroes it (NULL is ignored).
 *  @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_DdaTrace_free(datamunge_algorithms_DdaTrace* trace);

/** @brief Exact rational samples rounded to nearest centres.
 *  @param x0 Start x.
 *  @param y0 Start y.
 *  @param x1 End x.
 *  @param y1 End y.
 *  @param max_points Cap on points; zero disables it.
 *  @param out Receives the library-allocated points (release with datamunge_free()).
 *  @param count Receives the number of points.
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_dda_line_exact(int x0, int y0, int x1, int y1, size_t max_points,
                                                                     datamunge_algorithms_DdaPoint** out, size_t* count);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_DDA_LINE_H */
