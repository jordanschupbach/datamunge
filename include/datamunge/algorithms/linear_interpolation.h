/** @file linear_interpolation.h
 *  @brief Piecewise-linear interpolation on strictly increasing finite knots, with linear
 *         extrapolation, exact knot matches, a widened long double fallback, optional capture of
 *         the interval search, and a uniform sine error study.
 *
 *  C++: datamunge/algorithms/linear_interpolation.hpp wraps this API
 *  (datamunge::algorithms::LinearInterpolator, linear_interpolate, linear_interpolation_sine_study).
 */
#ifndef DATAMUNGE_ALGORITHMS_LINEAR_INTERPOLATION_H
#define DATAMUNGE_ALGORITHMS_LINEAR_INTERPOLATION_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief One interval-selection comparison (C++: LinearInterpolationProbe). */
typedef struct datamunge_algorithms_LinearInterpolationProbe {
  size_t knot;     /**< Knot index tested. */
  double abscissa; /**< Knot value. */
  bool predicate;  /**< Comparison result (see kind). */
  unsigned kind;   /**< 0: query <= first; 1: query >= penultimate; 2: query < mid (upper bound). */
} datamunge_algorithms_LinearInterpolationProbe;

/** @brief One evaluation (C++: LinearInterpolationEvaluation). */
typedef struct datamunge_algorithms_LinearInterpolationEvaluation {
  double query;          /**< Query. */
  size_t interval;       /**< Left endpoint index. */
  double left_x;         /**< Left abscissa. */
  double right_x;        /**< Right abscissa. */
  double left_y;         /**< Left ordinate. */
  double right_y;        /**< Right ordinate. */
  long double fraction;  /**< Blend parameter t. */
  double value;          /**< Interpolated value. */
  bool extrapolated;     /**< Outside the knot range. */
  bool exact_node;       /**< Query equals a selected endpoint. */
  bool widened;          /**< long double fallback used. */
  size_t endpoint_tests; /**< First/penultimate guard comparisons. */
  size_t binary_tests;   /**< Upper-bound comparisons. */
} datamunge_algorithms_LinearInterpolationEvaluation;

/** @brief Complete record. Release with datamunge_algorithms_LinearInterpolationTrace_free(). */
typedef struct datamunge_algorithms_LinearInterpolationTrace {
  double* xs;                                              /**< Copy of the abscissae. */
  double* ys;                                              /**< Copy of the ordinates. */
  size_t knot_count;                                       /**< Number of knots. */
  datamunge_algorithms_LinearInterpolationEvaluation evaluation; /**< Result. */
  datamunge_algorithms_LinearInterpolationProbe* probes;   /**< Chronological comparisons. */
  size_t probe_count;                                      /**< Number of probes. */
  size_t captured_entries;                                 /**< 2n + probe_count. */
} datamunge_algorithms_LinearInterpolationTrace;

/** @brief Uniform sine study. Release with datamunge_algorithms_LinearInterpolationSineStudy_free(). */
typedef struct datamunge_algorithms_LinearInterpolationSineStudy {
  double* xs;            /**< Nodes 0..2pi. */
  double* ys;            /**< sin(xs). */
  size_t node_count;     /**< Number of nodes. */
  double* queries;       /**< Grid 0..2pi. */
  double* exact;         /**< sin(queries). */
  double* interpolated;  /**< Interpolated values. */
  size_t query_count;    /**< grid_intervals + 1. */
  double spacing;        /**< 2pi / (nodes - 1). */
  double error_reference; /**< spacing^2 / 8. */
  double max_grid_error; /**< Largest |interpolated - exact| on the grid. */
} datamunge_algorithms_LinearInterpolationSineStudy;

/** @brief Validates knots: n >= 2 matched, finite, strictly increasing.
 *  @param xs Abscissae.
 *  @param nx Number of abscissae.
 *  @param ys Ordinates.
 *  @param ny Number of ordinates.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("linear interpolation complete shape",
 *          "linear interpolation finite strictly ordered knots"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_linear_interpolation_validate(const double* xs, size_t nx,
                                                                                   const double* ys, size_t ny);

/** @brief Evaluates at @p x on knots already accepted by datamunge_algorithms_linear_interpolation_validate().
 *  @param xs Validated abscissae.
 *  @param ys Validated ordinates.
 *  @param n Number of knots (>= 2).
 *  @param x Query.
 *  @param out Receives the evaluation.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("linear interpolation finite query");
 *          DATAMUNGE_OVERFLOW ("linear interpolation widened fraction range", "linear interpolation output range"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_linear_interpolation_evaluate(
    const double* xs, const double* ys, size_t n, double x, datamunge_algorithms_LinearInterpolationEvaluation* out);

/** @brief Evaluation with search capture, on validated knots.
 *  @param xs Validated abscissae.
 *  @param ys Validated ordinates.
 *  @param n Number of knots (>= 2).
 *  @param x Query.
 *  @param max_entries Conservative quota on 2n + 2 + bit_width(n), 0 for none.
 *  @param out Receives the trace (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT; DATAMUNGE_LENGTH_ERROR ("linear interpolation
 *          capture geometry", "linear interpolation conservative capture quota"); DATAMUNGE_OVERFLOW;
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_linear_interpolation_trace(
    const double* xs, const double* ys, size_t n, double x, size_t max_entries,
    datamunge_algorithms_LinearInterpolationTrace* out);

/** @brief Validates and evaluates once.
 *  @param xs Abscissae.
 *  @param nx Number of abscissae.
 *  @param ys Ordinates.
 *  @param ny Number of ordinates.
 *  @param x Query.
 *  @param out Receives the value.
 *  @return As validate() and evaluate(). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_linear_interpolate(const double* xs, size_t nx, const double* ys,
                                                                         size_t ny, double x, double* out);

/** @brief Interpolates sin on @p nodes uniform nodes over [0, 2pi] and measures the grid error.
 *  @param nodes Node count (>= 2).
 *  @param grid_intervals Query grid intervals (>= 1).
 *  @param out Receives the study (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("linear sine node/grid counts");
 *          DATAMUNGE_LENGTH_ERROR ("linear sine complete geometry"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_linear_interpolation_sine_study(
    size_t nodes, size_t grid_intervals, datamunge_algorithms_LinearInterpolationSineStudy* out);

/** @brief Releases a trace's members and zeroes it (NULL ignored).
 *  @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_LinearInterpolationTrace_free(datamunge_algorithms_LinearInterpolationTrace* trace);

/** @brief Releases a study's members and zeroes it (NULL ignored).
 *  @param study The study. */
DATAMUNGE_C_API void datamunge_algorithms_LinearInterpolationSineStudy_free(
    datamunge_algorithms_LinearInterpolationSineStudy* study);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_LINEAR_INTERPOLATION_H */
