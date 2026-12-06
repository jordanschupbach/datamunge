/** @file distance_transform.h
 *  @brief Felzenszwalb-Huttenlocher lower-envelope distance transforms with work counters,
 *         envelope traces, separable Euclidean feature fields and field plots.
 *
 *  C++: datamunge/geometry/distance_transform.hpp wraps this API
 *  (squared_distance_transform_1d[_trace], euclidean_distance_transform[_features|_trace],
 *  distance_site_grid, plot_distance_field). Grids are row lists of byte views (nonzero = site);
 *  matrix outputs are row-major rows x columns arrays.
 *
 *  Reference: P. F. Felzenszwalb and D. P. Huttenlocher (2012), Distance Transforms of Sampled
 *  Functions, Theory of Computing 8.
 */
#ifndef DATAMUNGE_GEOMETRY_DISTANCE_TRANSFORM_H
#define DATAMUNGE_GEOMETRY_DISTANCE_TRANSFORM_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <datamunge/base/view.h>
#include <datamunge/plot/plot.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Envelope and evaluation counters (C++ DistanceTransformWork). */
typedef struct datamunge_geometry_DistanceTransformWork {
  size_t lines;              /**< 1-D transforms run. */
  size_t input_values;       /**< Samples inspected. */
  size_t finite_candidates;  /**< Finite-cost parabolas. */
  size_t intersections;      /**< Crossing tests. */
  size_t envelope_pushes;    /**< Insertions. */
  size_t envelope_pops;      /**< Removals. */
  size_t selection_advances; /**< Winner-pointer moves. */
  size_t evaluations;        /**< Cost evaluations. */
  size_t max_envelope_size;  /**< Largest active envelope in any line. */
} datamunge_geometry_DistanceTransformWork;

/** @brief One envelope construction decision (C++ ParabolaComparison). */
typedef struct datamunge_geometry_ParabolaComparison {
  size_t candidate;           /**< New sample q. */
  size_t previous;            /**< Last active sample p. */
  long double intersection;   /**< Crossing of the two parabolas. */
  long double previous_begin; /**< Left boundary of p. */
  bool removed;               /**< Whether p was removed. */
} datamunge_geometry_ParabolaComparison;

/** @brief 1-D transform capture (C++ SquaredDistanceTrace without the input copy). Release with
 *         datamunge_geometry_SquaredDistanceTrace_free(). */
typedef struct datamunge_geometry_SquaredDistanceTrace {
  double* values;                                     /**< n transformed costs. */
  size_t* nearest_index;                              /**< n selected samples (n when none). */
  size_t n;                                           /**< Sample count. */
  size_t* envelope_sites;                             /**< Active candidates. */
  size_t n_sites;                                     /**< Their number. */
  long double* breakpoints;                           /**< n_sites + 1 boundaries (empty with no site). */
  size_t n_breakpoints;                               /**< Their number. */
  datamunge_geometry_ParabolaComparison* comparisons; /**< Construction decisions. */
  size_t n_comparisons;                               /**< Their number. */
  datamunge_geometry_DistanceTransformWork work;      /**< Counters. */
} datamunge_geometry_SquaredDistanceTrace;

/** @brief Grid transform output (C++ EuclideanDistanceField plus DistanceTransformTrace parts).
 *         Release with datamunge_geometry_DistanceTransformTrace_free(). */
typedef struct datamunge_geometry_DistanceTransformTrace {
  size_t rows;                                   /**< Row count. */
  size_t columns;                                /**< Column count. */
  double* distance;                              /**< Euclidean distances. */
  double* squared_distance;                      /**< Squared distances. */
  size_t* nearest_row;                           /**< Site rows (rows when none); NULL without features. */
  size_t* nearest_column;                        /**< Site columns (columns when none); NULL without features. */
  double* column_squared;                        /**< Column-pass squared distances; NULL unless captured. */
  size_t* column_nearest_row;                    /**< Column-pass site rows; NULL unless captured. */
  datamunge_geometry_DistanceTransformWork work; /**< Combined counters. */
} datamunge_geometry_DistanceTransformTrace;

/** @brief What a grid transform keeps. */
typedef enum datamunge_geometry_DistanceTransformMode {
  DATAMUNGE_GEOMETRY_DT_DISTANCE = 0, /**< Distances only. */
  DATAMUNGE_GEOMETRY_DT_FEATURES = 1, /**< Plus nearest-site witnesses. */
  DATAMUNGE_GEOMETRY_DT_TRACE = 2     /**< Plus the column-pass matrices. */
} datamunge_geometry_DistanceTransformMode;

/** @brief Squared 1-D distance transform min_p f(p) + (q - p)^2.
 *  @param f Finite or +infinity costs.  @param n Their number.  @param out Receives n values.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("distance transform: NaN/negative infinity
 *          cost"); DATAMUNGE_OVERFLOW ("distance transform: nonfinite crossing", "distance
 *          transform: cost overflow"); DATAMUNGE_LENGTH_ERROR ("distance transform: count
 *          overflow"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_geometry_squared_distance_transform_1d(const double* f, size_t n,
                                                                                  double* out);

/** @brief 1-D transform with envelope capture.
 *  @param max_samples Sample cap; zero disables it.
 *  @return As datamunge_geometry_squared_distance_transform_1d(), plus DATAMUNGE_LENGTH_ERROR
 *          ("distance transform: sample cap"). */
DATAMUNGE_C_API datamunge_status datamunge_geometry_squared_distance_transform_1d_trace(
    const double* f, size_t n, size_t max_samples, datamunge_geometry_SquaredDistanceTrace* out);

/** @brief Releases a 1-D trace and zeroes it (NULL is ignored). */
DATAMUNGE_C_API void datamunge_geometry_SquaredDistanceTrace_free(datamunge_geometry_SquaredDistanceTrace* t);

/** @brief Separable exact Euclidean distance transform of a site mask.
 *  @param grid One view per row (nonzero bytes are sites).  @param rows Row count.
 *  @param mode A datamunge_geometry_DistanceTransformMode.
 *  @param max_cells Cell cap; zero disables it.
 *  @param out Receives the field (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("distance transform: ragged grid");
 *          DATAMUNGE_LENGTH_ERROR ("distance transform: cell count overflow", "distance transform:
 *          complete shape/capacity limit"); the 1-D errors; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_geometry_euclidean_distance_transform(
    const datamunge_cvec_u8* grid, size_t rows, int mode, size_t max_cells,
    datamunge_geometry_DistanceTransformTrace* out);

/** @brief Releases a grid transform and zeroes it (NULL is ignored). */
DATAMUNGE_C_API void datamunge_geometry_DistanceTransformTrace_free(datamunge_geometry_DistanceTransformTrace* t);

/** @brief A rows x columns mask with ones at the given sites.
 *  @param sites Interleaved (row, column) pairs.  @param nsites Number of pairs.
 *  @param out Receives rows * columns bytes (datamunge_alloc(); NULL when empty).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("site grid: site outside shape"); the cell
 *          checks; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_geometry_distance_site_grid(size_t rows, size_t columns,
                                                                       const size_t* sites, size_t nsites,
                                                                       size_t max_cells, uint8_t** out);

/** @brief Draws a distance field as shaded cells with black site points.
 *  @param distance One view per row.  @param rows Row count.
 *  @param annotate Whether positive finite cells get a value label.
 *  @param max_cells Cell cap; zero disables it.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("distance plot: nonempty field required",
 *          "distance plot: ragged field", "distance plot: invalid distance"); the cell checks;
 *          DATAMUNGE_NO_MEMORY; DATAMUNGE_LOGIC_ERROR if the numeric formatter fails;
 *          or a builder error. */
DATAMUNGE_C_API datamunge_status datamunge_geometry_plot_distance_field(datamunge_plot_PlotBuilder* p,
                                                                        const datamunge_cvec_f64* distance,
                                                                        size_t rows, bool annotate, size_t max_cells);

/** @brief Append a formatted distance to the label being built.
 *  @param value Finite cell distance or legend maximum.
 *  @param precision Number of decimal places for fixed formatting or significant digits otherwise.
 *  @param fixed Whether to use fixed-point formatting.
 *  @param label Destination buffer, which may already contain a legend prefix.
 *  @param user Caller context borrowed for the duration of the plot call.
 *  @return DATAMUNGE_OK on success, or a status to stop plotting.
 *  @par Example
 *  See datamunge_geometry_plot_distance_field_with_formatter().
 */
typedef datamunge_status (*datamunge_geometry_DistanceLabelFormatter)(
    double value, int precision, bool fixed, datamunge_text_buffer* label, void* user);

/** @brief Draw a distance field with caller-defined numeric labels.
 *  @param p Borrowed plot builder.
 *  @param distance One borrowed view per row.
 *  @param rows Row count.
 *  @param annotate Whether positive finite cells get a value label.
 *  @param max_cells Cell cap; zero disables it.
 *  @param format Synchronous label callback, or NULL for locale-independent decimal formatting.
 *  @param user Caller context passed to the callback.
 *  @return As datamunge_geometry_plot_distance_field(), or the first callback error.
 *  @par Example
 *  @code{.c}
 *  const double cells[] = {0, 1.5};
 *  const datamunge_cvec_f64 row = datamunge_cvec_f64_of(cells, 2);
 *  datamunge_geometry_plot_distance_field_with_formatter(&builder, &row, 1, true, 0, NULL, NULL);
 *  @endcode
 *  @see datamunge_geometry_plot_distance_field()
 */
DATAMUNGE_C_API datamunge_status datamunge_geometry_plot_distance_field_with_formatter(
    datamunge_plot_PlotBuilder* p, const datamunge_cvec_f64* distance, size_t rows, bool annotate,
    size_t max_cells, datamunge_geometry_DistanceLabelFormatter format, void* user);

DATAMUNGE_C_END

#endif /* DATAMUNGE_GEOMETRY_DISTANCE_TRANSFORM_H */
