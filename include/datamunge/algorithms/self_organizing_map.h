/** @file self_organizing_map.h
 *  @brief Kohonen self-organizing map: checked deterministic training plan and scalar reference trainer.
 *
 *  Data and codebooks are row-major: n x dim samples, (rows*cols) x dim unit vectors. The plan draws
 *  from a local std::mt19937_64-compatible engine seeded with SOMParameters.seed through
 *  datamunge_random_uniform_u64 (initial units first, then one sample per iteration).
 *
 *  C++: datamunge/algorithms/self_organizing_map.hpp wraps this API.
 */
#ifndef DATAMUNGE_ALGORITHMS_SELF_ORGANIZING_MAP_H
#define DATAMUNGE_ALGORITHMS_SELF_ORGANIZING_MAP_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief A fitted grid codebook. Release with datamunge_algorithms_SelfOrganizingMap_free() when library-allocated. */
typedef struct datamunge_algorithms_SelfOrganizingMap {
  size_t rows;     /**< Grid rows. */
  size_t cols;     /**< Grid columns. */
  size_t dim;      /**< Input dimension. */
  double* weights; /**< Row-major (rows*cols) x dim codebook. */
} datamunge_algorithms_SelfOrganizingMap;

/** @brief Training controls. */
typedef struct datamunge_algorithms_SOMParameters {
  size_t rows;          /**< Positive grid rows (default 5). */
  size_t cols;          /**< Positive grid columns (default 5). */
  size_t iterations;    /**< Single-sample updates (default 1000). */
  double learning_rate; /**< Initial alpha in (0, 1] (default 0.5). */
  double radius;        /**< Initial sigma; nonpositive selects max(rows, cols)/2 (default 0). */
  uint64_t seed;        /**< Local engine seed (default 0). */
} datamunge_algorithms_SOMParameters;

/** @brief Geometry, work and history policies (zero disables). */
typedef struct datamunge_algorithms_SOMOptions {
  size_t max_samples;        /**< Input samples (default 1000000). */
  size_t max_units;          /**< Codebook units (default 100000). */
  size_t max_iterations;     /**< Iterations (default 1000000). */
  size_t max_elements;       /**< Input or codebook scalars (default 1000000). */
  size_t max_scalar_updates; /**< iterations*units*dim (default 20000000). */
  size_t max_trace_entries;  /**< Step headers, two codebook copies and influences (default 1000000). */
} datamunge_algorithms_SOMOptions;

/** @brief Initial codebook and schedules. Release with datamunge_algorithms_SOMPlan_free(). */
typedef struct datamunge_algorithms_SOMPlan {
  datamunge_algorithms_SelfOrganizingMap initial; /**< Sample-initialized codebook. */
  size_t* initialization_indices;                 /**< Data row of each unit (rows*cols). */
  size_t* sample_indices;                         /**< Data row per iteration. */
  double* learning_rates;                         /**< alpha0*exp(-t/T). */
  double* radii;                                  /**< sigma0*exp(-(t/T)*log1p(sigma0)). */
  size_t iterations;                              /**< Schedule length. */
} datamunge_algorithms_SOMPlan;

/** @brief One update; its codebooks and influences are rows of the run's step arrays. */
typedef struct datamunge_algorithms_SOMStep {
  size_t iteration;     /**< Zero-based update. */
  size_t sample;        /**< Selected input row. */
  size_t winner;        /**< Lowest-index best-matching unit. */
  double learning_rate; /**< Decayed alpha. */
  double radius;        /**< Decayed sigma. */
} datamunge_algorithms_SOMStep;

/** @brief Fitted map, work and optional history. Release with datamunge_algorithms_SOMRun_free(). */
typedef struct datamunge_algorithms_SOMRun {
  datamunge_algorithms_SelfOrganizingMap model; /**< Final codebook. */
  size_t updates;                               /**< Completed updates. */
  size_t distance_terms;                        /**< Squared-coordinate terms in winner searches. */
  size_t coordinate_updates;                    /**< Coordinates changed. */
  datamunge_algorithms_SOMStep* steps;          /**< Steps (trace only), else NULL. */
  size_t steps_size;                            /**< Number of steps. */
  double* before;                               /**< steps_size codebooks (units*dim each) before each update. */
  double* after;                                /**< steps_size codebooks after each update. */
  double* influence;                            /**< steps_size rows of units influences. */
} datamunge_algorithms_SOMRun;

/** @brief Default parameters.
 *  @return The defaults. */
DATAMUNGE_C_INLINE datamunge_algorithms_SOMParameters datamunge_algorithms_SOMParameters_default(void) {
  datamunge_algorithms_SOMParameters p;
  p.rows = 5;
  p.cols = 5;
  p.iterations = 1000;
  p.learning_rate = .5;
  p.radius = 0;
  p.seed = 0;
  return p;
}

/** @brief Default options.
 *  @return The defaults. */
DATAMUNGE_C_INLINE datamunge_algorithms_SOMOptions datamunge_algorithms_SOMOptions_default(void) {
  datamunge_algorithms_SOMOptions o;
  o.max_samples = 1000000;
  o.max_units = 100000;
  o.max_iterations = 1000000;
  o.max_elements = 1000000;
  o.max_scalar_updates = 20000000;
  o.max_trace_entries = 1000000;
  return o;
}

/** @brief Flat unit index r*cols + c.
 *  @param rows Grid rows.  @param cols Grid columns.  @param r Row.  @param c Column.  @param out Receives the index.
 *  @return DATAMUNGE_OK; DATAMUNGE_OUT_OF_RANGE ("SOM: grid address"); DATAMUNGE_LENGTH_ERROR. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_som_index(size_t rows, size_t cols, size_t r, size_t c, size_t* out);

/** @brief Validates a codebook's geometry and values.
 *  @param som The map.  @param options Geometry bounds.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("SOM: positive model geometry", "SOM: finite codebook
 *          required"); DATAMUNGE_LENGTH_ERROR. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_som_check_model(const datamunge_algorithms_SelfOrganizingMap* som,
                                                                      datamunge_algorithms_SOMOptions options);

/** @brief Squared Euclidean distance (long double fallback when the double sum overflows).
 *  @param a First vector.  @param b Second vector.  @param n Length.  @param out Receives the distance.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("SOM: finite distance input"); DATAMUNGE_OVERFLOW. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_som_sq_dist(const double* a, const double* b, size_t n, double* out);

/** @brief Best-matching unit of one input (default options).
 *  @param som The map.  @param input som->dim values.  @param row Receives the grid row.  @param col Receives the column.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT; DATAMUNGE_LENGTH_ERROR; DATAMUNGE_OVERFLOW. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_som_bmu(const datamunge_algorithms_SelfOrganizingMap* som,
                                                              const double* input, size_t* row, size_t* col);

/** @brief Builds the initial codebook and schedules.
 *  @param data Row-major n x dim samples.  @param n Samples.  @param dim Dimension.
 *  @param params Controls.  @param options Policies.
 *  @param out Receives the plan; release with datamunge_algorithms_SOMPlan_free().
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("SOM: data/controls", "SOM: finite data required");
 *          DATAMUNGE_LENGTH_ERROR; DATAMUNGE_OVERFLOW ("SOM: positive schedule range"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_som_training_plan(const double* data, size_t n, size_t dim,
                                                                        datamunge_algorithms_SOMParameters params,
                                                                        datamunge_algorithms_SOMOptions options,
                                                                        datamunge_algorithms_SOMPlan* out);

/** @brief Trains a map.
 *  @param data Row-major n x dim samples.  @param n Samples.  @param dim Dimension.
 *  @param params Controls.  @param options Policies.  @param capture Nonzero to record steps.
 *  @param out Receives the run; release with datamunge_algorithms_SOMRun_free().
 *  @return As datamunge_algorithms_som_training_plan(), plus "SOM: history geometry", "SOM: update range". */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_som_train_run(const double* data, size_t n, size_t dim,
                                                                   datamunge_algorithms_SOMParameters params,
                                                                   datamunge_algorithms_SOMOptions options, int capture,
                                                                   datamunge_algorithms_SOMRun* out);

/** @brief Mean distance from each sample to its best-matching unit (zero for no samples; default options).
 *  @param som The map.  @param data Row-major n x som->dim samples.  @param n Samples.  @param out Receives the error.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT; DATAMUNGE_LENGTH_ERROR; DATAMUNGE_OVERFLOW. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_som_quantization_error(const datamunge_algorithms_SelfOrganizingMap* som,
                                                                             const double* data, size_t n, double* out);

/** @brief Three Gaussian blobs (sd 0.4) of 80 points around (0,0), (10,1), (4,9); seed-7 engine, normal sampler.
 *  @param inputs Receives 240 row-major (x, y) pairs.  @param labels Receives 240 blob ids.
 *  @param centers Receives the 3 row-major centers (may be NULL).
 *  @return DATAMUNGE_OK. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_som_three_blob_example(double inputs[480], int labels[240],
                                                                             double centers[6]);

/** @brief Releases a library-allocated codebook (NULL is accepted).  @param som The map. */
DATAMUNGE_C_API void datamunge_algorithms_SelfOrganizingMap_free(datamunge_algorithms_SelfOrganizingMap* som);
/** @brief Releases a plan (NULL is accepted).  @param plan The plan. */
DATAMUNGE_C_API void datamunge_algorithms_SOMPlan_free(datamunge_algorithms_SOMPlan* plan);
/** @brief Releases a run (NULL is accepted).  @param run The run. */
DATAMUNGE_C_API void datamunge_algorithms_SOMRun_free(datamunge_algorithms_SOMRun* run);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_SELF_ORGANIZING_MAP_H */
