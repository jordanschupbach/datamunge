/** @file fuzzy_c_means.h
 *  @brief Checked Euclidean fuzzy c-means, supplied starts and update diagnostics.
 *
 *  Inputs are borrowed rows with their widths, so ragged matrices are reported. Outputs are
 *  row-major and library-allocated. Random starts draw uniform(0.1, 1) values from MT19937-64
 *  through datamunge_random_uniform(). When several center distances are below 1e-12 the last
 *  cluster wins one-hot; a zero-weight cluster keeps its previous center.
 *
 *  Underflow of all positive weights of a cluster is reported as DATAMUNGE_UNDERFLOW_ERROR (the
 *  C++ API throws std::underflow_error for it).
 *
 *  C++: datamunge/algorithms/fuzzy_c_means.hpp wraps this API.
 *
 *  References: Dunn (1973), A fuzzy relative of the ISODATA process, J. Cybern. 3(3);
 *  Bezdek, Ehrlich and Full (1984), FCM: the fuzzy c-means clustering algorithm, Comput. Geosci. 10.
 */
#ifndef DATAMUNGE_ALGORITHMS_FUZZY_C_MEANS_H
#define DATAMUNGE_ALGORITHMS_FUZZY_C_MEANS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Points of datamunge_algorithms_fuzzy_c_means_example_data() (one dimension). */
#define DATAMUNGE_ALGORITHMS_FUZZY_C_MEANS_EXAMPLE_POINTS 160

/** @brief Borrowed matrix rows with their widths. */
typedef struct datamunge_algorithms_FuzzyCMeansRows {
  const double* const* rows; /**< Row pointers. */
  const size_t* widths;      /**< Width of each row. */
  size_t count;              /**< Number of rows. */
} datamunge_algorithms_FuzzyCMeansRows;

/** @brief Fit: c x d centers and n x c memberships, row-major. */
typedef struct datamunge_algorithms_FuzzyCMeansResult {
  size_t n;           /**< Points. */
  size_t c;           /**< Clusters. */
  size_t d;           /**< Dimension. */
  double* centers;    /**< c x d centers. */
  double* membership; /**< n x c memberships. */
  double objective;   /**< Final sum u^m |x - v|^2. */
  size_t iterations;  /**< Completed updates. */
} datamunge_algorithms_FuzzyCMeansResult;

/** @brief Operation counts. */
typedef struct datamunge_algorithms_FuzzyCMeansWork {
  size_t initial_draws;              /**< Uniform draws (none for supplied starts). */
  size_t center_weights;             /**< pow(u, m) evaluations in center updates. */
  size_t weighted_coordinates;       /**< Numerator multiply-accumulate terms. */
  size_t center_divisions;           /**< Coordinate divisions. */
  size_t membership_distances;       /**< Point-center distances. */
  size_t ratio_powers;               /**< Distance-ratio powers. */
  size_t membership_updates;         /**< Membership assignments. */
  size_t final_objective_pairs;      /**< Terms of the final objective. */
  size_t diagnostic_objective_pairs; /**< Terms of the trace phase objectives. */
} datamunge_algorithms_FuzzyCMeansWork;

/** @brief Fit, work and stopping information. Release with datamunge_algorithms_FuzzyCMeansRun_free(). */
typedef struct datamunge_algorithms_FuzzyCMeansRun {
  datamunge_algorithms_FuzzyCMeansResult result; /**< Fit. */
  datamunge_algorithms_FuzzyCMeansWork work;     /**< Counts. */
  bool stopped_by_tolerance;                     /**< Whether the change test stopped the run. */
  double max_change;                             /**< Last maximum membership change (0 without iterations). */
} datamunge_algorithms_FuzzyCMeansRun;

/** @brief One iteration. The five arrays share one allocation that starts at centers. */
typedef struct datamunge_algorithms_FuzzyCMeansFrame {
  size_t iteration;            /**< Zero-based iteration. */
  double* centers;             /**< c x d centers after the update. */
  double* membership;          /**< n x c memberships after the update. */
  double* numerators;          /**< c x d weighted sums before division. */
  double* distances;           /**< n x c distances. */
  double* denominators;        /**< c sums of powered memberships. */
  double max_change;           /**< Largest membership change. */
  double objective_before;     /**< Objective before both updates. */
  double objective_centers;    /**< Objective after the center update. */
  double objective_membership; /**< Objective after the membership update. */
} datamunge_algorithms_FuzzyCMeansFrame;

/** @brief Inputs, initial state and history. Release with datamunge_algorithms_FuzzyCMeansTrace_free(). */
typedef struct datamunge_algorithms_FuzzyCMeansTrace {
  datamunge_algorithms_FuzzyCMeansRun run;      /**< Fit, work and stopping information. */
  double* data;                                 /**< n x d points. */
  double* initial_membership;                   /**< n x c initial memberships. */
  double* initial_centers;                      /**< c x d zero centers. */
  double initial_objective;                     /**< Objective at the zero centers. */
  datamunge_algorithms_FuzzyCMeansFrame* frames; /**< Performed iterations. */
  size_t frame_count;                           /**< Number of frames. */
} datamunge_algorithms_FuzzyCMeansTrace;

/** @brief Partition coefficient and entropy. */
typedef struct datamunge_algorithms_FuzzyCMeansPartition {
  double coefficient;  /**< Mean sum of squared memberships. */
  double entropy_nats; /**< Mean -sum u log u. */
} datamunge_algorithms_FuzzyCMeansPartition;

/** @brief Releases the arrays of @p run and zeroes it (NULL is allowed). */
DATAMUNGE_C_API void datamunge_algorithms_FuzzyCMeansRun_free(datamunge_algorithms_FuzzyCMeansRun* run);
/** @brief Releases the arrays of @p trace and zeroes it (NULL is allowed). */
DATAMUNGE_C_API void datamunge_algorithms_FuzzyCMeansTrace_free(datamunge_algorithms_FuzzyCMeansTrace* trace);

/** @brief Fits c clusters with fuzzifier m from a seeded random start.
 *  @return DATAMUNGE_INVALID_ARGUMENT (shape, values, m <= 1, tol < 0, c not in 1..n);
 *          DATAMUNGE_LENGTH_ERROR; DATAMUNGE_OVERFLOW on nonfinite arithmetic; DATAMUNGE_UNDERFLOW_ERROR
 *          on weight underflow; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_fuzzy_c_means_work(datamunge_algorithms_FuzzyCMeansRows data,
                                                                         size_t c, double m, size_t max_iterations,
                                                                         double tol, uint64_t seed,
                                                                         datamunge_algorithms_FuzzyCMeansRun* out);

/** @brief Entry bound of a full trace.
 *  @return DATAMUNGE_INVALID_ARGUMENT unless 0 < c <= n; DATAMUNGE_LENGTH_ERROR. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_fuzzy_c_means_trace_entries(size_t n, size_t d, size_t c,
                                                                                  size_t max_iterations, size_t* out);

/** @brief Fits from a seeded start and records every iteration (max_entries 0 disables the quota).
 *  @return As datamunge_algorithms_fuzzy_c_means_work(), or DATAMUNGE_LENGTH_ERROR over the quota. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_fuzzy_c_means_trace(
    datamunge_algorithms_FuzzyCMeansRows data, size_t c, double m, size_t max_iterations, double tol, uint64_t seed,
    size_t max_entries, datamunge_algorithms_FuzzyCMeansTrace* out);

/** @brief Fits from supplied memberships (c is the first row's width) and records every iteration.
 *  @return As datamunge_algorithms_fuzzy_c_means_trace(), plus DATAMUNGE_INVALID_ARGUMENT for bad memberships. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_fuzzy_c_means_trace_from(
    datamunge_algorithms_FuzzyCMeansRows data, datamunge_algorithms_FuzzyCMeansRows membership, double m,
    size_t max_iterations, double tol, size_t max_entries, datamunge_algorithms_FuzzyCMeansTrace* out);

/** @brief Memberships of @p data for fixed @p centers (n x c, library-allocated; NULL when n = 0).
 *  @return DATAMUNGE_INVALID_ARGUMENT; DATAMUNGE_LENGTH_ERROR; DATAMUNGE_OVERFLOW; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_fuzzy_c_means_membership(
    datamunge_algorithms_FuzzyCMeansRows data, datamunge_algorithms_FuzzyCMeansRows centers, double m,
    double** membership, size_t* rows, size_t* cols);

/** @brief The objective sum u^m |x - v|^2.
 *  @return DATAMUNGE_INVALID_ARGUMENT; DATAMUNGE_LENGTH_ERROR; DATAMUNGE_OVERFLOW. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_fuzzy_c_means_objective(
    datamunge_algorithms_FuzzyCMeansRows data, datamunge_algorithms_FuzzyCMeansRows centers,
    datamunge_algorithms_FuzzyCMeansRows membership, double m, double* out);

/** @brief Partition coefficient and entropy of membership rows.
 *  @return DATAMUNGE_INVALID_ARGUMENT for empty, ragged or non-simplex rows. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_fuzzy_c_means_partition(
    datamunge_algorithms_FuzzyCMeansRows membership, datamunge_algorithms_FuzzyCMeansPartition* out);

/** @brief Writes the 160-point fixture: MT19937-64 seed 21, 80 N(0, 2.2^2) then 80 N(10, 2.2^2) draws
 *         (separate normal caches, datamunge_random_normal_scaled()). */
DATAMUNGE_C_API void datamunge_algorithms_fuzzy_c_means_example_data(double* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_FUZZY_C_MEANS_H */
