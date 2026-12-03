/** @file generalizability.h
 *  @brief Generalizability theory for balanced, fully crossed random designs: G-study variance
 *         components (ANOVA / expected mean squares) and D-study reliability projections.
 *
 *  C++: datamunge/stats/generalizability.hpp wraps this API.
 *
 *  Reference: R. L. Brennan (2001), Generalizability Theory, Springer.
 */
#ifndef DATAMUNGE_STATS_GENERALIZABILITY_H
#define DATAMUNGE_STATS_GENERALIZABILITY_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief One variance component of a crossed design (a main effect or interaction). */
typedef struct datamunge_stats_VarianceComponent {
  size_t* factors;       /**< Factors of the effect, ascending (0 is the object of measurement). */
  size_t factor_count;   /**< Number of factors. */
  double df;             /**< Degrees of freedom. */
  double sum_of_squares; /**< Sum of squares. */
  double mean_square;    /**< Mean square. */
  double raw_variance;   /**< Unconstrained EMS estimate, possibly negative. */
  double variance;       /**< Estimate truncated at 0. */
  double standard_error; /**< Brennan's estimated standard error of the raw estimate. */
  double percent;        /**< Share of the total of truncated variances, in percent. */
} datamunge_stats_VarianceComponent;

/** @brief A G-study. Release one returned by datamunge_stats_g_study() with datamunge_stats_GStudy_free(). */
typedef struct datamunge_stats_GStudy {
  size_t* levels;                               /**< Levels of each factor. */
  size_t level_count;                           /**< Number of factors m. */
  double grand_mean;                            /**< Mean of all scores. */
  datamunge_stats_VarianceComponent* components; /**< All effects, by size then mask. */
  size_t component_count;                       /**< 2^m - 1. */
} datamunge_stats_GStudy;

/** @brief A D-study (the facet sizes are the caller's input). */
typedef struct datamunge_stats_DStudy {
  double universe_variance; /**< Universe-score variance. */
  double relative_error;    /**< Relative error variance. */
  double absolute_error;    /**< Absolute error variance. */
  double generalizability;  /**< Generalizability coefficient. */
  double dependability;     /**< Dependability coefficient. */
  double relative_sem;      /**< sqrt(relative_error). */
  double absolute_sem;      /**< sqrt(absolute_error). */
} datamunge_stats_DStudy;

/** @brief Variance components of a balanced crossed design.
 *  @param scores Scores, row-major over the factors (factor 0 slowest).  @param n Their count.
 *  @param levels Levels per factor (2..16 factors, each at least 2).  @param m Number of factors.
 *  @param out Receives the study (library-allocated members).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_g_study(const double* scores, size_t n, const size_t* levels, size_t m,
                                                         datamunge_stats_GStudy* out);

/** @brief Releases the members of a G-study made by datamunge_stats_g_study() (accepts NULL). */
DATAMUNGE_C_API void datamunge_stats_GStudy_free(datamunge_stats_GStudy* g);

/** @brief D-study over @p facet_sizes conditions of facets 1..m-1.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("d_study: need one positive size per facet"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_d_study(const datamunge_stats_GStudy* g, const double* facet_sizes,
                                                         size_t count, datamunge_stats_DStudy* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_GENERALIZABILITY_H */
