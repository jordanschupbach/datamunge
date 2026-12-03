/** @file changepoint.h
 *  @brief Penalized multiple changepoint detection by PELT and the CROPS penalty path.
 *
 *  C++: datamunge/stats/changepoint.hpp wraps this API.
 *
 *  References: Killick, Fearnhead and Eckley (2012), Optimal detection of changepoints with a
 *  linear computational cost, JASA 107; Haynes, Eckley and Fearnhead (2017), Computationally
 *  efficient changepoint detection for a range of penalties, JCGS 26.
 */
#ifndef DATAMUNGE_STATS_CHANGEPOINT_H
#define DATAMUNGE_STATS_CHANGEPOINT_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Segment cost (twice the negative maximized log likelihood), as R's `changepoint`. */
typedef enum datamunge_stats_ChangeCost {
  DATAMUNGE_STATS_CHANGE_NORMAL_MEAN = 0,          /**< Change in mean, known variance. */
  DATAMUNGE_STATS_CHANGE_NORMAL_VARIANCE = 1,      /**< Change in variance about a fixed mean. */
  DATAMUNGE_STATS_CHANGE_NORMAL_MEAN_VARIANCE = 2, /**< Change in mean and variance. */
  DATAMUNGE_STATS_CHANGE_POISSON = 3,              /**< Change in a Poisson rate (counts). */
  DATAMUNGE_STATS_CHANGE_EXPONENTIAL = 4           /**< Change in an exponential rate (positive data). */
} datamunge_stats_ChangeCost;

/** @brief Penalty per added changepoint. */
typedef enum datamunge_stats_ChangePenalty {
  DATAMUNGE_STATS_PENALTY_MBIC = 0,         /**< Modified BIC: (d+2) ln n plus ln m per segment. */
  DATAMUNGE_STATS_PENALTY_BIC = 1,          /**< (d+1) ln n. */
  DATAMUNGE_STATS_PENALTY_AIC = 2,          /**< 2(d+1). */
  DATAMUNGE_STATS_PENALTY_HANNAN_QUINN = 3, /**< 2(d+1) ln ln n. */
  DATAMUNGE_STATS_PENALTY_MANUAL = 4,       /**< penalty_value. */
  DATAMUNGE_STATS_PENALTY_NONE = 5          /**< Zero. */
} datamunge_stats_ChangePenalty;

/** @brief Options for datamunge_stats_pelt_changepoints() (see datamunge_stats_pelt_options_default()). */
typedef struct datamunge_stats_PeltOptions {
  datamunge_stats_ChangeCost cost;       /**< Segment model. */
  datamunge_stats_ChangePenalty penalty; /**< Penalty rule. */
  double penalty_value;                  /**< Penalty for the manual rule. */
  size_t min_segment_length;             /**< Minimum segment length (0: 1 for normal_mean, otherwise 2). */
  double noise_variance;                 /**< Known variance for normal_mean. */
  int has_known_mean;                    /**< Whether known_mean is set. */
  double known_mean;                     /**< Fixed mean for normal_variance (default: the overall mean). */
} datamunge_stats_PeltOptions;

/** @brief A segmentation. Release the arrays with datamunge_stats_ChangepointResult_free(). */
typedef struct datamunge_stats_ChangepointResult {
  size_t* changepoints;     /**< Last index (exclusive end) of each segment but the final one, ascending. */
  size_t changepoint_count; /**< Number of changepoints; there are changepoint_count + 1 segments. */
  double* means;            /**< Mean of each segment. */
  double* variances;        /**< Maximum-likelihood variance (divisor m) of each segment. */
  double penalty;           /**< Penalty per changepoint that was used. */
  double cost;              /**< Minimised total: segment costs plus penalties. */
} datamunge_stats_ChangepointResult;

/** @brief One optimal segmentation on a penalty path. */
typedef struct datamunge_stats_ChangepointPathStep {
  double penalty_low;   /**< Smallest penalty in the range for which this segmentation is optimal. */
  double penalty_high;  /**< Largest such penalty. */
  size_t changes;       /**< Number of changepoints (length of changepoints). */
  double cost;          /**< Unpenalized cost. */
  size_t* changepoints; /**< The changepoints. */
} datamunge_stats_ChangepointPathStep;

/** @brief The C++ default options (normal mean, MBIC, noise variance 1, no known mean). */
DATAMUNGE_C_API datamunge_stats_PeltOptions datamunge_stats_pelt_options_default(void);

/** @brief Optimal penalized segmentation by PELT.
 *  @param x The series.  @param n Its length (positive).  @param options The options.
 *  @param out Receives the segmentation.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT (empty or invalid data, bad penalty, variance
 *          or minimum segment length) or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_pelt_changepoints(const double* x, size_t n,
                                                                   const datamunge_stats_PeltOptions* options,
                                                                   datamunge_stats_ChangepointResult* out);

/** @brief Releases the arrays of @p r (accepts NULL) and zeroes it. */
DATAMUNGE_C_API void datamunge_stats_ChangepointResult_free(datamunge_stats_ChangepointResult* r);

/** @brief Every optimal segmentation for penalties in [min_penalty, max_penalty] (CROPS).
 *  @param steps Receives the steps, most changes first; release with datamunge_stats_changepoint_path_free().
 *  @param count Receives the number of steps.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT (bad range, or as PELT) or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_changepoint_penalty_path(const double* x, size_t n,
                                                                          const datamunge_stats_PeltOptions* options,
                                                                          double min_penalty, double max_penalty,
                                                                          datamunge_stats_ChangepointPathStep** steps,
                                                                          size_t* count);

/** @brief Releases a penalty path (accepts NULL). */
DATAMUNGE_C_API void datamunge_stats_changepoint_path_free(datamunge_stats_ChangepointPathStep* steps, size_t count);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_CHANGEPOINT_H */
