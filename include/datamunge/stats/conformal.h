/** @file conformal.h
 *  @brief Split conformal prediction (Vovk, Gammerman and Shafer 2005): the finite-sample score
 *         quantile and its Beta coverage law, LAC/APS classification sets (marginal or
 *         class-conditional) with p-values, and band-and-scale regression intervals.
 *
 *  Calibration state is plain data: C callers keep the arrays written by the calibrate functions
 *  and describe them with datamunge_stats_ConformalClassifier. C++:
 *  datamunge/stats/conformal.hpp (SplitConformalClassifier, SplitConformalRegressor) wraps this API.
 */
#ifndef DATAMUNGE_STATS_CONFORMAL_H
#define DATAMUNGE_STATS_CONFORMAL_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <datamunge/base/view.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Coverage law of a split conformal set (C++ ConformalCoverage). */
typedef struct datamunge_stats_ConformalCoverage {
  size_t rank;   /**< k = ceil((n + 1)(1 - alpha)); k > n means the trivial set. */
  double mean;   /**< k / (n + 1), or 1 when k > n. */
  double beta_a; /**< k (0 when k > n). */
  double beta_b; /**< n + 1 - k (0 when k > n). */
  double sd;     /**< Standard deviation of the conditional coverage. */
} datamunge_stats_ConformalCoverage;

/** @brief Classification nonconformity score. */
typedef enum datamunge_stats_ConformalScore {
  DATAMUNGE_STATS_CONFORMAL_LAC = 0, /**< 1 - p_k. */
  DATAMUNGE_STATS_CONFORMAL_APS = 1  /**< Sum of p_j over classes with p_j >= p_k. */
} datamunge_stats_ConformalScore;

/** @brief A calibrated classifier described by borrowed arrays. */
typedef struct datamunge_stats_ConformalClassifier {
  double                         alpha;             /**< Miscoverage level. */
  datamunge_stats_ConformalScore score;             /**< Score function. */
  int                            class_conditional; /**< Per-class thresholds and p-values. */
  int                            nonempty;          /**< Add the most probable class to an empty set. */
  size_t                         class_count;       /**< K. */
  size_t                         n_calibration;     /**< Calibration rows. */
  const double*                  class_quantiles;   /**< K thresholds. */
  const double*                  scores;            /**< n_calibration scores. */
  const size_t*                  labels;            /**< n_calibration labels. */
} datamunge_stats_ConformalClassifier;

/** @brief Scalars of a classifier evaluation (C++ SplitConformalClassifier::Evaluation). */
typedef struct datamunge_stats_ConformalClassifierEvaluation {
  double coverage;         /**< Share of sets holding the truth. */
  double average_set_size; /**< Mean set size. */
  double empty_rate;       /**< Share of empty sets. */
} datamunge_stats_ConformalClassifierEvaluation;

/** @brief Scalars of a regressor evaluation (C++ SplitConformalRegressor::Evaluation). */
typedef struct datamunge_stats_ConformalRegressorEvaluation {
  double coverage;      /**< Share of covered responses. */
  double average_width; /**< Mean interval width. */
} datamunge_stats_ConformalRegressorEvaluation;

/** @brief The k-th smallest score, k = ceil((n + 1)(1 - alpha)) (minus 1e-9), or +inf when k > n.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("conformal_quantile: alpha must be in (0, 1)",
 *          "conformal: empty calibration set") or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_conformal_quantile(const double* scores, size_t n, double alpha,
                                                                    double* out);

/** @brief The Beta(k, n + 1 - k) law of conditional coverage.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("conformal_coverage: alpha must be in (0, 1)",
 *          "conformal_coverage: n must be at least 1"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_conformal_coverage(size_t n, double alpha,
                                                                    datamunge_stats_ConformalCoverage* out);

/** @brief Parses "lac" or "aps".
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("SplitConformalClassifier: score must be 'lac'
 *          or 'aps'"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_conformal_score_parse(datamunge_text name,
                                                                       datamunge_stats_ConformalScore* out);

/** @brief Nonconformity of class @p k for one probability row of @p size classes.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("SplitConformalClassifier: class index out of
 *          range"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_conformal_nonconformity(datamunge_stats_ConformalScore score,
                                                                         const double* probabilities, size_t size,
                                                                         size_t k, double* out);

/** @brief Calibrates a classifier: scores (n values), class thresholds (K values) and the marginal
 *         quantile. Rows are given by pointer and length.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("SplitConformalClassifier: alpha must be in
 *          (0, 1)", the score message, "...: need at least 2 classes", "...: labels must match the
 *          number of calibration rows", "...: probability columns must match the number of classes",
 *          "...: label out of range", "...: class '<name>' has no calibration rows", the quantile
 *          errors); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_conformal_classifier_calibrate(
    double alpha, datamunge_text score, int class_conditional, const datamunge_text* class_names, size_t class_count,
    const double* const* rows, const size_t* row_sizes, size_t n, const size_t* labels, size_t label_count,
    double* scores, double* class_quantiles, double* quantile);

/** @brief Set membership (0/1 per class) for one probability row.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("SplitConformalClassifier: wrong number of
 *          probabilities"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_ConformalClassifier_membership(
    const datamunge_stats_ConformalClassifier* c, const double* probabilities, size_t size, char* out);

/** @brief Conformal p-value of each class for one probability row (out: K values).
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT (wrong number of probabilities). */
DATAMUNGE_C_API datamunge_status datamunge_stats_ConformalClassifier_p_values(
    const datamunge_stats_ConformalClassifier* c, const double* probabilities, size_t size, double* out);

/** @brief Evaluates sets on test rows (at least K columns; the first K are used). Labels >= K count
 *         toward sizes but not coverage.
 *  @param set_sizes Receives rows values. @param class_coverage Receives K values (NaN for absent
 *         classes). @param size_counts Receives K + 1 counts.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("SplitConformalClassifier::evaluate: labels
 *          must match test rows", "SplitConformalClassifier: wrong number of probabilities"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_ConformalClassifier_evaluate(
    const datamunge_stats_ConformalClassifier* c, datamunge_cmat_f64 test_probabilities, const size_t* test_labels,
    size_t label_count, datamunge_stats_ConformalClassifierEvaluation* out, size_t* set_sizes, double* class_coverage,
    size_t* size_counts);

/** @brief Calibrates a band-and-scale regressor: scores max(lower - y, y - upper) / scale (n values)
 *         and their conformal quantile.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("SplitConformalRegressor: alpha must be in
 *          (0, 1)", "SplitConformalRegressor: predictions and truth must have equal length",
 *          "SplitConformalRegressor: scales must be positive"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_conformal_regressor_calibrate(
    double alpha, const double* lower, size_t lower_size, const double* upper, size_t upper_size, const double* scale,
    size_t scale_size, const double* truth, size_t n, double* scores, double* quantile);

/** @brief Interval [lower - q * scale, upper + q * scale], or the whole line when q is infinite. */
DATAMUNGE_C_API void datamunge_stats_conformal_interval(double quantile, double lower, double upper, double scale,
                                                        double out[2]);

/** @brief Evaluates intervals on test responses (covered: n flags; widths: n values).
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("SplitConformalRegressor::evaluate: predictions
 *          and truth must have equal length"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_conformal_regressor_evaluate(
    double quantile, const double* lower, size_t lower_size, const double* upper, size_t upper_size,
    const double* scale, size_t scale_size, const double* truth, size_t n,
    datamunge_stats_ConformalRegressorEvaluation* out, char* covered, double* widths);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_CONFORMAL_H */
