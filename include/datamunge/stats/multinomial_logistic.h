/** @file multinomial_logistic.h
 *  @brief Baseline-category multinomial logistic regression for class labels or count tables,
 *         fitted by safeguarded Newton steps on the joint information.
 *
 *  C++: datamunge/stats/multinomial_logistic.hpp wraps this API.
 *
 *  Reference: A. Agresti (2013), Categorical Data Analysis, 3rd ed., Wiley, section 8.1.
 */
#ifndef DATAMUNGE_STATS_MULTINOMIAL_LOGISTIC_H
#define DATAMUNGE_STATS_MULTINOMIAL_LOGISTIC_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/view.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Stopping diagnostic (C++ MultinomialLogisticStatus). */
typedef enum datamunge_stats_MultinomialLogisticStatus {
  DATAMUNGE_STATS_MULTINOMIAL_LOGISTIC_CONVERGED = 0,        /**< Newton step reached the tolerance. */
  DATAMUNGE_STATS_MULTINOMIAL_LOGISTIC_ITERATION_LIMIT = 1,  /**< All updates used. */
  DATAMUNGE_STATS_MULTINOMIAL_LOGISTIC_SEPARATED = 2,        /**< A likelihood recession direction. */
  DATAMUNGE_STATS_MULTINOMIAL_LOGISTIC_NUMERICAL_FAILURE = 3 /**< Information lost rank or the search stalled. */
} datamunge_stats_MultinomialLogisticStatus;

/** @brief Fit options (C++ MultinomialLogisticOptions). */
typedef struct datamunge_stats_MultinomialLogisticOptions {
  int has_baseline;       /**< Nonzero to use @p baseline (else the smallest label). */
  int64_t baseline;       /**< Baseline label. */
  const double* weights;  /**< Case weights (NULL / 0 for unit weights). */
  size_t weights_size;    /**< Number of weights. */
  size_t max_iterations;  /**< Maximum accepted Newton updates (default 100). */
  double tolerance;       /**< Newton step tolerance in (0, 1) (default 1e-8). */
} datamunge_stats_MultinomialLogisticOptions;

/** @brief Fit (C++ MultinomialLogisticResult). Arrays are library-allocated; release them with
 *         datamunge_stats_MultinomialLogisticResult_clear(). */
typedef struct datamunge_stats_MultinomialLogisticResult {
  int64_t* classes;              /**< Class labels in increasing order. */
  size_t class_count;            /**< Number of classes k. */
  int64_t baseline;              /**< Baseline label. */
  double* coefficients;          /**< (k - 1) x p row-major. */
  size_t p;                      /**< Design columns. */
  double* covariance;            /**< d x d row-major, d = (k - 1) p; NULL unless converged. */
  double* fitted_probabilities;  /**< n x k row-major. */
  size_t n;                      /**< Rows. */
  double log_likelihood;         /**< Weighted log-likelihood kernel. */
  size_t iterations;             /**< Accepted updates. */
  datamunge_stats_MultinomialLogisticStatus status; /**< Diagnostic. */
} datamunge_stats_MultinomialLogisticResult;

/** @brief The default options. */
DATAMUNGE_C_API datamunge_stats_MultinomialLogisticOptions datamunge_stats_MultinomialLogisticOptions_default(void);

/** @brief Releases the arrays of @p result and zeroes it (NULL is ignored). */
DATAMUNGE_C_API void datamunge_stats_MultinomialLogisticResult_clear(datamunge_stats_MultinomialLogisticResult* result);

/** @brief Class probabilities (rows x class_count, row-major, into @p out) of new rows.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("multinomial_logistic: incompatible prediction
 *          design or coefficient layout"); DATAMUNGE_OVERFLOW ("multinomial_logistic: query logit
 *          exceeds finite working range"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_multinomial_logistic_predict(const int64_t* classes,
                                                                             size_t class_count, int64_t baseline,
                                                                             datamunge_cmat_f64 coefficients,
                                                                             datamunge_cmat_f64 design, double* out);

/** @brief Fits class labels (one per design row).
 *  @param options Options (NULL for the defaults).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("multinomial_logistic: class labels must match
 *          design rows", "... at least two classes are required", the fit errors);
 *          DATAMUNGE_LENGTH_ERROR; DATAMUNGE_OVERFLOW; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_multinomial_logistic_labels(
    datamunge_cmat_f64 design, const int64_t* labels, size_t n_labels,
    const datamunge_stats_MultinomialLogisticOptions* options, datamunge_stats_MultinomialLogisticResult* out);

/** @brief Fits a count table (rows x classes; classes are labelled 0, 1, ...).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("multinomial_logistic: invalid data shape or fit
 *          controls", "... baseline must be an observed class label", "... weights must be finite and
 *          positive", "... counts must be nonnegative integers", "... every class must be observed and
 *          design columns must be nonzero", "... design is numerically rank deficient");
 *          DATAMUNGE_LENGTH_ERROR ("multinomial_logistic: information matrix dimensions exceed
 *          capacity"); DATAMUNGE_OVERFLOW; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_multinomial_logistic_counts(
    datamunge_cmat_f64 design, datamunge_cmat_f64 counts, const datamunge_stats_MultinomialLogisticOptions* options,
    datamunge_stats_MultinomialLogisticResult* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_MULTINOMIAL_LOGISTIC_H */
