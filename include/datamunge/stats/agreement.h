/** @file agreement.h
 *  @brief Rater and method agreement: Cohen's (weighted) and Fleiss' kappa, Bland-Altman limits
 *         of agreement and Lin's concordance correlation, computed in long double.
 *
 *  Count tables are passed as row pointers plus per-row lengths, so ragged input is reported
 *  with the same messages as the C++ API.
 *
 *  C++: datamunge/stats/agreement.hpp (cohen_kappa, fleiss_kappa, bland_altman,
 *  lin_concordance) wraps this API.
 */
#ifndef DATAMUNGE_STATS_AGREEMENT_H
#define DATAMUNGE_STATS_AGREEMENT_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Disagreement weights of Cohen's kappa (C++ KappaWeights, same values). */
typedef enum datamunge_stats_KappaWeights {
  DATAMUNGE_STATS_KAPPA_UNWEIGHTED = 0, /**< Every unequal rating costs 1. */
  DATAMUNGE_STATS_KAPPA_LINEAR     = 1, /**< |i - j| / (k - 1). */
  DATAMUNGE_STATS_KAPPA_QUADRATIC  = 2  /**< (|i - j| / (k - 1))^2. */
} datamunge_stats_KappaWeights;

/** @brief Chance-corrected agreement (C++ KappaAgreement). */
typedef struct datamunge_stats_KappaAgreement {
  double kappa;              /**< 1 - observed / expected disagreement. */
  double observed_agreement; /**< 1 - observed disagreement. */
  double expected_agreement; /**< 1 - expected disagreement. */
} datamunge_stats_KappaAgreement;

/** @brief A pair of bounds (C++ std::pair<double, double>). */
typedef struct datamunge_stats_AgreementInterval {
  double first;  /**< Lower bound. */
  double second; /**< Upper bound. */
} datamunge_stats_AgreementInterval;

/** @brief Bland-Altman summary (C++ BlandAltmanAgreement). */
typedef struct datamunge_stats_BlandAltmanAgreement {
  double                            bias;           /**< Mean of first - second. */
  double                            difference_sd;  /**< Sample SD of the differences. */
  datamunge_stats_AgreementInterval limits;         /**< Limits of agreement. */
  datamunge_stats_AgreementInterval bias_interval;  /**< t interval of the bias. */
  datamunge_stats_AgreementInterval lower_interval; /**< Interval of the lower limit. */
  datamunge_stats_AgreementInterval upper_interval; /**< Interval of the upper limit. */
} datamunge_stats_BlandAltmanAgreement;

/** @brief Lin's concordance correlation (C++ LinConcordance). */
typedef struct datamunge_stats_LinConcordance {
  double                            concordance;    /**< The coefficient in [-1, 1]. */
  double                            standard_error; /**< Influence-function standard error. */
  datamunge_stats_AgreementInterval interval;       /**< Fisher-z delta-method interval. */
} datamunge_stats_LinConcordance;

/** @brief Cohen's kappa of a k x k count table (rows: first rater).
 *  @param rows k row pointers.  @param row_sizes Their lengths (each must be k).  @param k Rows.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("Cohen kappa: invalid categories or weight
 *          mode", "Cohen kappa: count table must be square", "Cohen kappa: count table is empty",
 *          "kappa: expected disagreement must be positive"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_cohen_kappa(const size_t* const* rows, const size_t* row_sizes,
                                                             size_t k, datamunge_stats_KappaWeights weights,
                                                             datamunge_stats_KappaAgreement* out);

/** @brief Fleiss' kappa of an items x categories rating-count table (equal panels of at least two).
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("Fleiss kappa: need items and at least two
 *          categories", "Fleiss kappa: ragged rating table", "Fleiss kappa: panel size exceeds
 *          index range", "Fleiss kappa: items require equal panels of at least two raters",
 *          "kappa: expected disagreement must be positive"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_fleiss_kappa(const size_t* const* rows, const size_t* row_sizes,
                                                              size_t items, datamunge_stats_KappaAgreement* out);

/** @brief Bland-Altman bias, limits of agreement and their confidence intervals.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("agreement: measurement vectors must have equal
 *          lengths", the shared sample and confidence checks); DATAMUNGE_OVERFLOW ("agreement: result
 *          exceeds finite double range"); or a quantile error. */
DATAMUNGE_C_API datamunge_status datamunge_stats_bland_altman(const double* first, size_t n_first,
                                                              const double* second, size_t n_second,
                                                              double population_coverage, double confidence_level,
                                                              datamunge_stats_BlandAltmanAgreement* out);

/** @brief Lin's concordance correlation with a Fisher-z interval.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("agreement: measurement vectors must have equal
 *          lengths", the shared sample and confidence checks, "Lin concordance: zero concordance
 *          denominator"); or a quantile error. */
DATAMUNGE_C_API datamunge_status datamunge_stats_lin_concordance(const double* first, size_t n_first,
                                                                 const double* second, size_t n_second,
                                                                 double confidence_level,
                                                                 datamunge_stats_LinConcordance* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_AGREEMENT_H */
