/** @file likelihood_tests.h
 *  @brief Wald, Rao score and likelihood-ratio tests of restrictions on a maximum likelihood
 *         fit, with chi-square p-values.
 *
 *  The Wald statistic uses the Moore-Penrose inverse of R V R^T (eigenvalues above 1e-10 times
 *  the largest), whose numerical rank is the degrees of freedom. The fit is passed as views of
 *  its estimate, covariance and score contributions (see stats/maximum_likelihood.h).
 *
 *  C++: datamunge/stats/likelihood_tests.hpp wraps this API.
 *
 *  Reference: R. F. Engle (1984), Wald, likelihood ratio, and Lagrange multiplier tests in
 *  econometrics, Handbook of Econometrics II, ch. 13.
 */
#ifndef DATAMUNGE_STATS_LIKELIHOOD_TESTS_H
#define DATAMUNGE_STATS_LIKELIHOOD_TESTS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/view.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Result of a restriction test. */
typedef struct datamunge_stats_RestrictionTestResult {
  double statistic;   /**< Chi-square statistic. */
  size_t rank;        /**< Degrees of freedom. */
  double p_value;     /**< Upper chi-square tail. */
  const char* method; /**< Static test name. */
} datamunge_stats_RestrictionTestResult;

/** @brief Wald test of R theta = values.
 *  @param estimate Fitted parameters (p).
 *  @param covariance p x p covariance (observed-information or sandwich).
 *  @param restrictions q x p restriction matrix R.
 *  @param values q right-hand sides.  @param nvalues q.
 *  @param robust Whether @p covariance is the sandwich covariance (names the method).
 *  @param out Receives the result.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("wald_test: need a fitted model, a q x p
 *          restriction matrix and q values", "wald_test: restrictions, values and covariance
 *          must be finite", "wald_test: restrictions have rank zero"); chi-square and
 *          eigensolver errors; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_wald_test(datamunge_cvec_f64 estimate, datamunge_cmat_f64 covariance,
                                                           datamunge_cmat_f64 restrictions, const double* values,
                                                           size_t nvalues, bool robust,
                                                           datamunge_stats_RestrictionTestResult* out);

/** @brief Rao score test at a restricted fit: u^T V u with u the summed scores.
 *  @param parameters p.
 *  @param scores n x p score contributions.
 *  @param information_rows Rows of the observed information (must equal p).
 *  @param covariance Covariance (inverse observed information): p columns, at least p rows
 *         (only the first p entries of V u are used).
 *  @param rank Number of restrictions, in 1..p.
 *  @param out Receives the result.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("score_test: rank must be in 1..p for an
 *          evaluated likelihood", "score_test: observed information is singular",
 *          "DenseMatrix::operator*(vector): x.size() != cols"); chi-square errors. */
DATAMUNGE_C_API datamunge_status datamunge_stats_score_test(size_t parameters, datamunge_cmat_f64 scores,
                                                            size_t information_rows, datamunge_cmat_f64 covariance,
                                                            size_t rank, datamunge_stats_RestrictionTestResult* out);

/** @brief Likelihood-ratio test 2 (l_full - l_restricted).
 *  @param full_log_likelihood Full-model log likelihood.
 *  @param restricted_log_likelihood Restricted-model log likelihood.
 *  @param rank Number of restrictions (positive).
 *  @param out Receives the result.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("likelihood_ratio_test: need finite log
 *          likelihoods and a positive rank", "likelihood_ratio_test: restricted log likelihood
 *          exceeds the full one"); chi-square errors. */
DATAMUNGE_C_API datamunge_status datamunge_stats_likelihood_ratio_test(double full_log_likelihood,
                                                                       double restricted_log_likelihood, size_t rank,
                                                                       datamunge_stats_RestrictionTestResult* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_LIKELIHOOD_TESTS_H */
