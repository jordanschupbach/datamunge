/** @file lm_marginal_means.h
 *  @brief Estimated marginal means and contrasts of a fitted linear model over a reference grid.
 *
 *  Backs LM::estimated_marginal_means() of datamunge/stats/lm.hpp
 *  (src/datamunge/stats/lm_marginal_means.cpp). The C++ wrapper builds the grid's model matrix
 *  from a DataFrame and codes the string group labels in first-appearance order; this API takes
 *  that matrix and the group indices. Weights are normalized by their group maximum, each group's
 *  mean design row is averaged in long double, and the means and contrasts are summarized with
 *  Student-t intervals (Bonferroni-adjusted within each family when simultaneous).
 *
 *  Reference: S. R. Searle, F. M. Speed and G. A. Milliken (1980), Population marginal means in
 *  the linear model, The American Statistician 34(4), 216-221.
 */
#ifndef DATAMUNGE_STATS_LM_MARGINAL_MEANS_H
#define DATAMUNGE_STATS_LM_MARGINAL_MEANS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief One estimated linear function with its interval (C++ `MarginalEstimate`). */
typedef struct datamunge_stats_MarginalEstimate {
  double estimate;       /**< Estimated linear function of the coefficients. */
  double standard_error; /**< Square root of its model-based variance. */
  double lower;          /**< Lower confidence limit. */
  double upper;          /**< Upper confidence limit. */
} datamunge_stats_MarginalEstimate;

/** @brief Marginal means of the grid groups and the requested contrasts among them.
 *  @param x n x p row-major grid model matrix.  @param n Grid rows (> 0).  @param p Coefficients.
 *  @param groups Group index (< ngroups) of each grid row, every index in [0, ngroups) used.
 *  @param ngroups Number of groups.
 *  @param weights n nonnegative finite weights, or NULL for equal weights.
 *  @param contrasts ncontrasts x ngroups row-major coefficients on the means (NULL when ncontrasts is 0).
 *  @param ncontrasts Contrast rows.  @param contrast_cols Columns of the contrast matrix (ngroups, or 0
 *         with no rows).
 *  @param coefficients p estimates.  @param covariance p x p row-major coefficient covariance.
 *  @param residual_df Degrees of freedom of the t reference.
 *  @param confidence_level Level strictly between 0 and 1.
 *  @param simultaneous Nonzero for Bonferroni intervals within each family.
 *  @param means Receives ngroups estimates.  @param means_covariance Receives ngroups x ngroups (row-major).
 *  @param contrast_estimates Receives ncontrasts estimates.
 *  @param contrast_covariance Receives ncontrasts x ncontrasts (row-major).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("LM::estimated_marginal_means: invalid grid or interval
 *          options", "...: invalid weight or contrast coefficient", "...: missing or nonfinite grid
 *          predictor", "...: every group needs positive total weight", "...: contrast columns must match
 *          groups"), DATAMUNGE_OVERFLOW ("LM::estimated_marginal_means: result exceeds finite double
 *          range"), the student_t_quantile() errors or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_lm_marginal_means(
    const double* x, size_t n, size_t p, const size_t* groups, size_t ngroups, const double* weights,
    const double* contrasts, size_t ncontrasts, size_t contrast_cols, const double* coefficients,
    const double* covariance, size_t residual_df, double confidence_level, int simultaneous,
    datamunge_stats_MarginalEstimate* means, double* means_covariance, datamunge_stats_MarginalEstimate* contrast_estimates,
    double* contrast_covariance);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_LM_MARGINAL_MEANS_H */
