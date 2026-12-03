/** @file lm_marginal_anova.h
 *  @brief Type II and Type III ANOVA of a fitted linear model from Wald quadratic forms in
 *         coefficient space, with the full model's error estimate.
 *
 *  Backs LM::marginal_anova() of datamunge/stats/lm.hpp (src/datamunge/stats/lm_marginal_anova.cpp).
 *  Each term's sum of squares is the conditional Wald form of its coefficients after projecting out
 *  the adjusting coefficients (Type II: the terms whose factor sets strictly contain the tested
 *  term's), computed by Cholesky whitening of the scaled coefficient covariance in long double.
 *  Term labels stay in C++: rows come back in term order, followed by the residual row.
 *
 *  Reference: J. Fox (2016), Applied Regression Analysis and Generalized Linear Models, 3rd ed.,
 *  Sage, section 8.2.
 */
#ifndef DATAMUNGE_STATS_LM_MARGINAL_ANOVA_H
#define DATAMUNGE_STATS_LM_MARGINAL_ANOVA_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/stats/lm.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Adjustment of a marginal term test (C++ `MarginalAnovaType`). */
typedef enum datamunge_stats_MarginalAnovaType {
  DATAMUNGE_STATS_MARGINAL_ANOVA_TYPE_II = 0, /**< Adjust for terms that do not contain the tested term. */
  DATAMUNGE_STATS_MARGINAL_ANOVA_TYPE_III = 1 /**< Adjust for all other terms under the fitted coding. */
} datamunge_stats_MarginalAnovaType;

/** @brief One model term (C++ `TermGroup` without its label): its design columns and factors. */
typedef struct datamunge_stats_LmTermGroup {
  const size_t* column_indices; /**< Coefficient columns, excluding the intercept. */
  size_t ncolumns;              /**< Number of columns (the term's degrees of freedom). */
  const size_t* factors;        /**< Ascending factor ids (any order-preserving coding of the factor names). */
  size_t nfactors;              /**< Number of factors. */
} datamunge_stats_LmTermGroup;

/** @brief Type II or III ANOVA table rows.
 *  @param coefficients p estimates.  @param p Coefficient count.
 *  @param covariance p x p row-major sigma^2 (X'WX)^-1 (used when sigma2 > 0).
 *  @param xtx_inverse p x p row-major (X'WX)^-1 (used otherwise).
 *  @param sigma2 Residual variance.  @param residual_df Residual degrees of freedom.
 *  @param rss Residual sum of squares (residual row).
 *  @param has_intercept Nonzero when coefficient 0 is the intercept (column indices are shifted by one).
 *  @param terms Model terms.  @param nterms Term count.  @param type II or III.
 *  @param out Receives nterms + 1 rows (term rows, then the residual row with zero F and p), or nothing
 *         when nterms is 0 (caller buffer).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("LM::marginal_anova: unknown ANOVA type"),
 *          DATAMUNGE_RUNTIME_ERROR ("LM::marginal_anova: degenerate coefficient information",
 *          "LM::marginal_anova: hypothesis lost numerical estimability"), DATAMUNGE_OVERFLOW
 *          ("LM::marginal_anova: nonfinite term sum of squares"), the F tail errors or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_lm_marginal_anova(
    const double* coefficients, size_t p, const double* covariance, const double* xtx_inverse, double sigma2,
    size_t residual_df, double rss, int has_intercept, const datamunge_stats_LmTermGroup* terms, size_t nterms,
    datamunge_stats_MarginalAnovaType type, datamunge_stats_AnovaRow* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_LM_MARGINAL_ANOVA_H */
